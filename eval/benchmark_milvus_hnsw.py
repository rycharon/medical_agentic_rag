"""在不重新编码向量的前提下，从现有 Milvus FLAT 集合克隆向量构建 HNSW 索引并做耗时/召回对照。"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, median, quantiles
from time import perf_counter

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import settings
from data.build_cmedteb_index import ID_BYTES, TITLE_BYTES, index_identity, inspect_units
from eval.evaluate_cmedteb_retrieval import RESULTS_DIR, read_eval_data, write_json
from eval.retrieval_metrics import score_ranking
from rag_modules.cmedteb_retriever import BM25_CACHE_PATH, PREPARED_DIR, RECALL_DEPTH, RERANK_POOL_K, TITLE_CACHE_PATH, TOP_K
from rag_modules.dense_retriever import QUERY_PREFIX, load_embedding_model
from rag_modules.hybrid_retriever import fuse_rankings
from rag_modules.reranker import load_reranker, load_title_map, rerank_chunks, resolve_reranker_source
from rag_modules.sparse_retriever import BM25Retriever


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=20, method="inclusive")[-1]


def parse_ef_list(raw: str) -> list[int]:
    values: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        val = int(part)
        if val < 1:
            raise argparse.ArgumentTypeError("ef 必须为正整数")
        if val not in values:
            values.append(val)
    if not values:
        raise argparse.ArgumentTypeError("至少提供一个 ef 值")
    return values


def build_hnsw_index_params(client, *, m: int, ef_construction: int):
    index = client.prepare_index_params()
    index.add_index(
        field_name="embedding",
        index_type="HNSW",
        index_name="embedding",
        metric_type="COSINE",
        params={"M": m, "efConstruction": ef_construction},
    )
    return index


def ensure_hnsw_collection(
    client,
    *,
    src_name: str,
    hnsw_name: str,
    fields: tuple[str, ...],
    dimension: int,
    text_limit: int,
    expected_count: int,
    m: int,
    ef_construction: int,
    copy_batch_size: int = 1000,
    rebuild: bool = False,
) -> dict:
    from pymilvus import DataType

    if rebuild and client.has_collection(hnsw_name, timeout=10):
        print(f"删除旧 HNSW 对照集合 {hnsw_name}…", flush=True)
        client.drop_collection(hnsw_name, timeout=30)

    if client.has_collection(hnsw_name, timeout=10):
        indexes = client.list_indexes(hnsw_name, field_name="embedding", timeout=10)
        if "embedding" in indexes:
            idx = client.describe_index(hnsw_name, "embedding", timeout=10)
            idx_params = idx.get("params") or {}
            actual_m = idx_params.get("M", idx.get("M"))
            actual_efc = idx_params.get("efConstruction", idx.get("efConstruction"))
            if (
                idx.get("index_type") == "HNSW"
                and str(actual_m) == str(m)
                and str(actual_efc) == str(ef_construction)
            ):
                client.load_collection(hnsw_name, timeout=120)
                actual = client.query(
                    hnsw_name, output_fields=["count(*)"], consistency_level="Strong", timeout=30
                )[0]["count(*)"]
                if actual == expected_count:
                    print(f"复用已有 HNSW 对照集合 {hnsw_name}（{actual:,} 条，M={m}, efConstruction={ef_construction}）", flush=True)
                    return {
                        "collection": hnsw_name,
                        "reused": True,
                        "copied": 0,
                        "copy_seconds": 0.0,
                        "flush_seconds": 0.0,
                        "index_build_seconds": 0.0,
                        "load_seconds": 0.0,
                    }
        else:
            row_count = int(client.get_collection_stats(hnsw_name, timeout=10).get("row_count", 0))
            if row_count == expected_count:
                print(f"检测到已导入未建索引的集合 {hnsw_name}（{row_count:,} 条），直接构建 HNSW 索引…", flush=True)
                index_started = perf_counter()
                client.create_index(
                    hnsw_name,
                    index_params=build_hnsw_index_params(client, m=m, ef_construction=ef_construction),
                    timeout=300,
                )
                index_build_seconds = perf_counter() - index_started
                load_started = perf_counter()
                client.load_collection(hnsw_name, timeout=120)
                load_seconds = perf_counter() - load_started
                actual = client.query(
                    hnsw_name, output_fields=["count(*)"], consistency_level="Strong", timeout=30
                )[0]["count(*)"]
                if actual == expected_count:
                    return {
                        "collection": hnsw_name,
                        "reused": True,
                        "copied": 0,
                        "copy_seconds": 0.0,
                        "flush_seconds": 0.0,
                        "index_build_seconds": round(index_build_seconds, 3),
                        "load_seconds": round(load_seconds, 3),
                    }
        print(f"已有集合 {hnsw_name} 数量或索引参数不匹配，将重建…", flush=True)
        client.drop_collection(hnsw_name, timeout=30)

    schema = client.create_schema(auto_id=False, enable_dynamic_field=False, description=f"HNSW benchmark from {src_name}")
    schema.add_field("chunk_id", DataType.VARCHAR, max_length=ID_BYTES, is_primary=True)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=ID_BYTES)
    schema.add_field("text", DataType.VARCHAR, max_length=text_limit)
    if "title" in fields:
        schema.add_field("title", DataType.VARCHAR, max_length=TITLE_BYTES)
    if "retrieval_text" in fields:
        schema.add_field("retrieval_text", DataType.VARCHAR, max_length=text_limit)
    schema.add_field("start_index", DataType.INT64)
    schema.add_field("end_index", DataType.INT64)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dimension)
    client.create_collection(collection_name=hnsw_name, schema=schema, timeout=30)

    print(f"正在从 {src_name} 直接导出 {expected_count:,} 条已编码向量到 {hnsw_name}（跳过 GPU 编码）…", flush=True)
    copy_started = perf_counter()
    copied = 0
    iterator = client.query_iterator(
        collection_name=src_name,
        batch_size=copy_batch_size,
        output_fields=[*fields, "embedding"],
        timeout=30,
    )
    try:
        while batch := iterator.next():
            client.insert(hnsw_name, data=batch, timeout=30)
            copied += len(batch)
            if copied == expected_count or copied // 20000 != (copied - len(batch)) // 20000:
                print(f"已迁移向量 {copied:,}/{expected_count:,}", flush=True)
    finally:
        iterator.close()
    copy_seconds = perf_counter() - copy_started

    if copied != expected_count:
        raise RuntimeError(f"从 {src_name} 导出 {copied} 条，预期 {expected_count} 条")

    flush_started = perf_counter()
    print(f"正在 flush 集合 {hnsw_name}…", flush=True)
    client.flush(hnsw_name, timeout=180)
    flush_seconds = perf_counter() - flush_started

    index_started = perf_counter()
    print(f"正在构建 HNSW 索引（M={m}, efConstruction={ef_construction}, COSINE）…", flush=True)
    client.create_index(
        hnsw_name,
        index_params=build_hnsw_index_params(client, m=m, ef_construction=ef_construction),
        timeout=300,
    )
    index_build_seconds = perf_counter() - index_started

    load_started = perf_counter()
    client.load_collection(hnsw_name, timeout=120)
    load_seconds = perf_counter() - load_started

    actual = client.query(hnsw_name, output_fields=["count(*)"], consistency_level="Strong", timeout=30)[0]["count(*)"]
    if actual != expected_count:
        raise RuntimeError(f"HNSW 集合实际条数 {actual}，预期 {expected_count}")

    return {
        "collection": hnsw_name,
        "reused": False,
        "copied": copied,
        "copy_seconds": round(copy_seconds, 3),
        "flush_seconds": round(flush_seconds, 3),
        "index_build_seconds": round(index_build_seconds, 3),
        "load_seconds": round(load_seconds, 3),
    }


def _recall_at_k(ranked_doc_ids: list[str], qrels: dict[str, int], k: int) -> float:
    relevant = [doc_id for doc_id, grade in qrels.items() if grade > 0]
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked_doc_ids[:k] if qrels.get(doc_id, 0) > 0)
    return hits / len(relevant)


def _overlap_ratio(cand_ids: list[str], ref_ids: list[str], k: int) -> float:
    ref_set = set(ref_ids[:k])
    if not ref_set:
        return 1.0
    return len(set(cand_ids[:k]) & ref_set) / len(ref_set)


def run_dense_arm(
    client,
    *,
    collection_name: str,
    query_vectors: list[list[float]],
    questions: list[tuple[str, str, dict[str, int]]],
    output_fields: list[str],
    top_k: int,
    search_params: dict,
    ref_rankings: list[list[str]] | None = None,
) -> tuple[dict, list[list[dict]]]:
    # 预热首条，避免首次加载/连接抖动污染 P50/P95
    client.search(
        collection_name=collection_name,
        anns_field="embedding",
        data=[query_vectors[0]],
        limit=top_k,
        search_params=search_params,
        output_fields=output_fields,
        group_by_field="doc_id",
        timeout=15,
    )

    latencies: list[float] = []
    all_hits: list[list[dict]] = []
    ndcg10_list: list[float] = []
    r3_list: list[float] = []
    r20_list: list[float] = []
    r_topk_list: list[float] = []
    hit3 = hit20 = hit_topk = 0
    overlap20_list: list[float] = []
    overlap_topk_list: list[float] = []

    for idx, (vec, (_, _, qrels)) in enumerate(zip(query_vectors, questions, strict=True)):
        started = perf_counter()
        res = client.search(
            collection_name=collection_name,
            anns_field="embedding",
            data=[vec],
            limit=top_k,
            search_params=search_params,
            output_fields=output_fields,
            group_by_field="doc_id",
            timeout=15,
        )
        latencies.append((perf_counter() - started) * 1000)
        hits = [{**hit["entity"], "score": hit["distance"]} for hit in res[0]]
        all_hits.append(hits)

        doc_ids = [h["doc_id"] for h in hits]
        scores = score_ranking(doc_ids[:TOP_K], qrels)
        ndcg10_list.append(scores["ndcg@10"])
        r3_list.append(scores["recall@3"])
        r20_list.append(scores["recall@20"])
        r_topk_list.append(_recall_at_k(doc_ids, qrels, top_k))
        hit3 += int(scores["recall@3"] > 0)
        hit20 += int(scores["recall@20"] > 0)
        hit_topk += int(any(qrels.get(d, 0) > 0 for d in doc_ids[:top_k]))
        if ref_rankings is not None:
            overlap20_list.append(_overlap_ratio(doc_ids, ref_rankings[idx], TOP_K))
            overlap_topk_list.append(_overlap_ratio(doc_ids, ref_rankings[idx], top_k))

    summary = {
        "queries": len(questions),
        "limit": top_k,
        "search_params": search_params,
        "metrics_at_20": {
            "ndcg@10": round(fmean(ndcg10_list), 6),
            "recall@3": round(fmean(r3_list), 6),
            "recall@20": round(fmean(r20_list), 6),
            "hit_at_3": hit3,
            "hit_at_20": hit20,
        },
        f"metrics_at_{top_k}": {
            f"recall@{top_k}": round(fmean(r_topk_list), 6),
            f"hit_at_{top_k}": hit_topk,
        },
        "milvus_search_latency_ms": {
            "p50": round(median(latencies), 3),
            "p95": round(_p95(latencies) or 0.0, 3),
        },
    }
    if ref_rankings is not None:
        summary["overlap_vs_flat"] = {
            f"at_{TOP_K}": round(fmean(overlap20_list), 6),
            f"at_{top_k}": round(fmean(overlap_topk_list), 6),
        }
    return summary, all_hits


def run_hybrid_rerank_eval(
    *,
    questions: list[tuple[str, str, dict[str, int]]],
    dense_rankings: list[list[dict]],
    bm25: BM25Retriever,
    reranker,
    title_map: dict[str, str],
    recall_depth: int,
    rerank_pool_k: int,
) -> dict:
    ndcg10_list: list[float] = []
    r3_list: list[float] = []
    r20_list: list[float] = []
    hit3 = hit20 = 0
    for (_, question, qrels), dense_hits in zip(questions, dense_rankings, strict=True):
        bm25_hits = bm25.search(question, recall_depth, group_by="doc_id")
        candidates = fuse_rankings(dense_hits, bm25_hits, rerank_pool_k, id_field="doc_id")
        reranked = rerank_chunks(reranker, question, candidates, top_k=TOP_K, title_map=title_map)
        doc_ids = [h["doc_id"] for h in reranked]
        scores = score_ranking(doc_ids, qrels)
        ndcg10_list.append(scores["ndcg@10"])
        r3_list.append(scores["recall@3"])
        r20_list.append(scores["recall@20"])
        hit3 += int(scores["recall@3"] > 0)
        hit20 += int(scores["recall@20"] > 0)
    return {
        "ndcg@10": round(fmean(ndcg10_list), 6),
        "recall@3": round(fmean(r3_list), 6),
        "recall@20": round(fmean(r20_list), 6),
        "hit_at_3": hit3,
        "hit_at_20": hit20,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--limit", type=int, help="可选：只评估前 N 题")
    parser.add_argument("--device", default=settings.device, help="Query 编码及重排设备")
    parser.add_argument("--top-k", type=int, default=RECALL_DEPTH, help="单路 Milvus 召回深度，默认 40")
    parser.add_argument("--m", type=int, default=16, help="HNSW 参数 M，默认 16")
    parser.add_argument("--ef-construction", type=int, default=200, help="HNSW 参数 efConstruction，默认 200")
    parser.add_argument("--ef", type=parse_ef_list, default=[64, 128, 200], help="逗号分隔的查询 ef 列表，默认 64,128,200")
    parser.add_argument("--copy-batch-size", type=int, default=1000)
    parser.add_argument("--rebuild", action="store_true", help="强制重建临时 HNSW 对照集合")
    parser.add_argument("--with-hybrid-rerank", action="store_true", help="同时跑完整 BM25+RRF+v2-m3 端到端重排对比")
    parser.add_argument("--drop-hnsw", action="store_true", help="测完后删除临时 HNSW 集合释放内存")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    if args.top_k < 1 or args.m < 2 or args.ef_construction < 8:
        parser.error("--top-k / --m / --ef-construction 参数无效")
    if any(ef < args.top_k for ef in args.ef):
        parser.error(f"所有 --ef 值均须 >= --top-k ({args.top_k})")

    from pymilvus import MilvusClient

    manifest = json.loads((PREPARED_DIR / "manifest.json").read_text(encoding="utf-8"))
    units_path = PREPARED_DIR / "retrieval_units.jsonl"
    with units_path.open("rb") as file:
        units_sha, count = inspect_units(file)
    src_name, _, index_config = index_identity(
        manifest, units_sha, count, settings.embedding_dim, index_type="FLAT"
    )
    fields = tuple(index_config["fields"])
    text_limit = manifest["chunking"]["max_observed_utf8_bytes"]
    hnsw_name = f"{src_name}_hnsw_m{args.m}_efc{args.ef_construction}"

    questions = read_eval_data(args.split, args.limit)
    uri = f"http://{settings.milvus_host}:{settings.milvus_port}"
    client = MilvusClient(uri=uri, timeout=10)

    try:
        if not client.has_collection(src_name, timeout=10):
            raise RuntimeError(f"找不到主 FLAT 集合 {src_name}")
        client.load_collection(src_name, timeout=60)

        hnsw_build = ensure_hnsw_collection(
            client,
            src_name=src_name,
            hnsw_name=hnsw_name,
            fields=fields,
            dimension=settings.embedding_dim,
            text_limit=text_limit,
            expected_count=count,
            m=args.m,
            ef_construction=args.ef_construction,
            copy_batch_size=args.copy_batch_size,
            rebuild=args.rebuild,
        )

        print(f"正在用 {index_config['model']} ({args.device}) 预编码 {len(questions)} 条查询…", flush=True)
        embed_model = load_embedding_model(
            model_name=index_config["model"],
            revision=index_config["model_revision"],
            device=args.device,
        )
        encode_latencies: list[float] = []
        query_vectors: list[list[float]] = []
        for _, question, _ in questions:
            t0 = perf_counter()
            vec = embed_model.encode(QUERY_PREFIX + question, normalize_embeddings=True)
            encode_latencies.append((perf_counter() - t0) * 1000)
            query_vectors.append(vec.tolist())

        output_fields = list(fields)
        print(f"开始评测 FLAT ({src_name})…", flush=True)
        flat_summary, flat_hits = run_dense_arm(
            client,
            collection_name=src_name,
            query_vectors=query_vectors,
            questions=questions,
            output_fields=output_fields,
            top_k=args.top_k,
            search_params={"metric_type": "COSINE"},
        )
        flat_doc_ids = [[h["doc_id"] for h in row] for row in flat_hits]

        arms = {"flat": flat_summary}
        hnsw_hits_by_arm: dict[str, list[list[dict]]] = {}
        for ef in args.ef:
            arm_name = f"hnsw_ef{ef}"
            print(f"开始评测 {arm_name} ({hnsw_name})…", flush=True)
            arm_summary, arm_hits = run_dense_arm(
                client,
                collection_name=hnsw_name,
                query_vectors=query_vectors,
                questions=questions,
                output_fields=output_fields,
                top_k=args.top_k,
                search_params={"metric_type": "COSINE", "params": {"ef": ef}},
                ref_rankings=flat_doc_ids,
            )
            arms[arm_name] = arm_summary
            hnsw_hits_by_arm[arm_name] = arm_hits

        hybrid_rerank_results = None
        if args.with_hybrid_rerank:
            print("正在运行端到端 hybrid-rerank (BM25 + RRF40 + v2-m3 FP16) 对照…", flush=True)
            bm25 = BM25Retriever(units_path, cache_path=BM25_CACHE_PATH)
            title_map = load_title_map(PREPARED_DIR / "documents.jsonl", cache_path=TITLE_CACHE_PATH)
            use_fp16 = settings.reranker_fp16 and str(args.device).startswith("cuda")
            reranker = load_reranker(
                resolve_reranker_source(settings.reranker_model_name),
                device=args.device,
                fp16=use_fp16,
                local_files_only=True,
            )
            hybrid_rerank_results = {
                "flat": run_hybrid_rerank_eval(
                    questions=questions,
                    dense_rankings=flat_hits,
                    bm25=bm25,
                    reranker=reranker,
                    title_map=title_map,
                    recall_depth=args.top_k,
                    rerank_pool_k=RERANK_POOL_K,
                )
            }
            for arm_name, arm_hits in hnsw_hits_by_arm.items():
                hybrid_rerank_results[arm_name] = run_hybrid_rerank_eval(
                    questions=questions,
                    dense_rankings=arm_hits,
                    bm25=bm25,
                    reranker=reranker,
                    title_map=title_map,
                    recall_depth=args.top_k,
                    rerank_pool_k=RERANK_POOL_K,
                )

        if args.drop_hnsw:
            print(f"清理临时集合 {hnsw_name}…", flush=True)
            client.drop_collection(hnsw_name, timeout=30)
    finally:
        client.close()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"_{args.split}_milvus_hnsw_benchmark"
    run_dir = args.results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "split": args.split,
        "queries": len(questions),
        "vector_count": count,
        "dimension": settings.embedding_dim,
        "flat_collection": src_name,
        "hnsw_params": {"M": args.m, "efConstruction": args.ef_construction, "ef_list": args.ef},
        "hnsw_build": hnsw_build,
        "query_encode_latency_ms": {
            "p50": round(median(encode_latencies), 3),
            "p95": round(_p95(encode_latencies) or 0.0, 3),
        },
        "dense_arms": arms,
        **({"hybrid_rerank": hybrid_rerank_results} if hybrid_rerank_results is not None else {}),
    }
    write_json(run_dir / "summary.json", summary)
    print(f"\nHNSW 对照完成，结果目录: {run_dir}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
