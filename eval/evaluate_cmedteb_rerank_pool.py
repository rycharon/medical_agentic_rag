"""回放开发集的两路召回，比较截断前后的 BGE 重排结果。"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from statistics import fmean, median, quantiles
from time import perf_counter

from eval.retrieval_metrics import score_ranking
from rag_modules.hybrid_retriever import RRF_K, fuse_rankings

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "eval" / "results" / "cmedteb"
PREPARED_DIR = ROOT / "data" / "cmedteb" / "prepared"
SOURCE_RUNS = {
    "bm25": "20261121T104718655085Z_dev_bm25",
    "dense": "20261121T121615951844Z_dev_dense",
    "hybrid": "20261121T121633186497Z_dev_hybrid",
    "hybrid-rerank": "20261121T121651401989Z_dev_hybrid-rerank",
}
TOP_K = 20
WIDE_K = 2 * TOP_K


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ranking_key(ranking):
    return [(item["doc_id"], item["chunk_id"]) for item in ranking]


def load_replays():
    dirs = {mode: RESULTS_DIR / run for mode, run in SOURCE_RUNS.items()}
    configs = {mode: read_json(path / "config.json") for mode, path in dirs.items()}
    reference = configs["hybrid-rerank"]
    query_ids = reference["query_ids"]
    if len(query_ids) != 100 or len(set(query_ids)) != 100:
        raise ValueError("基线配置须包含完整的 100 道开发题")
    for mode, cfg in configs.items():
        if (cfg["split"], cfg["strategy"], cfg["top_k"], cfg["group_by"], cfg["rrf_k"]) != (
            "dev", mode, TOP_K, "doc_id", RRF_K
        ):
            raise ValueError(f"{mode} 的切分、候选深度或融合配置不一致")
        for key in ("query_ids", "retrieval_units_sha256", "eval_files_sha256", "metric_definition"):
            if cfg[key] != reference[key]:
                raise ValueError(f"{mode} 的 {key} 与基线不一致")
    for side in ("dense", "bm25"):
        if any(configs[mode][side] != reference[side] for mode in (side, "hybrid")):
            raise ValueError(f"{side} 配置与融合日志不一致")

    logs = {}
    for mode, path in dirs.items():
        with (path / "per_query.jsonl").open(encoding="utf-8") as file:
            rows = list(map(json.loads, file))
        if [row["query_id"] for row in rows] != query_ids:
            raise ValueError(f"{mode} 日志题目缺失或顺序不一致")
        for row in rows:
            ranking = row["ranking"]
            if (row["status"] != "ok" or not 0 < len(ranking) <= TOP_K
                    or len({item["doc_id"] for item in ranking}) != len(ranking)
                    or [item["rank"] for item in ranking] != list(range(1, len(ranking) + 1))):
                raise ValueError(f"{mode} 题 {row['query_id']} 的排名不可回放")
        logs[mode] = rows

    cases = []
    for dense, bm25, hybrid, reranked in zip(
        logs["dense"], logs["bm25"], logs["hybrid"], logs["hybrid-rerank"], strict=True
    ):
        query_id = reranked["query_id"]
        question = reranked["question"]
        gold = set(reranked["relevant_doc_ids"])
        if not gold or any(
            row["question"] != question or set(row["relevant_doc_ids"]) != gold
            for row in (dense, bm25, hybrid)
        ):
            raise ValueError(f"题 {query_id} 的题干或标注不一致")
        candidates = fuse_rankings(dense["ranking"], bm25["ranking"], WIDE_K, id_field="doc_id")
        narrow = ranking_key(candidates[:TOP_K])
        if narrow != ranking_key(hybrid["ranking"]):
            raise ValueError(f"题 {query_id} 的 RRF Top-20 未能复现原始候选")
        if set(narrow) != set(ranking_key(reranked["ranking"])):
            raise ValueError(f"题 {query_id} 的原始重排候选与 RRF 不一致")
        cases.append({
            "query_id": query_id, "question": question, "gold": gold,
            "candidates": candidates, "saved_ranking": reranked["ranking"],
        })
    return reference, cases


def has_hit(ranking, gold):
    return any(item["doc_id"] in gold for item in ranking)


def preflight(cases):
    recovered_candidates = []
    for case in cases:
        candidates, gold = case["candidates"], case["gold"]
        if not has_hit(candidates[:TOP_K], gold) and has_hit(candidates, gold):
            recovered_candidates.append({
                "query_id": case["query_id"],
                "positives": [
                    {"doc_id": item["doc_id"], "rrf_rank": rank}
                    for rank, item in enumerate(candidates, start=1) if item["doc_id"] in gold
                ],
            })
    return {
        "queries": len(cases),
        "saved_rrf_hit_count": sum(has_hit(case["candidates"][:TOP_K], case["gold"]) for case in cases),
        "union_hit_count": sum(has_hit(case["candidates"], case["gold"]) for case in cases),
        "recovered_in_wider_pool": recovered_candidates,
    }


def read_chunks(config, cases):
    wanted = {item["chunk_id"] for case in cases for item in case["candidates"]}
    chunks = {}
    digest = hashlib.sha256()
    with (ROOT / config["retrieval_units_file"]).open("rb") as file:
        for line in file:
            digest.update(line)
            if len(chunks) < len(wanted):
                item = json.loads(line)
                if item["chunk_id"] in wanted:
                    chunks[item["chunk_id"]] = item
    if digest.hexdigest() != config["retrieval_units_sha256"] or chunks.keys() != wanted:
        raise ValueError("分块文件版本不一致，或候选分块无法回查")
    return chunks


def summarize(rows, mode):
    results = [row[mode] for row in rows]
    metrics = {key: fmean(result["metrics"][key] for result in results) for key in results[0]["metrics"]}
    latencies = [result["rerank_latency_ms"] for result in results]
    return {
        "hit_at_20_count": sum(result["hit_at_20"] for result in results),
        "hit_at_3_count": sum(result["hit_at_3"] for result in results),
        "metrics": metrics,
        "rerank_latency_ms": {"p50": median(latencies), "p95": quantiles(latencies, n=20, method="inclusive")[-1]},
    }


def run_experiment(config, cases, pool_summary, device):
    from huggingface_hub import snapshot_download

    from eval.evaluate_cmedteb_retrieval import read_eval_data, write_json
    from rag_modules.reranker import load_reranker, rerank_chunks

    for name, expected in config["eval_files_sha256"].items():
        with (PREPARED_DIR / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"{name} 与原评测版本不一致")
    questions = read_eval_data("dev", None)
    if [qid for qid, _, _ in questions] != config["query_ids"]:
        raise ValueError("开发集题目顺序与原评测不一致")
    chunks = read_chunks(config, cases)
    for case, (_, question, qrels) in zip(cases, questions, strict=True):
        if question != case["question"] or {doc for doc, grade in qrels.items() if grade > 0} != case["gold"]:
            raise ValueError(f"题 {case['query_id']} 的题干或相关文档与评测数据不一致")
        for hit in case["candidates"]:
            chunk = chunks[hit["chunk_id"]]
            if any(hit[field] != chunk[field] for field in ("doc_id", "start_index", "end_index")):
                raise ValueError(f"分块 {hit['chunk_id']} 与召回日志不一致")
            hit["text"] = chunk["text"]

    reranker = config["reranker"]
    device = device or reranker["device"]
    if reranker["max_length"] != 512:
        raise ValueError("原始重排上下文长度与当前 BGE 加载器不一致")
    snapshot = snapshot_download(reranker["model"], revision=reranker["model_revision"], local_files_only=True)
    model = load_reranker(snapshot, device=device)
    rerank_chunks(model, cases[0]["question"], cases[0]["candidates"][:TOP_K], top_k=TOP_K)
    rerank_chunks(model, cases[0]["question"], cases[0]["candidates"], top_k=TOP_K)

    rows = []
    for index, (case, (_, question, qrels)) in enumerate(zip(cases, questions, strict=True)):
        pools = {"rrf20": case["candidates"][:TOP_K], "union": case["candidates"]}
        row = {"query_id": case["query_id"], "pool_size": len(pools["union"])}
        order = tuple(pools) if index % 2 == 0 else tuple(reversed(pools))
        for mode in order:
            started = perf_counter()
            ranked = rerank_chunks(model, question, pools[mode], top_k=TOP_K)
            elapsed = (perf_counter() - started) * 1000
            if len(ranked) != len(pools[mode][:TOP_K]) or any(not isfinite(item["rerank_score"]) for item in ranked):
                raise ValueError(f"题 {case['query_id']} 的 BGE 重排结果不完整或含无效分数")
            row[mode] = {
                "ranking": [
                    {"doc_id": item["doc_id"], "chunk_id": item["chunk_id"],
                     "rerank_score": item["rerank_score"], "relevance": qrels.get(item["doc_id"], 0)}
                    for item in ranked
                ],
                "metrics": score_ranking([item["doc_id"] for item in ranked], qrels),
                "hit_at_20": has_hit(ranked, case["gold"]),
                "hit_at_3": has_hit(ranked[:3], case["gold"]),
                "rerank_latency_ms": elapsed,
            }
        row["baseline_matches_saved_ranking"] = ranking_key(row["rrf20"]["ranking"]) == ranking_key(case["saved_ranking"])
        rows.append(row)
        if (index + 1) % 10 == 0:
            print(f"重排对照 {index + 1}/{len(cases)}", flush=True)

    summary = {
        **pool_summary,
        "rrf20": summarize(rows, "rrf20"), "union": summarize(rows, "union"),
        "gained_at_20": [row["query_id"] for row in rows if row["union"]["hit_at_20"] and not row["rrf20"]["hit_at_20"]],
        "lost_at_20": [row["query_id"] for row in rows if row["rrf20"]["hit_at_20"] and not row["union"]["hit_at_20"]],
        "baseline_different_orders": [row["query_id"] for row in rows if not row["baseline_matches_saved_ranking"]],
    }
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = RESULTS_DIR / f"{run_id}_dev_rerank_pool"
    output.mkdir()
    write_json(output / "config.json", {
        "source_runs": SOURCE_RUNS, "split": "dev", "query_ids": config["query_ids"],
        "retrieval_units_sha256": config["retrieval_units_sha256"],
        "eval_files_sha256": config["eval_files_sha256"], "per_route_top_k": TOP_K,
        "baseline_pool_limit": TOP_K, "union_pool_limit": WIDE_K, "output_top_k": TOP_K,
        "rrf_k": RRF_K, "reranker": {**reranker, "device": device},
        "latency_scope": "rerank only; one warm-up per pool; alternating order",
    })
    with (output / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"结果目录 {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="执行 BGE 重排实验；默认只核对已有候选")
    parser.add_argument("--device", help="重排设备，默认沿用基线配置")
    args = parser.parse_args()
    config, cases = load_replays()
    pool_summary = preflight(cases)
    if args.run:
        run_experiment(config, cases, pool_summary, args.device)
    else:
        print(json.dumps(pool_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
