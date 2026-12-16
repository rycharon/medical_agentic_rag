"""在固定 CMedTEB 开发集上比较原题召回和首轮 LLM 改写召回。"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from math import isfinite
from statistics import fmean, median, quantiles
from time import perf_counter

from config import BASE_DIR, settings
from eval.evaluate_cmedteb_retrieval import HIT_FIELDS, METRICS, RESULTS_DIR, read_eval_data, write_json
from eval.retrieval_metrics import score_ranking
from rag_modules.cmedteb_retriever import FIELDS, PREPARED_DIR, open_cmedteb_retriever
from rag_modules.dense_retriever import search_dense
from rag_modules.hybrid_retriever import fuse_rankings
from rag_modules.llm import open_llm_client, read_model_json
from rag_modules.reranker import load_reranker, rerank_chunks

PRECISION_RUN = "20261123T070359124812Z_dev_reranker_precision"
RETRIEVAL_RUN = "20261121T121651401989Z_dev_hybrid-rerank"
MODES = ("original", "rewritten")
PER_ROUTE_K = 20
POOL_K = 40
FINAL_K = 20
REWRITE_PROMPT = """你负责把用户问题改写成一条适合中文医学文档检索的查询。
保留原问题中的疾病、药物、症状、人群、否定条件和其他关键限定。
在不改变问题含义的前提下，可以去掉口语赘词，保留明确且常用的同义词或缩写。
不要回答问题、猜测诊断或添加原问题没有表达的事实。只有确有帮助时才改写。
只返回一个 JSON 对象，包含字符串字段 query。"""


def rewrite_query(client, question):
    try:
        response = client.chat.completions.create(
            model=settings.llm_model_id,
            temperature=settings.llm_temperature,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": json.dumps({"question": question}, ensure_ascii=False)},
            ],
        )
        raw = response.choices[0].message.content if response.choices else ""
        query = read_model_json(raw or "").get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("改写结果缺少非空 query")
        query = query.strip()
        return query, "unchanged" if query == question else "rewritten", None
    except Exception as exc:
        return question, "fallback", type(exc).__name__


def search_candidates(retriever, query):
    dense = search_dense(
        retriever.milvus, retriever.embedding_model, query,
        collection_name=retriever.collection, output_fields=list(FIELDS),
        top_k=PER_ROUTE_K, group_by_field="doc_id",
    )
    sparse = retriever.bm25.search(query, PER_ROUTE_K, group_by="doc_id")
    for hits in (dense, sparse):
        if len(hits) > PER_ROUTE_K or len({hit["doc_id"] for hit in hits}) != len(hits):
            raise ValueError("召回路出现重复文档或超出候选深度")
    return fuse_rankings(dense, sparse, POOL_K, id_field="doc_id")


def evaluate_arm(retriever, model, question, gold, client=None):
    started = perf_counter()
    query, rewrite_status, rewrite_error = question, "not_requested", None
    rewrite_ms = 0.0
    if client is not None:
        query, rewrite_status, rewrite_error = rewrite_query(client, question)
        rewrite_ms = (perf_counter() - started) * 1000
    row = {
        "search_query": query, "rewrite_status": rewrite_status, "rewrite_error": rewrite_error,
        "rewrite_latency_ms": rewrite_ms, "retrieval_latency_ms": None, "rerank_latency_ms": None,
        "ranking": [], "candidate_hit": False, "hit": False, "hit_at_3": False, "full_hit_at_3": False,
        "metrics": {metric: 0.0 for metric in METRICS},
    }
    stage = "retrieval"
    stage_started = perf_counter()
    try:
        candidates = search_candidates(retriever, query)
        row["retrieval_latency_ms"] = (perf_counter() - stage_started) * 1000
        row["candidate_count"] = len(candidates)
        row["candidate_hit"] = any(gold.get(hit["doc_id"], 0) > 0 for hit in candidates)
        stage = "rerank"
        stage_started = perf_counter()
        ranking = rerank_chunks(model, question, candidates, top_k=FINAL_K)
        ended = perf_counter()
        if len(ranking) != min(FINAL_K, len(candidates)) or any(
            not isfinite(item["rerank_score"]) for item in ranking
        ):
            raise ValueError("重排结果不完整或含无效分数")
        row["rerank_latency_ms"] = (ended - stage_started) * 1000
        row["latency_ms"] = (ended - started) * 1000
        stage = "metrics"
        ranked = [item["doc_id"] for item in ranking]
        metrics = score_ranking(ranked, gold)
        positive = [gold.get(doc_id, 0) > 0 for doc_id in ranked]
        row.update(
            status="ok", metrics=metrics, hit=any(positive),
            hit_at_3=any(positive[:3]), full_hit_at_3=sum(positive[:3]) == 3,
            ranking=[
                {"rank": rank, "relevance": gold.get(item["doc_id"], 0),
                 **{key: item[key] for key in HIT_FIELDS if key in item}}
                for rank, item in enumerate(ranking, 1)
            ],
        )
    except Exception as exc:
        ended = perf_counter()
        if stage in {"retrieval", "rerank"}:
            row[f"{stage}_latency_ms"] = (ended - stage_started) * 1000
        row.update(status="error", failure_stage=stage, error_type=type(exc).__name__,
                   latency_ms=(ended - started) * 1000)
    return row


def latency_stats(values):
    if not values:
        return {"p50": None, "p95": None}
    return {
        "p50": median(values),
        "p95": quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else values[0],
    }


def summarize(rows):
    eligible = sum(row["positive_count"] >= 3 for row in rows)
    report = {"queries": len(rows), "eligible_for_full_hit_at_3": eligible}
    for mode in MODES:
        arms = [row[mode] for row in rows]
        successful = [arm for arm in arms if arm["status"] == "ok"]
        hit_count = sum(arm["hit"] for arm in arms)
        hit_at_3 = sum(arm["hit_at_3"] for arm in arms)
        full_hit = sum(arm["full_hit_at_3"] for arm in arms)
        report[mode] = {
            "failed": len(arms) - len(successful),
            "rewrite_status_counts": dict(Counter(arm["rewrite_status"] for arm in arms)),
            "candidate_hit_count": sum(arm["candidate_hit"] for arm in arms),
            "hit_count": hit_count, "hit_rate": hit_count / len(arms),
            "hit_at_3_count": hit_at_3, "hit_at_3_rate": hit_at_3 / len(arms),
            "full_hit_at_3_count": full_hit,
            "full_hit_at_3_rate": full_hit / eligible if eligible else None,
            "metrics": {metric: fmean(arm["metrics"][metric] for arm in arms) for metric in METRICS},
            "latency_ms_successful": {
                stage: latency_stats([arm[f"{stage}_latency_ms"] for arm in successful])
                for stage in ("rewrite", "retrieval", "rerank")
            } | {"total": latency_stats([arm["latency_ms"] for arm in successful])},
        }
    for key in ("hit", "hit_at_3", "full_hit_at_3"):
        report[f"gained_{key}"] = [row["query_id"] for row in rows if row["rewritten"][key] and not row["original"][key]]
        report[f"lost_{key}"] = [row["query_id"] for row in rows if row["original"][key] and not row["rewritten"][key]]
    paired = [
        row["rewritten"]["latency_ms"] - row["original"]["latency_ms"]
        for row in rows if all(row[mode]["status"] == "ok" for mode in MODES)
    ]
    report["added_latency_ms_paired"] = {"queries": len(paired), **latency_stats(paired)}
    return report


def read_reference():
    precision = json.loads((RESULTS_DIR / PRECISION_RUN / "config.json").read_text(encoding="utf-8"))
    retrieval = json.loads((RESULTS_DIR / RETRIEVAL_RUN / "config.json").read_text(encoding="utf-8"))
    for key in ("query_ids", "retrieval_units_sha256", "eval_files_sha256"):
        if precision[key] != retrieval[key]:
            raise ValueError(f"检索与 FP16 基线的 {key} 不一致")
    if (precision["split"], precision["per_route_top_k"], precision["pool_limit"], precision["final_top_k"],
            precision["max_length"], precision["batch_size"]) != ("dev", PER_ROUTE_K, POOL_K, FINAL_K, 512, 8):
        raise ValueError("FP16 基线的切分、候选深度或重排参数与实验设置不一致")
    for name, digest in precision["eval_files_sha256"].items():
        with (PREPARED_DIR / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"{name} 与基线版本不同")
    return precision, retrieval


def load_fp16(precision, device):
    import torch

    snapshot = BASE_DIR / ".venv" / "cmedteb-models" / f"bge-reranker-v2-m3-{precision['revision'][:7]}"
    with (snapshot / "model.safetensors").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != precision["model_weights_sha256"]:
            raise ValueError("本地 v2-m3 权重与 FP16 基线不同")
    model = load_reranker(snapshot, device="cpu")
    model.model.half().to(device)
    if any(param.device.type != "cuda" or param.dtype != torch.float16 for param in model.model.parameters()):
        raise RuntimeError("重排器没有完整加载到 CUDA FP16")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="CUDA 设备，例如 cuda 或 cuda:0")
    parser.add_argument("--limit", type=int, help="只验证同一开发集的前 N 题，默认跑完 100 题")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 100:
        parser.error("--limit 必须在 1 到 100 之间")
    if not settings.llm_api_key:
        parser.error("项目 .env 缺少 LLM_API_KEY")

    precision, reference = read_reference()
    all_questions = read_eval_data("dev", None)
    if len(all_questions) != 100 or [qid for qid, _, _ in all_questions] != precision["query_ids"]:
        raise ValueError("开发集与上次 FP16 对照的 100 题不一致")
    questions = all_questions[:args.limit]
    rows = []
    with open_cmedteb_retriever(("hybrid",), device=args.device) as (retriever, live):
        for key in ("dense", "bm25", "group_by", "rrf_k", "retrieval_units_sha256"):
            if live[key] != reference[key]:
                raise ValueError(f"实际检索配置 {key} 与基线不一致")
        model = load_fp16(precision, args.device)
        _, warm_question, warm_gold = questions[0]
        if evaluate_arm(retriever, model, warm_question, warm_gold)["status"] != "ok":
            raise RuntimeError("原题检索预热失败")

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = RESULTS_DIR / f"{run_id}_dev_query_rewrite"
        run_dir.mkdir(parents=True)
        reranker_config = {
            key: precision[key] for key in ("model", "revision", "model_weights_sha256", "max_length", "batch_size")
        }
        write_json(run_dir / "config.json", {
            **live, "split": "dev", "query_ids": [qid for qid, _, _ in questions], "modes": MODES,
            "fp16_reference_run": PRECISION_RUN, "retrieval_reference_run": RETRIEVAL_RUN,
            "eval_files_sha256": precision["eval_files_sha256"],
            "per_route_top_k": PER_ROUTE_K, "pool_limit": POOL_K, "final_top_k": FINAL_K,
            "reranker": reranker_config | {"precision": "float16", "device": args.device, "query": "original_question"},
            "rewrite": {"model": settings.llm_model_id, "temperature": settings.llm_temperature, "prompt": REWRITE_PROMPT},
            "metrics": {"hit": "at least one relevant document in the final top 20",
                        "relevance": "> 0", "full_hit_at_3_denominator": "queries with at least three relevant documents"},
            "timing": "LLM rewrite, retrieval and rerank; one original warm-up; arm order alternates by query",
        })
        print(f"结果目录 {run_dir}", flush=True)
        with open_llm_client() as client, (run_dir / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as file:
            for index, (qid, question, gold) in enumerate(questions):
                row = {"query_id": qid, "question": question, "positive_count": sum(grade > 0 for grade in gold.values())}
                order = MODES if index % 2 == 0 else tuple(reversed(MODES))
                for mode in order:
                    row[mode] = evaluate_arm(retriever, model, question, gold, client if mode == "rewritten" else None)
                rows.append(row)
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                file.flush()
                if (index + 1) % 10 == 0 or index + 1 == len(questions):
                    print(f"原题与首轮改写对照 {index + 1}/{len(questions)}", flush=True)
    summary = summarize(rows)
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
