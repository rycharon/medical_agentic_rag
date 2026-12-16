"""在固定 100 题开发集全并集候选池上，对比重排阶段是否为后续分块补充标题的效果。"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from statistics import fmean, median, quantiles
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings
from eval.evaluate_cmedteb_rerank_pool import (
    PREPARED_DIR,
    RESULTS_DIR,
    SOURCE_RUNS,
    TOP_K,
    WIDE_K,
    has_hit,
    load_replays,
    ranking_key,
    read_chunks,
)
from eval.evaluate_cmedteb_retrieval import read_eval_data, write_json
from eval.retrieval_metrics import score_ranking
from rag_modules.cmedteb_retriever import TITLE_CACHE_PATH
from rag_modules.reranker import load_reranker, load_title_map, rerank_chunks


def summarize_arm(rows, mode, eligible_for_full):
    results = [row[mode] for row in rows]
    metrics = {key: fmean(result["metrics"][key] for result in results) for key in results[0]["metrics"]}
    latencies = [result["rerank_latency_ms"] for result in results]
    p95 = quantiles(latencies, n=20, method="inclusive")[-1] if len(latencies) > 1 else latencies[0]
    return {
        "hit_at_20_count": sum(result["hit_at_20"] for result in results),
        "hit_at_3_count": sum(result["hit_at_3"] for result in results),
        "full_hit_at_3_count": sum(result["full_hit_at_3"] for result in results),
        "eligible_for_full_hit_at_3": eligible_for_full,
        "metrics": metrics,
        "rerank_latency_ms": {"p50": median(latencies), "p95": p95},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=settings.reranker_model_name, help="重排模型名或本地路径")
    parser.add_argument("--device", default=settings.device, help="推理设备，例如 cuda 或 cpu")
    parser.add_argument("--fp16", action="store_true", help="以 FP16 半精度加载重排模型")
    parser.add_argument("--online", action="store_true", help="允许从 HuggingFace/镜像拉取未缓存模型")
    parser.add_argument("--limit", type=int, help="可选：只跑前 N 题做冒烟验证")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须为正整数")

    config, cases = load_replays()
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

    if args.limit is not None:
        cases = cases[: args.limit]
        questions = questions[: args.limit]

    print(f"正在加载文档标题映射表 ({PREPARED_DIR / 'documents.jsonl'})…", flush=True)
    title_map = load_title_map(PREPARED_DIR / "documents.jsonl", cache_path=TITLE_CACHE_PATH)
    print(f"已加载 {len(title_map):,} 条文档标题；正在加载重排模型 {args.model} (device={args.device}, fp16={args.fp16})…", flush=True)

    model = load_reranker(
        args.model,
        device=args.device,
        fp16=args.fp16,
        local_files_only=not args.online,
    )
    # 预热两个分支
    rerank_chunks(model, cases[0]["question"], cases[0]["candidates"], top_k=TOP_K, title_map=None)
    rerank_chunks(model, cases[0]["question"], cases[0]["candidates"], top_k=TOP_K, title_map=title_map)

    rows = []
    queries_with_tail = 0
    tail_chunks_total = 0
    eligible_for_full = 0

    for index, (case, (_, question, qrels)) in enumerate(zip(cases, questions, strict=True)):
        pool = case["candidates"]
        tail_count = sum(1 for hit in pool if hit.get("start_index", 0) > 0 and hit["doc_id"] in title_map)
        if tail_count > 0:
            queries_with_tail += 1
            tail_chunks_total += tail_count
        gold_total = sum(1 for grade in qrels.values() if grade > 0)
        if gold_total >= 3:
            eligible_for_full += 1

        row = {
            "query_id": case["query_id"],
            "pool_size": len(pool),
            "tail_chunks_in_pool": tail_count,
        }
        arms = (("baseline", None), ("title_injected", title_map))
        if index % 2 == 1:
            arms = tuple(reversed(arms))

        for arm_name, active_titles in arms:
            started = perf_counter()
            ranked = rerank_chunks(model, question, pool, top_k=TOP_K, title_map=active_titles)
            elapsed = (perf_counter() - started) * 1000
            if len(ranked) != len(pool[:TOP_K]) or any(not isfinite(item["rerank_score"]) for item in ranked):
                raise ValueError(f"题 {case['query_id']} 的 BGE 重排结果不完整或含无效分数")
            top3_pos = sum(1 for item in ranked[:3] if qrels.get(item["doc_id"], 0) > 0)
            row[arm_name] = {
                "ranking": [
                    {
                        "doc_id": item["doc_id"],
                        "chunk_id": item["chunk_id"],
                        "start_index": item["start_index"],
                        "rerank_score": item["rerank_score"],
                        "relevance": qrels.get(item["doc_id"], 0),
                    }
                    for item in ranked
                ],
                "metrics": score_ranking([item["doc_id"] for item in ranked], qrels),
                "hit_at_20": has_hit(ranked, case["gold"]),
                "hit_at_3": has_hit(ranked[:3], case["gold"]),
                "full_hit_at_3": gold_total >= 3 and top3_pos == 3,
                "rerank_latency_ms": elapsed,
            }

        row["top3_changed"] = (
            ranking_key(row["baseline"]["ranking"][:3]) != ranking_key(row["title_injected"]["ranking"][:3])
        )
        rows.append(row)
        if (index + 1) % 10 == 0 or index + 1 == len(cases):
            print(f"重排标题注入对照 {index + 1}/{len(cases)}", flush=True)

    summary = {
        "queries": len(rows),
        "queries_with_tail_chunks": queries_with_tail,
        "tail_chunks_injected": tail_chunks_total,
        "model": args.model,
        "device": args.device,
        "fp16": args.fp16,
        "baseline": summarize_arm(rows, "baseline", eligible_for_full),
        "title_injected": summarize_arm(rows, "title_injected", eligible_for_full),
        "gained_hit_at_20": [r["query_id"] for r in rows if r["title_injected"]["hit_at_20"] and not r["baseline"]["hit_at_20"]],
        "lost_hit_at_20": [r["query_id"] for r in rows if r["baseline"]["hit_at_20"] and not r["title_injected"]["hit_at_20"]],
        "gained_hit_at_3": [r["query_id"] for r in rows if r["title_injected"]["hit_at_3"] and not r["baseline"]["hit_at_3"]],
        "lost_hit_at_3": [r["query_id"] for r in rows if r["baseline"]["hit_at_3"] and not r["title_injected"]["hit_at_3"]],
        "changed_top3_queries": [r["query_id"] for r in rows if r["top3_changed"]],
    }

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = RESULTS_DIR / f"{run_id}_dev_rerank_title"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", {
        "source_runs": SOURCE_RUNS,
        "split": "dev",
        "query_ids": [r["query_id"] for r in rows],
        "retrieval_units_sha256": config["retrieval_units_sha256"],
        "eval_files_sha256": config["eval_files_sha256"],
        "union_pool_limit": WIDE_K,
        "output_top_k": TOP_K,
        "model": args.model,
        "device": args.device,
        "fp16": args.fp16,
        "title_cache_path": str(TITLE_CACHE_PATH),
    })
    with (output / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"结果目录 {output}")


if __name__ == "__main__":
    main()
