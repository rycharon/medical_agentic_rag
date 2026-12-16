"""用 CMedTEB qrels 评估文档级检索，并保存逐题排名。"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from statistics import fmean, median, quantiles
from time import perf_counter

from config import BASE_DIR
from eval.retrieval_metrics import score_ranking
from rag_modules.cmedteb_retriever import (
    PREPARED_DIR,
    RECALL_DEPTH,
    RERANK_POOL_K,
    STRATEGIES,
    RetrievalError,
    open_cmedteb_retriever,
)

RESULTS_DIR = BASE_DIR / "eval" / "results" / "cmedteb"
METRICS = ("ndcg@10", "recall@3", "recall@20")
HIT_FIELDS = (
    "doc_id", "chunk_id", "start_index", "end_index", "score", "bm25_score",
    "dense_rank", "bm25_rank", "dense_chunk_id", "bm25_chunk_id", "rrf_score", "rerank_score",
)


def read_eval_data(split, limit):
    splits = json.loads((PREPARED_DIR / "splits.json").read_text(encoding="utf-8"))
    query_ids = splits[split][:limit]
    wanted = set(query_ids)
    if not query_ids or len(query_ids) != len(wanted):
        raise ValueError(f"{split} 切分为空或有重复 query_id")

    queries = {}
    with (PREPARED_DIR / "queries.jsonl").open(encoding="utf-8") as file:
        for row in map(json.loads, file):
            if row["query_id"] in wanted:
                queries[row["query_id"]] = row["question"]
    qrels = {query_id: {} for query_id in query_ids}
    with (PREPARED_DIR / "qrels.jsonl").open(encoding="utf-8") as file:
        for row in map(json.loads, file):
            if row["query_id"] in wanted:
                qrels[row["query_id"]][row["doc_id"]] = row["relevance"]
    for query_id in query_ids:
        if query_id not in queries or not any(grade > 0 for grade in qrels[query_id].values()):
            raise ValueError(f"query_id={query_id} 找不到题目或正相关标注")
    return [(query_id, queries[query_id], qrels[query_id]) for query_id in query_ids]


def write_json(path, content):
    path.write_text(
        json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )


def evaluate_query(retriever, strategy, query_id, question, qrels):
    started = perf_counter()
    gold = sorted(doc_id for doc_id, grade in qrels.items() if grade > 0)
    row = {"query_id": query_id, "question": question, "relevant_doc_ids": gold}
    stage = "retrieval"
    try:
        ranking = retriever.search(question, strategy)
        row["latency_ms"] = (perf_counter() - started) * 1000
        stage = "metrics"
        ranked_ids = [item["doc_id"] for item in ranking]
        row["metrics"] = score_ranking(ranked_ids, qrels)
        row["ranking"] = [
            {"rank": rank, "relevance": qrels.get(item["doc_id"], 0),
             **{field: item[field] for field in HIT_FIELDS if field in item}}
            for rank, item in enumerate(ranking, start=1)
        ]
        if any(
            isinstance(value, float) and not isfinite(value)
            for item in row["ranking"] for value in item.values()
        ):
            raise ValueError("排名含无效分数")
        row["matched_doc_ids"] = [doc_id for doc_id in ranked_ids if qrels.get(doc_id, 0) > 0]
        row["status"] = "ok"
    except Exception as exc:
        row.update(
            status="error",
            failure_stage=exc.stage if isinstance(exc, RetrievalError) else stage,
            error=str(exc),
            latency_ms=(perf_counter() - started) * 1000,
            metrics={metric: 0.0 for metric in METRICS}, ranking=[], matched_doc_ids=[],
        )
    return row


def evaluate_strategy(retriever, retrieval_config, strategy, split, questions, results_dir):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"_{split}_{strategy}"
    run_dir = results_dir / run_id
    run_dir.mkdir(parents=True)
    active = {
        "bm25": {"bm25"}, "dense": {"dense"}, "hybrid": {"dense", "bm25"},
        "hybrid-rerank": {"dense", "bm25", "reranker"},
    }
    config = {
        key: value for key, value in retrieval_config.items()
        if key not in {"dense", "bm25", "reranker"} or key in active[strategy]
    }
    config.update(
        strategy=strategy, split=split, query_ids=[query_id for query_id, _, _ in questions],
        eval_files_sha256={
            name: hashlib.sha256((PREPARED_DIR / name).read_bytes()).hexdigest()
            for name in ("splits.json", "queries.jsonl", "qrels.jsonl")
        },
        metric_definition={"ndcg_gain": "2^relevance - 1", "positive_relevance": "> 0",
                           "failed_query_scores": 0},
    )
    write_json(run_dir / "config.json", config)

    rows = []
    total = len(questions)
    with (run_dir / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for index, (query_id, question, qrels) in enumerate(questions, start=1):
            row = evaluate_query(retriever, strategy, query_id, question, qrels)
            rows.append(row)
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if index == total or index % 20 == 0:
                print(f"{strategy} {index}/{total}", flush=True)

    latencies = [row["latency_ms"] for row in rows if row["status"] == "ok"]
    p95 = latencies[0] if latencies else None
    if len(latencies) > 1:
        p95 = quantiles(latencies, n=20, method="inclusive")[-1]
    summary = {
        "strategy": strategy,
        "split": split,
        "queries": total,
        "failed": total - len(latencies),
        "with_relevant_at_3": sum(row["metrics"]["recall@3"] > 0 for row in rows),
        "with_relevant_at_20": sum(row["metrics"]["recall@20"] > 0 for row in rows),
        "metrics": {metric: fmean(row["metrics"][metric] for row in rows) for metric in METRICS},
        "latency_ms_successful": {
            "p50": median(latencies) if latencies else None,
            "p95": p95,
        },
    }
    write_json(run_dir / "summary.json", summary)
    print(f"{strategy} {summary['metrics']}，失败 {summary['failed']}，结果 {run_dir}", flush=True)
    return summary["failed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", action="append", choices=STRATEGIES, required=True)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--limit", type=int, help="仅评估所选切分的前 N 条查询")
    parser.add_argument("--device", help="向量编码与重排设备，默认读取项目配置")
    parser.add_argument("--recall-depth", type=int, default=RECALL_DEPTH, help="hybrid-rerank 单路粗排召回深度")
    parser.add_argument("--rerank-pool-k", type=int, default=RERANK_POOL_K, help="RRF 融合后送入重排的候选数")
    parser.add_argument("--reranker", help="重排模型名称或本地路径，默认读取项目配置")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None, help="是否在 CUDA 上启用 FP16 重排")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须为正整数")
    if args.recall_depth < 1 or args.rerank_pool_k < 1:
        parser.error("--recall-depth 和 --rerank-pool-k 必须为正整数")

    strategies = tuple(dict.fromkeys(args.strategy))
    questions = read_eval_data(args.split, args.limit)
    failures = 0
    with open_cmedteb_retriever(
        strategies,
        device=args.device,
        recall_depth=args.recall_depth,
        rerank_pool_k=args.rerank_pool_k,
        reranker_model=args.reranker,
        reranker_fp16=args.fp16,
    ) as (retriever, config):
        for strategy in strategies:
            failures += evaluate_strategy(
                retriever, config, strategy, args.split, questions, args.results_dir
            )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
