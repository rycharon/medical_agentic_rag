"""按同一批 CMedTEB 题对照固定单轮、查询规划和证据补搜。"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, median, quantiles
from time import perf_counter

from config import settings
from eval.evaluate_cmedteb_retrieval import METRICS, RESULTS_DIR, read_eval_data, write_json
from eval.retrieval_metrics import score_ranking
from rag_modules.cmedteb_retriever import PREPARED_DIR, STRATEGIES, open_cmedteb_retriever
from rag_modules.qa_pipeline import EVIDENCE_TOP_K, run_qa

MODES = ("single", "planned", "agentic")


def evaluate_mode(run_dir, mode, questions, retrieve, *, strategy, generate, initial_times):
    rows = []
    with (run_dir / f"per_query_{mode}.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for index, (query_id, question, qrels) in enumerate(questions, start=1):
            started = perf_counter()
            result = run_qa(
                question, lambda text: retrieve(query_id, text), strategy=strategy, mode=mode,
                generate=generate,
            )
            measured_ms = (perf_counter() - started) * 1000
            initial_ms = initial_times.get(query_id, 0.0)
            ranking = result["trace"]["final_ranking"]
            ranked_ids = [hit["doc_id"] for hit in ranking]
            row = {
                "query_id": query_id, **result,
                "elapsed_ms": measured_ms + initial_ms, "measured_elapsed_ms": measured_ms,
                "shared_initial_ms": initial_ms,
                "metrics": score_ranking(ranked_ids, qrels),
                "relevant_in_top3": [doc_id for doc_id in ranked_ids[:3] if qrels.get(doc_id, 0) > 0],
            }
            rows.append(row)
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()
            if index == len(questions) or index % 10 == 0:
                print(f"{mode} {index}/{len(questions)}", flush=True)

    latencies = [row["elapsed_ms"] for row in rows]
    status_counts = {
        status: sum(row["status"] == status for row in rows)
        for status in sorted({row["status"] for row in rows})
    }
    summary = {
        "mode": mode, "queries": len(rows), "generated_answers": generate,
        "failed": sum(row["status"] not in {"ok", "insufficient_evidence"} for row in rows),
        "status_counts": status_counts,
        "metrics": {metric: fmean(row["metrics"][metric] for row in rows) for metric in METRICS},
        "with_relevant_at_3": sum(bool(row["relevant_in_top3"]) for row in rows),
        "decompose_rate": fmean(
            row["trace"].get("plan", {}).get("action") == "decompose" for row in rows
        ),
        "planning_fallbacks": sum("fallback_reason" in row["trace"].get("plan", {}) for row in rows),
        "mean_retrieval_calls": fmean(row["trace"]["retrieval_calls"] for row in rows),
        "mean_model_calls": fmean(row["trace"]["model_calls"] for row in rows),
        "retry_rate": fmean(row["trace"].get("retry_count", 0) > 0 for row in rows),
        "evidence_check_errors": sum(
            check["status"] == "error"
            for row in rows for check in row["trace"].get("evidence_checks", [])
        ),
        "retry_errors": sum(
            row["trace"].get("retry", {}).get("status", "").endswith("_error") for row in rows
        ),
        "answer_coverage_with_citations": fmean(
            bool(row["citations"]) and row["status"] in {"ok", "insufficient_evidence"} for row in rows
        ) if generate else None,
        "latency_ms": {
            "p50": median(latencies),
            "p95": quantiles(latencies, n=20, method="inclusive")[-1] if len(rows) > 1 else latencies[0],
        },
    }
    print(f"{mode} {summary['metrics']}，失败 {summary['failed']}", flush=True)
    return rows, summary


def compare_modes(before, after, *, before_name="single", after_name="planned"):
    pairs = []
    before_key, after_key = f"{before_name}_relevant_in_top3", f"{after_name}_relevant_in_top3"
    for original, expanded in zip(before, after, strict=True):
        if original["query_id"] != expanded["query_id"]:
            raise ValueError("两组查询顺序不一致")
        if (before_name, after_name) == ("planned", "agentic") and (
            original["trace"]["final_ranking"] != expanded["trace"].get("first_round_ranking")
        ):
            raise ValueError(f"{original['query_id']} 两组首轮排名不一致")
        before_hits, after_hits = original["relevant_in_top3"], expanded["relevant_in_top3"]
        pairs.append({
            "query_id": original["query_id"], before_key: before_hits, after_key: after_hits,
            "entered_top3": [doc_id for doc_id in after_hits if doc_id not in before_hits],
            "left_top3": [doc_id for doc_id in before_hits if doc_id not in after_hits],
            "recall_at_3_delta": expanded["metrics"]["recall@3"] - original["metrics"]["recall@3"],
            "retrieval_calls_delta": expanded["trace"]["retrieval_calls"] - original["trace"]["retrieval_calls"],
            "elapsed_ms_delta": expanded["elapsed_ms"] - original["elapsed_ms"],
        })
    return {
        "gained_top3_hit": sum(not p[before_key] and bool(p[after_key]) for p in pairs),
        "lost_top3_hit": sum(bool(p[before_key]) and not p[after_key] for p in pairs),
        "mean_recall_at_3_delta": fmean(p["recall_at_3_delta"] for p in pairs),
        "per_query": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", action="append", choices=MODES, required=True)
    parser.add_argument("--strategy", choices=STRATEGIES, default="hybrid-rerank")
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--retrieval-only", action="store_true", help="保留所选模式的检索流程，跳过答案生成")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须为正整数")
    modes = tuple(dict.fromkeys(args.mode))
    uses_planning = any(mode != "single" for mode in modes)
    if (uses_planning or not args.retrieval_only) and not settings.llm_api_key:
        parser.error("查询规划、证据检查或答案生成需要项目 .env 中的 LLM_API_KEY")

    questions = read_eval_data(args.split, args.limit)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"_{args.split}_agent"
    run_dir = args.results_dir / run_id
    summaries, rows = {}, {}
    with open_cmedteb_retriever((args.strategy,), device=args.device) as (retriever, config):
        run_dir.mkdir(parents=True)
        write_json(run_dir / "config.json", {
            **config, "modes": modes, "strategy": args.strategy, "split": args.split,
            "query_ids": [query_id for query_id, _, _ in questions],
            "evidence_top_k": EVIDENCE_TOP_K,
            "planner_workers": args.workers,
            "planning_variant": "original-plus-two" if uses_planning else None,
            "shared_first_round": "planned" in modes and "agentic" in modes,
            "elapsed_ms_definition": "measured run time plus cached first-round time if used",
            "llm_model": settings.llm_model_id, "llm_temperature": settings.llm_temperature,
            "retrieval_only": args.retrieval_only,
            "eval_files_sha256": {
                name: hashlib.sha256((PREPARED_DIR / name).read_bytes()).hexdigest()
                for name in ("splits.json", "queries.jsonl", "qrels.jsonl")
            },
        })
        initial, initial_times = {}, {}
        if uses_planning:
            from archive.langgraph_cmedteb_rag.agent.cmedteb_workflow import build_planned_workflow, run_planned_retrieval

            workflow = build_planned_workflow(
                retriever, args.strategy, workers=args.workers, preserve_original=True
            )
            for index, (query_id, question, _) in enumerate(questions, start=1):
                started = perf_counter()
                initial[query_id] = run_planned_retrieval(workflow, question)
                initial_times[query_id] = (perf_counter() - started) * 1000
                if index == len(questions) or index % 10 == 0:
                    print(f"first_round {index}/{len(questions)}", flush=True)
        for mode in modes:
            if mode == "agentic":
                from archive.langgraph_cmedteb_rag.agent.cmedteb_evidence import build_evidence_workflow, run_agentic_retrieval

                evidence_workflow = build_evidence_workflow(retriever, args.strategy)

                def retrieve(query_id, question):
                    return run_agentic_retrieval(evidence_workflow, question, initial[query_id])
            elif mode == "planned":
                def retrieve(query_id, _):
                    return initial[query_id]
            else:
                def retrieve(_, question):
                    return retriever.search(question, args.strategy)
            rows[mode], summaries[mode] = evaluate_mode(
                run_dir, mode, questions, retrieve,
                strategy=args.strategy, generate=not args.retrieval_only,
                initial_times=initial_times if mode != "single" else {},
            )

    write_json(run_dir / "summary.json", summaries)
    if "single" in modes and "planned" in modes:
        write_json(run_dir / "comparison.json", compare_modes(rows["single"], rows["planned"]))
    if "planned" in modes and "agentic" in modes:
        write_json(run_dir / "comparison_planned_agentic.json", compare_modes(
            rows["planned"], rows["agentic"], before_name="planned", after_name="agentic"
        ))
    print(f"结果目录 {run_dir}", flush=True)
    if any(summary["failed"] for summary in summaries.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
