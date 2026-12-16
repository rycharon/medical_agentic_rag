"""评估新版 LlamaIndex Workflows 路由规划与低分直跳/LLM 审计补搜的检索指标。"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, median, quantiles

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.cmedteb_llama_workflow import (
    DEFAULT_LOW_RERANK_SCORE_THRESHOLD,
    MAX_SUBQUERIES,
    build_agentic_workflow,
    run_agentic_workflow,
)
from config import settings
from eval.evaluate_cmedteb_retrieval import METRICS, RESULTS_DIR, read_eval_data, write_json
from eval.retrieval_metrics import score_ranking
from rag_modules.cmedteb_retriever import (
    PREPARED_DIR,
    RECALL_DEPTH,
    RERANK_POOL_K,
    STRATEGIES,
    open_cmedteb_retriever,
)

DEFAULT_BASELINE_DIR = RESULTS_DIR / "20261209T022022615777Z_dev_hybrid-rerank"


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=20, method="inclusive")[-1]


def _score_mode(ranking_ids: list[str], qrels: dict[str, int]) -> dict:
    metrics = score_ranking(ranking_ids, qrels)
    gold_count = sum(1 for grade in qrels.values() if grade > 0)
    top3_hits = [doc_id for doc_id in ranking_ids[:3] if qrels.get(doc_id, 0) > 0]
    return {
        "metrics": metrics,
        "hit_at_3": bool(top3_hits),
        "hit_at_20": any(qrels.get(doc_id, 0) > 0 for doc_id in ranking_ids[:20]),
        "eligible_for_full_hit_at_3": gold_count >= 3,
        "full_hit_at_3": len(top3_hits) == 3,
        "relevant_in_top3": top3_hits,
    }


def _summarize_arm(entries: list[dict], *, latencies: list[float], extra: dict | None = None) -> dict:
    eligible = [e for e in entries if e["eligible_for_full_hit_at_3"]]
    summary = {
        "queries": len(entries),
        "with_relevant_at_3": sum(1 for e in entries if e["hit_at_3"]),
        "with_relevant_at_20": sum(1 for e in entries if e["hit_at_20"]),
        "full_hit_at_3": sum(1 for e in eligible if e["full_hit_at_3"]),
        "eligible_for_full_hit_at_3": len(eligible),
        "metrics": {m: fmean(e["metrics"][m] for e in entries) for m in METRICS},
        "latency_ms": {
            "p50": median(latencies) if latencies else None,
            "p95": _p95(latencies),
        },
    }
    if extra:
        summary.update(extra)
    return summary


def _compare_arms(before_rows: list[dict], after_rows: list[dict], before_key: str, after_key: str) -> dict:
    ndcg_up = ndcg_dn = 0
    hit3_gain: list[str] = []
    hit3_loss: list[str] = []
    hit20_gain: list[str] = []
    hit20_loss: list[str] = []
    for before, after in zip(before_rows, after_rows, strict=True):
        qid = after["query_id"]
        b, a = before[before_key], after[after_key]
        diff = a["metrics"]["ndcg@10"] - b["metrics"]["ndcg@10"]
        if diff > 1e-9:
            ndcg_up += 1
        elif diff < -1e-9:
            ndcg_dn += 1
        if not b["hit_at_3"] and a["hit_at_3"]:
            hit3_gain.append(qid)
        elif b["hit_at_3"] and not a["hit_at_3"]:
            hit3_loss.append(qid)
        if not b["hit_at_20"] and a["hit_at_20"]:
            hit20_gain.append(qid)
        elif b["hit_at_20"] and not a["hit_at_20"]:
            hit20_loss.append(qid)
    return {
        "ndcg_up": ndcg_up,
        "ndcg_down": ndcg_dn,
        "ndcg_same": len(after_rows) - ndcg_up - ndcg_dn,
        "gained_hit_at_3": hit3_gain,
        "lost_hit_at_3": hit3_loss,
        "gained_hit_at_20": hit20_gain,
        "lost_hit_at_20": hit20_loss,
    }


def _load_resumed_rows(
    run_dir: Path,
    expected_qids: set[str],
    *,
    split: str,
    strategy: str,
) -> dict[str, dict]:
    if not run_dir.is_dir():
        raise ValueError(f"续跑目录不存在：{run_dir}")

    cfg_path = run_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("split") != split or cfg.get("strategy") != strategy:
            raise ValueError(
                f"续跑目录配置不一致：目录为 split={cfg.get('split')}, strategy={cfg.get('strategy')}，"
                f"当前参数为 split={split}, strategy={strategy}"
            )

    pq_path = run_dir / "per_query.jsonl"
    rows_by_qid: dict[str, dict] = {}
    if not pq_path.is_file():
        return rows_by_qid

    raw_lines = [line for line in pq_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, line in enumerate(raw_lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if index == len(raw_lines) - 1:
                print(
                    f"警告：检测到 {pq_path} 末尾存在中断残留半行，已自动清理并从第 {index} 条继续。",
                    flush=True,
                )
                clean_text = ("\n".join(raw_lines[:index]) + "\n") if index > 0 else ""
                pq_path.write_text(clean_text, encoding="utf-8", newline="\n")
                break
            raise ValueError(f"续跑文件 {pq_path} 第 {index + 1} 行 JSON 损坏：{exc}") from exc

        qid = row.get("query_id")
        if isinstance(qid, str) and qid in expected_qids and qid not in rows_by_qid:
            rows_by_qid[qid] = row
    return rows_by_qid


def _load_baseline(baseline_dir: Path, questions: list[tuple[str, str, dict[str, int]]]) -> list[dict] | None:
    pq_path = baseline_dir / "per_query.jsonl"
    if not pq_path.is_file():
        return None
    by_qid = {row["query_id"]: row for row in map(json.loads, pq_path.open(encoding="utf-8"))}
    loaded = []
    for qid, _, qrels in questions:
        row = by_qid.get(qid)
        if row is None:
            return None
        ranked_ids = [item["doc_id"] for item in row["ranking"]]
        loaded.append({
            "query_id": qid,
            "single": _score_mode(ranked_ids, qrels),
            "latency_ms": float(row.get("latency_ms", 0.0)),
        })
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, default="hybrid-rerank")
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--limit", type=int, help="可选：只评估前 N 题")
    parser.add_argument("--device", default=settings.device, help="向量编码与重排设备")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=MAX_SUBQUERIES)
    parser.add_argument("--recall-depth", type=int, default=RECALL_DEPTH)
    parser.add_argument("--rerank-pool-k", type=int, default=RERANK_POOL_K)
    parser.add_argument(
        "--low-rerank-threshold",
        type=float,
        default=DEFAULT_LOW_RERANK_SCORE_THRESHOLD,
        help="首轮重排最高分低于该值时直跳补搜；设为负数可关闭",
    )
    parser.add_argument("--with-generation", action="store_true", help="同时执行最终答案生成，默认仅评测检索")
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR, help="同口径单轮基线目录")
    parser.add_argument("--resume", type=Path, help="从已有评测结果目录断点续跑（跳过 per_query.jsonl 中已完成的题目）")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须为正整数")

    threshold = None if (args.low_rerank_threshold is not None and args.low_rerank_threshold < 0) else args.low_rerank_threshold
    questions = read_eval_data(args.split, args.limit)
    baseline_rows = _load_baseline(args.baseline_dir, questions) if args.baseline_dir else None

    expected_qids = {qid for qid, _, _ in questions}
    if args.resume is not None:
        run_dir = args.resume
        rows_by_qid = _load_resumed_rows(run_dir, expected_qids, split=args.split, strategy=args.strategy)
        remaining_count = len(questions) - len(rows_by_qid)
        print(
            f"断点续跑目录 {run_dir}：已复用 {len(rows_by_qid)}/{len(questions)} 题，剩余 {remaining_count} 题",
            flush=True,
        )
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"_{args.split}_agentic_retrieval"
        run_dir = args.results_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        rows_by_qid = {}

    pending_questions = [(qid, q, qrels) for qid, q, qrels in questions if qid not in rows_by_qid]
    if pending_questions and not settings.llm_api_key:
        parser.error("路由规划、证据检查或补搜改写需要项目 .env 中的 LLM_API_KEY")

    total = len(questions)
    if pending_questions:
        with open_cmedteb_retriever(
            (args.strategy,),
            device=args.device,
            recall_depth=args.recall_depth,
            rerank_pool_k=args.rerank_pool_k,
        ) as (retriever, retrieval_config):
            write_json(run_dir / "config.json", {
                **retrieval_config,
                "strategy": args.strategy,
                "split": args.split,
                "query_ids": [qid for qid, _, _ in questions],
                "planner_workers": args.workers,
                "preserve_original": True,
                "low_rerank_score_threshold": threshold,
                "enable_generation": args.with_generation,
                "llm_model": settings.llm_model_id,
                "llm_temperature": settings.llm_temperature,
                "baseline_dir": str(args.baseline_dir) if baseline_rows is not None else None,
                "eval_files_sha256": {
                    name: hashlib.sha256((PREPARED_DIR / name).read_bytes()).hexdigest()
                    for name in ("splits.json", "queries.jsonl", "qrels.jsonl")
                },
            })

            workflow = build_agentic_workflow(
                retriever,
                strategy=args.strategy,
                workers=args.workers,
                preserve_original=True,
                enable_planning=True,
                enable_evidence_retry=True,
                enable_generation=args.with_generation,
                low_rerank_score_threshold=threshold,
            )

            file_mode = "a" if args.resume is not None and (run_dir / "per_query.jsonl").is_file() else "w"
            with (run_dir / "per_query.jsonl").open(file_mode, encoding="utf-8", newline="\n") as out_file:
                for qid, question, qrels in pending_questions:
                    res = run_agentic_workflow(workflow, question)
                    trace = res["trace"]
                    timings = trace.get("timings", {})
                    planned_ids = [item["doc_id"] for item in trace.get("first_round_ranking", [])]
                    agentic_ids = [item["doc_id"] for item in trace.get("final_ranking", [])]

                    planned_latency = float(
                        timings.get("planning_ms", 0.0)
                        + timings.get("retrieval_ms", 0.0)
                        + timings.get("rerank_ms", 0.0)
                    )
                    row = {
                        "query_id": qid,
                        "question": question,
                        "status": res["status"],
                        "elapsed_ms": float(res["elapsed_ms"]),
                        "planned_elapsed_ms": planned_latency,
                        "planned": _score_mode(planned_ids, qrels),
                        "agentic": _score_mode(agentic_ids, qrels),
                        "trace": trace,
                        **({"answer": res["answer"], "citations": res["citations"]} if args.with_generation else {}),
                    }
                    rows_by_qid[qid] = row
                    out_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    out_file.flush()

                    done_count = len(rows_by_qid)
                    if done_count == total or done_count % 5 == 0:
                        cur_rows = list(rows_by_qid.values())
                        cur_ndcg = fmean(r["agentic"]["metrics"]["ndcg@10"] for r in cur_rows)
                        cur_h3 = sum(1 for r in cur_rows if r["agentic"]["hit_at_3"])
                        cur_h20 = sum(1 for r in cur_rows if r["agentic"]["hit_at_20"])
                        print(
                            f"[{done_count}/{total}] agentic nDCG@10={cur_ndcg:.4f}, Hit@3={cur_h3}/{done_count}, "
                            f"Hit@20={cur_h20}/{done_count}, last={qid} ({res['elapsed_ms']:.0f}ms)",
                            flush=True,
                        )

    rows = [rows_by_qid[qid] for qid, _, _ in questions]

    planned_summary = _summarize_arm(
        [r["planned"] for r in rows],
        latencies=[r["planned_elapsed_ms"] for r in rows],
        extra={
            "decompose_rate": fmean(r["trace"].get("plan", {}).get("action") == "decompose" for r in rows),
            "planning_fallbacks": sum("fallback_reason" in r["trace"].get("plan", {}) for r in rows),
            "mean_first_round_retrieval_calls": fmean(len(r["trace"].get("branches", [])) for r in rows),
        },
    )
    agentic_summary = _summarize_arm(
        [r["agentic"] for r in rows],
        latencies=[r["elapsed_ms"] for r in rows],
        extra={
            "status_counts": {
                s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})
            },
            "decompose_rate": planned_summary["decompose_rate"],
            "retry_rate": fmean(r["trace"].get("retry_count", 0) > 0 for r in rows),
            "low_score_fast_retry_count": sum(
                any(c.get("status") == "skipped_low_rerank_score" for c in r["trace"].get("evidence_checks", []))
                for r in rows
            ),
            "llm_initial_audit_count": sum(
                any(c.get("round") == "initial" and c.get("status") == "ok" for c in r["trace"].get("evidence_checks", []))
                for r in rows
            ),
            "llm_post_retry_audit_count": sum(
                any(c.get("round") == "after_retry" and c.get("status") == "ok" for c in r["trace"].get("evidence_checks", []))
                for r in rows
            ),
            "top3_changed_count": sum(bool(r["trace"].get("retry", {}).get("top3_changed")) for r in rows),
            "mean_retrieval_calls": fmean(r["trace"].get("retrieval_calls", 0) for r in rows),
            "mean_model_calls": fmean(r["trace"].get("model_calls", 0) for r in rows),
        },
    )

    summary: dict = {
        "planned": planned_summary,
        "agentic": agentic_summary,
        "comparisons": {
            "agentic_vs_planned": _compare_arms(rows, rows, "planned", "agentic"),
        },
    }
    if baseline_rows is not None:
        summary["single"] = _summarize_arm(
            [b["single"] for b in baseline_rows],
            latencies=[b["latency_ms"] for b in baseline_rows],
            extra={"baseline_dir": str(args.baseline_dir)},
        )
        summary["comparisons"]["planned_vs_single"] = _compare_arms(baseline_rows, rows, "single", "planned")
        summary["comparisons"]["agentic_vs_single"] = _compare_arms(baseline_rows, rows, "single", "agentic")

    write_json(run_dir / "summary.json", summary)
    print(f"\n评测完成，结果目录: {run_dir}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
