"""评测 LlamaIndex 架构在 CMedTEB 医学问答上的效果与延迟。

自动从 cmedteb_generation_sample.json 选取前 N 条样本，
执行 LlamaIndex 检索与生成，评测：
1. 完整回答率 (ok 比例) 与部分回答率 (insufficient_evidence 比例)
2. 引用覆盖率与引用准确率 (是否全部定位到底层 40,641 块的真实文档)
3. 耗时拆解 (P50/P95: 检索耗时、重排耗时、大模型生成耗时、端到端耗时)
4. 输出对比评测结果至 eval/results/cmedteb/
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median, quantiles

# 确保项目根目录在 sys.path 中
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.cmedteb_llama_workflow import build_agentic_workflow, run_agentic_workflow
from config import BASE_DIR, settings
from rag_modules.cmedteb_llama_engine import build_cmedteb_query_engine
from rag_modules.cmedteb_retriever import PREPARED_DIR, open_cmedteb_retriever

SAMPLE_FILE = BASE_DIR / "eval" / "cmedteb_generation_sample.json"
RESULTS_DIR = BASE_DIR / "eval" / "results" / "cmedteb"


def p95(values):
    if not values:
        return 0.0
    if len(values) < 2:
        return values[0]
    return quantiles(values, n=20)[18]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="agentic", choices=("agentic", "llamaindex"), help="评测模式：Workflow Agentic 或标准单轮")
    parser.add_argument("--strategy", default="hybrid-rerank", choices=("bm25", "dense", "hybrid", "hybrid-rerank"))
    parser.add_argument("--limit", type=int, default=5, help="评测题目数量")
    parser.add_argument("--device", default=settings.device, help="推理设备")
    args = parser.parse_args()

    sample = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    query_ids = sample["query_ids"][:args.limit]

    # 读取题目文本
    queries_map = {}
    with (PREPARED_DIR / "queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item["query_id"] in query_ids:
                queries_map[item["query_id"]] = item["question"]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RESULTS_DIR / f"{timestamp}_llamaindex_{args.mode}_{args.strategy}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== 开始评测 LlamaIndex ({args.mode}, 策略: {args.strategy}, 样本数: {len(query_ids)}) ===")

    results = []
    with open_cmedteb_retriever((args.strategy,), device=args.device) as (retriever, config):
        if args.mode == "agentic":
            workflow = build_agentic_workflow(retriever, strategy=args.strategy, preserve_original=True)
            run_one = lambda q: run_agentic_workflow(workflow, q)
        else:
            engine = build_cmedteb_query_engine(retriever, strategy=args.strategy)
            run_one = engine.query_dict

        for idx, qid in enumerate(query_ids, start=1):
            question = queries_map[qid]
            print(f"[{idx}/{len(query_ids)}] QID: {qid} | 问题: {question[:30]}...")
            res = run_one(question)
            res["query_id"] = qid
            results.append(res)
            print(f"    状态: {res['status']} | 引用数: {len(res['citations'])} | 耗时: {res['elapsed_ms']:.0f}ms")

    # 汇总指标
    total = len(results)
    ok_count = sum(1 for r in results if r["status"] == "ok")
    insufficient_count = sum(1 for r in results if r["status"] == "insufficient_evidence")
    error_count = total - ok_count - insufficient_count

    total_citations = sum(len(r["citations"]) for r in results)
    invalid_citations = sum(len(r["trace"].get("invalid_citation_numbers", [])) for r in results)

    latencies = [r["elapsed_ms"] for r in results]
    retrieval_lats = [r["trace"]["timings"].get("retrieval_ms", 0.0) for r in results]
    rerank_lats = [r["trace"]["timings"].get("rerank_ms", 0.0) for r in results]
    gen_lats = [r["trace"]["timings"].get("generation_ms", 0.0) for r in results]

    summary = {
        "framework": "llamaindex-workflows" if args.mode == "agentic" else "llamaindex",
        "mode": args.mode,
        "strategy": args.strategy,
        "sample_size": total,
        "status_counts": {
            "ok": ok_count,
            "insufficient_evidence": insufficient_count,
            "error": error_count,
        },
        "full_answer_rate": round(ok_count / total, 4) if total else 0.0,
        "citation_validity_rate": round((total_citations - invalid_citations) / total_citations, 4) if total_citations else 1.0,
        "total_citations": total_citations,
        "invalid_citations": invalid_citations,
        "decompose_rate": round(sum(1 for r in results if r["trace"].get("plan", {}).get("action") == "decompose") / total, 4) if total else 0.0,
        "retry_rate": round(sum(1 for r in results if r["trace"].get("retry_count", 0) > 0) / total, 4) if total else 0.0,
        "latency_ms": {
            "total_p50": round(median(latencies), 2),
            "total_p95": round(p95(latencies), 2),
            "retrieval_p50": round(median(retrieval_lats), 2),
            "rerank_p50": round(median(rerank_lats), 2),
            "generation_p50": round(median(gen_lats), 2),
        },
    }

    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (run_dir / "per_query.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== LlamaIndex 评测完成 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"详细记录已保存至: {run_dir}")


if __name__ == "__main__":
    main()
