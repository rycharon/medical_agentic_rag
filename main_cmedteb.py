"""CMedTEB 问答 CLI，支持 LlamaIndex Workflows Agentic、单轮引擎、原生单轮和排名回放。"""

import argparse
import hashlib
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from rag_modules.cmedteb_retriever import PREPARED_DIR, STRATEGIES, open_cmedteb_retriever
from rag_modules.qa_pipeline import EVIDENCE_TOP_K, run_qa


def _read_record(path, field, identifier):
    with path.open(encoding="utf-8") as file:
        for record in map(json.loads, file):
            if record[field] == identifier:
                return record
    raise ValueError(f"{path.name} 里没有 {field}={identifier}")


def read_replay(run_dir, query_id):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if config["strategy"] not in STRATEGIES or len(config["retrieval_units_sha256"]) != 64:
        raise ValueError("评测配置缺少有效的检索策略或分块文件 SHA-256")
    row = _read_record(run_dir / "per_query.jsonl", "query_id", query_id)
    query = _read_record(PREPARED_DIR / "queries.jsonl", "query_id", query_id)
    if row["status"] != "ok" or query["question"] != row["question"]:
        raise ValueError(f"query_id={query_id} 的排名不可回放，或题干与当前数据不一致")
    return query["question"], config, row["ranking"]


def load_replay_ranking(ranking, units_sha256):
    required = {hit["chunk_id"]: hit for hit in ranking[:EVIDENCE_TOP_K]}
    if not required:
        return []
    units = {}
    digest = hashlib.sha256()
    with (PREPARED_DIR / "retrieval_units.jsonl").open("rb") as file:
        for line in file:
            digest.update(line)
            if units.keys() != required.keys():
                record = json.loads(line)
                if record["chunk_id"] in required:
                    units[record["chunk_id"]] = record
    if digest.hexdigest() != units_sha256:
        raise ValueError("当前分块文件与评测记录的 SHA-256 不一致")
    if missing := required.keys() - units.keys():
        raise ValueError(f"当前分块文件缺少 {', '.join(sorted(missing))}")

    documents = {}
    wanted_docs = {record["doc_id"] for record in units.values()}
    with (PREPARED_DIR / "documents.jsonl").open(encoding="utf-8") as file:
        for document in map(json.loads, file):
            if document["doc_id"] in wanted_docs:
                documents[document["doc_id"]] = document["text"]
                if documents.keys() == wanted_docs:
                    break
    for chunk_id, unit in units.items():
        expected = required[chunk_id]
        doc_id, start, end = unit["doc_id"], unit["start_index"], unit["end_index"]
        if any(unit[field] != expected[field] for field in ("doc_id", "start_index", "end_index")):
            raise ValueError(f"分块 {chunk_id} 的文档归属或字符区间与排名记录不一致")
        if doc_id not in documents or documents[doc_id][start:end] != unit["text"]:
            raise ValueError(f"分块 {chunk_id} 无法从文档 {doc_id} 还原")

    return [
        {**hit, "text": units[hit["chunk_id"]]["text"]} if index < EVIDENCE_TOP_K else hit
        for index, hit in enumerate(ranking)
    ]


def print_result(result):
    trace = result["trace"]
    print(f"问题　{result['question']}")
    if result["answer"]:
        print(f"回答\n{result['answer']}")
    for item in result["citations"]:
        print(
            f"\n[{item['number']}] doc_id={item['doc_id']} | chunk_id={item['chunk_id']} | "
            f"字符 [{item['start_index']}, {item['end_index']})\n{item['text']}"
        )
    print(
        f"\n状态 {result['status']} | {trace['source']}/{trace['strategy']} | "
        f"检索 {trace['retrieval_calls']} 次 | 模型 {trace['model_calls']} 次"
    )
    if timings := trace.get("timings"):
        parts = []
        for label, key in (
            ("规划", "planning_ms"),
            ("检索", "retrieval_ms"),
            ("重排", "rerank_ms"),
            ("审证", "evidence_check_ms"),
            ("改写", "rewrite_ms"),
            ("补搜", "retry_retrieval_ms"),
            ("生成", "generation_ms"),
        ):
            if key in timings:
                parts.append(f"{label} {timings[key]:.0f} ms")
        parts.append(f"总计 {result.get('elapsed_ms', 0):.0f} ms")
        print(f"{trace.get('framework', 'llamaindex')} 耗时分析 | " + " | ".join(parts))
    if plan := trace.get("plan"):
        print(f"规划 {plan['action']} | {plan['reason']}")
        if fallback := plan.get("fallback_reason"):
            print(f"回退原因 {fallback}")
        for branch in trace["branches"]:
            print(f"  {branch['status']} | {branch['latency_ms']:.0f} ms | {branch['query']}")
    for check in trace.get("evidence_checks", []):
        decision = "充分" if check.get("sufficient") else "不足"
        if check["status"] != "ok":
            decision = check["error"] if check["status"] == "error" else "未取得可检查的证据"
        print(f"证据检查 {check['round']} | {decision}")
        for gap in check.get("missing_aspects", []):
            print(f"  缺口 {gap}")
    if retry := trace.get("retry"):
        print(f"补搜 {retry['status']} | {retry.get('query', '')} | 终止 {trace['stop_reason']}")
    if trace["invalid_citation_numbers"]:
        print(f"无效引用编号 {trace['invalid_citation_numbers']}")
    if error := trace.get("error"):
        http = f"（HTTP {error['http_status']}）" if "http_status" in error else ""
        print(f"{error['stage']} {error['message']}{http}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--strategy", choices=STRATEGIES, help="实时检索策略")
    inputs.add_argument("--replay-dir", type=Path, help="包含 config.json 和 per_query.jsonl 的评测目录")
    parser.add_argument("--mode", choices=("agentic", "llamaindex", "planned", "single"), default="agentic")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3, help="拆解检索并发上限")
    parser.add_argument("--question", help="实时提问，省略时从终端读取")
    parser.add_argument("--query-id", help="回放评测日志中的查询 ID")
    parser.add_argument("--device", help="实时向量检索与重排设备")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出回答、引用和轨迹")
    args = parser.parse_args()

    if args.replay_dir is not None:
        if args.mode not in ("single", "llamaindex"):
            parser.error("排名回放使用 single 模式")
        if not args.query_id or args.question is not None:
            parser.error("--replay-dir 需要 --query-id，题干取自评测记录")
        try:
            question, config, ranking = read_replay(args.replay_dir, args.query_id)
        except (OSError, TypeError, KeyError, ValueError) as exc:
            parser.exit(1, f"回放输入读取失败　{exc}\n")
        result = run_qa(
            question, lambda _: load_replay_ranking(ranking, config["retrieval_units_sha256"]),
            strategy=config["strategy"], source="replay",
        )
        result["trace"]["query_id"] = args.query_id
        result["trace"]["replay_run"] = args.replay_dir.name
        result["trace"]["retrieval_units_sha256"] = config["retrieval_units_sha256"]
    else:
        if args.query_id is not None:
            parser.error("--query-id 需要搭配 --replay-dir")
        question = args.question
        if question is None:
            print("请输入 CMedTEB 问题", file=sys.stderr)
            question = sys.stdin.readline()

        if args.mode == "llamaindex":
            from rag_modules.cmedteb_llama_engine import build_cmedteb_query_engine

            with redirect_stdout(sys.stderr):
                with open_cmedteb_retriever((args.strategy,), device=args.device) as (retriever, _):
                    engine = build_cmedteb_query_engine(retriever, strategy=args.strategy)
                    result = engine.query_dict(question)
        elif args.mode in ("planned", "agentic"):
            from agent.cmedteb_llama_workflow import build_agentic_workflow, run_agentic_workflow

            with redirect_stdout(sys.stderr):
                with open_cmedteb_retriever((args.strategy,), device=args.device) as (retriever, _):
                    workflow = build_agentic_workflow(
                        retriever,
                        args.strategy,
                        workers=args.workers,
                        preserve_original=True,
                        enable_planning=True,
                        enable_evidence_retry=(args.mode == "agentic"),
                    )
                    result = run_agentic_workflow(workflow, question)
        else:
            def retrieve(query):
                with redirect_stdout(sys.stderr):
                    with open_cmedteb_retriever((args.strategy,), device=args.device) as (retriever, _):
                        return retriever.search(query, args.strategy)

            result = run_qa(question, retrieve, strategy=args.strategy, mode=args.mode)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_result(result)
    return int(result["status"] not in {"ok", "insufficient_evidence"})


if __name__ == "__main__":
    raise SystemExit(main())
