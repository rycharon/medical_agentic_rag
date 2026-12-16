"""复用 CMedTEB 检索日志中的证据，评估作答与引用并导出忠实度输入。"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median, quantiles

from config import BASE_DIR, settings
from eval.evaluate_cmedteb_retrieval import RESULTS_DIR, write_json

MODES = ("single", "planned", "agentic")
from rag_modules.cmedteb_retriever import PREPARED_DIR
from rag_modules.qa_pipeline import EVIDENCE_TOP_K, RetrievalOutcome, ranking_refs, run_qa, select_evidence

SAMPLE_FILE = BASE_DIR / "eval" / "cmedteb_generation_sample.json"
ANSWER_STATUSES = {"ok", "insufficient_evidence"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def choose_queries(config, splits, splits_digest, *, dry_run, limit):
    run_ids = config["query_ids"]
    source_ids = splits[config["split"]]
    if not run_ids or run_ids != source_ids[:len(run_ids)]:
        raise ValueError("检索日志中的题目与切分清单不一致")
    if dry_run and config["split"] == "dev":
        return run_ids[:limit]
    if config["split"] != "holdout" or run_ids != source_ids:
        raise ValueError("正式生成评测需要完整的 holdout 检索结果")

    sample = read_json(SAMPLE_FILE)
    if (
        sample["split"] != "holdout" or sample["population_size"] != len(source_ids)
        or sample["seed"] != 42 or sample["sample_size"] != 50
        or sample["splits_sha256"] != splits_digest
    ):
        raise ValueError("生成评测抽样清单与冻结配置不一致")
    expected = sorted(source_ids, key=lambda query_id: (
        hashlib.sha256(f"42:{query_id}".encode("utf-8")).hexdigest(), query_id,
    ))[:50]
    if sample["query_ids"] != expected or len(set(expected)) != 50:
        raise ValueError("生成评测题目与固定抽样规则不一致")
    return expected[:limit]


def validate_sources(evidence, prepared_dir, expected_units_digest):
    wanted = {item["chunk_id"] for item in evidence}
    units = {}
    digest = hashlib.sha256()
    with (prepared_dir / "retrieval_units.jsonl").open("rb") as file:
        for line in file:
            digest.update(line)
            if len(units) < len(wanted):
                unit = json.loads(line)
                if unit["chunk_id"] in wanted:
                    units[unit["chunk_id"]] = unit
    if digest.hexdigest() != expected_units_digest or units.keys() != wanted:
        raise ValueError("分块文件版本与检索日志不一致，或有证据分块无法回查")

    wanted_docs = {item["doc_id"] for item in evidence}
    docs = {}
    if wanted_docs:
        for row in read_jsonl(prepared_dir / "documents.jsonl"):
            if row["doc_id"] in wanted_docs:
                docs[row["doc_id"]] = row["text"]
                if docs.keys() == wanted_docs:
                    break
    for item in evidence:
        doc_id, chunk_id = item["doc_id"], item["chunk_id"]
        start, end, text = item["start_index"], item["end_index"], item["text"]
        unit = units[chunk_id]
        if (
            any(item[key] != unit[key] for key in ("doc_id", "start_index", "end_index", "text"))
            or doc_id not in docs or docs[doc_id][start:end] != text
        ):
            raise ValueError(f"证据 {chunk_id} 与准备数据的原文区间不一致")


def load_inputs(run_dir, modes, *, dry_run, limit):
    config = read_json(run_dir / "config.json")
    summary = read_json(run_dir / "summary.json")
    run_ids = config["query_ids"]
    if config["retrieval_only"] is not True or config["evidence_top_k"] != EVIDENCE_TOP_K:
        raise ValueError("请选择使用 Top‑3 证据预算的检索评测结果")
    if set(modes) - set(config["modes"]):
        raise ValueError("检索日志缺少所选模式")
    if not dry_run and not config["shared_first_round"]:
        raise ValueError("正式对照要求 planned 和 agentic 共享首轮排名")

    for name in ("splits.json", "queries.jsonl"):
        if file_digest(PREPARED_DIR / name) != config["eval_files_sha256"][name]:
            raise ValueError(f"{name} 的版本与检索评测不一致")
    ids = choose_queries(
        config, read_json(PREPARED_DIR / "splits.json"), config["eval_files_sha256"]["splits.json"],
        dry_run=dry_run, limit=limit,
    )
    wanted = set(ids)
    questions = {
        row["query_id"]: row["question"].strip()
        for row in read_jsonl(PREPARED_DIR / "queries.jsonl") if row["query_id"] in wanted
    }
    if questions.keys() != wanted:
        raise ValueError("生成评测题在准备后的查询文件中不完整")

    cases, all_evidence = {}, []
    for mode in modes:
        rows = list(read_jsonl(run_dir / f"per_query_{mode}.jsonl"))
        if [row["query_id"] for row in rows] != run_ids or summary[mode]["queries"] != len(run_ids):
            raise ValueError(f"{mode} 逐题日志不完整，或题目顺序与运行配置不一致")
        selected = {row["query_id"]: row for row in rows if row["query_id"] in wanted}
        cases[mode] = [selected[query_id] for query_id in ids]
        for row in cases[mode]:
            trace = row["trace"]
            evidence = select_evidence(trace["evidence"])
            if row["question"] != questions[row["query_id"]] or trace["mode"] != mode:
                raise ValueError(f"{mode} 题 {row['query_id']} 的题干或模式不一致")
            if evidence != trace["evidence"] or ranking_refs(evidence) != trace["final_ranking"][:EVIDENCE_TOP_K]:
                raise ValueError(f"{mode} 题 {row['query_id']} 的 Top‑3 证据与排名不一致")
            all_evidence.extend(evidence)
    if {"planned", "agentic"} <= cases.keys():
        for planned, agentic in zip(cases["planned"], cases["agentic"], strict=True):
            if planned["trace"]["final_ranking"] != agentic["trace"]["first_round_ranking"]:
                raise ValueError(f"题 {planned['query_id']} 的两组首轮排名不一致")
    validate_sources(all_evidence, PREPARED_DIR, config["retrieval_units_sha256"])
    return config, ids, cases


def generate_case(row, mode, strategy):
    previous = row["trace"]
    state = {}
    if previous.get("missing_aspects"):
        state["missing_aspects"] = previous["missing_aspects"]
    if row["status"] not in ANSWER_STATUSES:
        state["error"] = previous.get("error") or {"stage": "retrieval_replay", "message": row["status"]}
    outcome = RetrievalOutcome(previous["evidence"], state)
    result = run_qa(row["question"], lambda _: outcome, strategy=strategy, mode=mode, source="replay")
    return {
        "query_id": row["query_id"], "retrieval_status": row["status"], **result,
        "generated_answer": bool(result["answer"]) and result["trace"]["model_calls"] > 0,
    }


def faithfulness_record(row, mode):
    if not row["generated_answer"]:
        return None
    evidence = row["trace"]["evidence"]
    return {
        "query_id": row["query_id"], "mode": mode,
        "user_input": row["question"], "response": row["answer"],
        "retrieved_contexts": [item["text"] for item in evidence],
        "context_chunk_ids": [item["chunk_id"] for item in evidence],
    }


def summarize(rows):
    counts = Counter(row["status"] for row in rows)
    valid = sum(len(row["citations"]) for row in rows)
    invalid = sum(len(row["trace"]["invalid_citation_numbers"]) for row in rows)
    cited_answers = sum(bool(row["citations"]) and row["status"] in ANSWER_STATUSES for row in rows)
    latencies = [row["trace"]["latency_ms"]["generation"] for row in rows if row["generated_answer"]]
    p95 = latencies[0] if latencies else None
    if len(latencies) > 1:
        p95 = quantiles(latencies, n=20, method="inclusive")[-1]
    return {
        "queries": len(rows), "status_counts": dict(counts),
        "failed": sum(row["status"] not in ANSWER_STATUSES for row in rows),
        "generated_answers": sum(row["generated_answer"] for row in rows),
        "answer_coverage_with_citations": cited_answers / len(rows),
        "full_answers_with_citations": sum(row["status"] == "ok" and bool(row["citations"]) for row in rows),
        "partial_answers_with_citations": sum(
            row["status"] == "insufficient_evidence" and bool(row["citations"]) for row in rows
        ),
        "citation_location_success_rate": valid / (valid + invalid) if valid + invalid else None,
        "located_citations": valid, "invalid_citations": invalid,
        "answers_without_citation_markers": sum(
            row["generated_answer"] and not row["citations"] and not row["trace"]["invalid_citation_numbers"]
            for row in rows
        ),
        "generation_latency_ms": {"p50": median(latencies) if latencies else None, "p95": p95},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="已完成的 Agent 检索评测目录")
    parser.add_argument("--dry-run", action="store_true", help="本地核验题干、排名与原文")
    parser.add_argument("--mode", action="append", choices=MODES, help="仅供预检选择日志模式")
    parser.add_argument("--limit", type=int, help="仅供预检限制题数")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须为正整数")
    if not args.dry_run and (args.mode is not None or args.limit is not None):
        parser.error("--mode 和 --limit 用于预检，正式生成评测使用固定的 50 题和三种模式")
    modes = tuple(dict.fromkeys(args.mode or MODES))
    run_dir = args.run_dir.resolve()
    try:
        config, ids, cases = load_inputs(run_dir, modes, dry_run=args.dry_run, limit=args.limit)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"生成评测输入校验失败：{exc}\n")
    if args.dry_run:
        print(f"预检通过：{config['split']}，{len(ids)} 题，模式 {'、'.join(modes)}。")
        return

    if not settings.llm_api_key:
        parser.error("项目 .env 缺少 LLM_API_KEY")
    if (settings.llm_model_id, settings.llm_temperature) != (config["llm_model"], config["llm_temperature"]):
        parser.error("当前生成模型或温度与冻结的检索评测配置不一致")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.results_dir / f"{run_id}_{config['split']}_generation"
    output.mkdir(parents=True)
    write_json(output / "config.json", {
        "retrieval_run": str(run_dir), "retrieval_config_sha256": file_digest(run_dir / "config.json"),
        "retrieval_units_sha256": config["retrieval_units_sha256"], "split": config["split"],
        "eval_files_sha256": config["eval_files_sha256"],
        "sample_manifest_sha256": file_digest(SAMPLE_FILE), "query_ids": ids,
        "modes": modes, "strategy": config["strategy"], "evidence_top_k": EVIDENCE_TOP_K,
        "model": settings.llm_model_id, "temperature": settings.llm_temperature,
    })
    summaries = {}
    with (output / "faithfulness_input.jsonl").open("w", encoding="utf-8", newline="\n") as faithfulness:
        for mode, original in cases.items():
            rows = []
            with (output / f"per_query_{mode}.jsonl").open("w", encoding="utf-8", newline="\n") as file:
                for index, case in enumerate(original, 1):
                    row = generate_case(case, mode, config["strategy"])
                    rows.append(row)
                    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    file.flush()
                    if sample := faithfulness_record(row, mode):
                        faithfulness.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")
                        faithfulness.flush()
                    if index % 5 == 0 or index == len(original):
                        print(f"{mode} {index}/{len(original)}", flush=True)
            summaries[mode] = summarize(rows)
    write_json(output / "summary.json", summaries)
    print(f"生成评测结果 {output}", flush=True)
    if any(summary["failed"] for summary in summaries.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
