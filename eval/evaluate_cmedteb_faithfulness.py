"""用 RAGAS 在三组共同作答的验收题上计算忠实度。"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import fmean
from time import perf_counter
from urllib.parse import urlsplit

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
RESULTS_DIR = BASE_DIR / "eval" / "results" / "cmedteb"
MODES = ("single", "planned", "agentic")
JUDGE_TEMPERATURE = 0.1
JUDGE_MAX_TOKENS = 4096
JUDGE_TIMEOUT = 90


def judge_options(model):
    """Keep Qwen Flash's non-streaming judge calls out of thinking mode."""
    if model.strip().casefold() == "qwen3.8-flash":
        return {"extra_body": {"enable_thinking": False}}
    return {}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return list(map(json.loads, file))


def load_scoring_input(run_dir):
    config = read_json(run_dir / "config.json")
    summary = read_json(run_dir / "summary.json")
    sample = BASE_DIR / "eval" / "cmedteb_generation_sample.json"
    expected = read_json(sample)["query_ids"]
    if config["split"] != "holdout" or set(config["modes"]) != set(MODES):
        raise ValueError("请选择包含三种模式的验收集生成结果")
    if config["query_ids"] != expected or config["sample_manifest_sha256"] != hashlib.sha256(sample.read_bytes()).hexdigest():
        raise ValueError("生成记录与冻结的 50 题样本清单不一致")

    path = run_dir / "faithfulness_input.jsonl"
    examples = {}
    generated = {mode: set() for mode in MODES}
    for row in read_jsonl(path):
        query_id, mode = row["query_id"], row["mode"]
        key = (query_id, mode)
        if mode not in MODES or query_id not in expected or key in examples:
            raise ValueError(f"忠实度输入中的题目或模式重复或无效 {key}")
        examples[key] = row
        generated[mode].add(query_id)

    for mode in MODES:
        rows = read_jsonl(run_dir / f"per_query_{mode}.jsonl")
        if [row["query_id"] for row in rows] != expected:
            raise ValueError(f"{mode} 逐题生成记录不完整")
        made = [row for row in rows if row["generated_answer"]]
        if summary[mode]["generated_answers"] != len(made) or generated[mode] != {row["query_id"] for row in made}:
            raise ValueError(f"{mode} 的评分输入与实际生成记录不一致")
        for row in made:
            item = examples[row["query_id"], mode]
            evidence = row["trace"]["evidence"]
            if (
                item["user_input"] != row["question"] or item["response"] != row["answer"]
                or not evidence or item["retrieved_contexts"] != [hit["text"] for hit in evidence]
                or item["context_chunk_ids"] != [hit["chunk_id"] for hit in evidence]
            ):
                raise ValueError(f"{mode} 题 {row['query_id']} 的回答或入模证据不一致")
    common = [query_id for query_id in expected if all(query_id in generated[mode] for mode in MODES)]
    if not common:
        raise ValueError("三组没有共同作答的题目")
    return {
        "modes": MODES,
        "split": config["split"],
        "sample_manifest_sha256": config["sample_manifest_sha256"],
        "generation_run": str(run_dir),
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "generation_summary": {
            mode: {
                "answer_coverage_with_citations": summary[mode]["answer_coverage_with_citations"],
                "full_answer_rate": round(summary[mode]["full_answers_with_citations"] / len(expected), 4),
            }
            for mode in MODES
        },
        "common": common,
        "examples": examples,
    }


def load_llamaindex_scoring_input(run_dirs):
    sample = BASE_DIR / "eval" / "cmedteb_generation_sample.json"
    expected = read_json(sample)["query_ids"]
    expected_set = set(expected)
    modes = []
    run_meta = {}
    generation_summary = {}
    generated = {}
    examples = {}

    for run_dir in run_dirs:
        summary_path = run_dir / "summary.json"
        pq_path = run_dir / "per_query.jsonl"
        if not summary_path.is_file() or not pq_path.is_file():
            raise ValueError(f"{run_dir} 缺少 summary.json 或 per_query.jsonl")
        summary = read_json(summary_path)
        mode = summary.get("mode")
        if not isinstance(mode, str) or not mode:
            raise ValueError(f"{run_dir} 的 summary.json 缺少 mode 字段")
        if mode in run_meta:
            raise ValueError(f"重复的评测模式 {mode}，请传入不同模式的目录")

        rows = read_jsonl(pq_path)
        row_ids = [row.get("query_id") for row in rows]
        if len(rows) != len(expected) or set(row_ids) != expected_set:
            raise ValueError(f"{mode} 的题目集合与冻结的 50 题样本清单不一致")

        modes.append(mode)
        run_meta[mode] = {
            "dir": str(run_dir),
            "per_query_sha256": hashlib.sha256(pq_path.read_bytes()).hexdigest(),
        }
        mode_generated = set()
        for row in rows:
            qid = row["query_id"]
            evidence = row.get("trace", {}).get("evidence") or []
            answer = row.get("answer")
            if (
                row.get("status") in {"ok", "insufficient_evidence"}
                and isinstance(answer, str)
                and answer.strip()
                and evidence
            ):
                mode_generated.add(qid)
                examples[qid, mode] = {
                    "query_id": qid,
                    "mode": mode,
                    "user_input": row["question"],
                    "response": answer,
                    "retrieved_contexts": [hit["text"] for hit in evidence],
                    "context_chunk_ids": [hit["chunk_id"] for hit in evidence],
                }
        generated[mode] = mode_generated
        generation_summary[mode] = {
            "answer_coverage_with_citations": round(len(mode_generated) / len(expected), 4),
            "full_answer_rate": summary.get("full_answer_rate"),
        }

    common = [query_id for query_id in expected if all(query_id in generated[mode] for mode in modes)]
    if not common:
        raise ValueError("所选 LlamaIndex 运行组没有共同有效作答的题目")
    return {
        "modes": tuple(modes),
        "split": "holdout",
        "sample_manifest_sha256": hashlib.sha256(sample.read_bytes()).hexdigest(),
        "llamaindex_runs": run_meta,
        "generation_summary": generation_summary,
        "common": common,
        "examples": examples,
    }


async def score_example(scorer, row):
    started = perf_counter()
    result = {"query_id": row["query_id"], "mode": row["mode"], "score": None}
    try:
        metric_result = await scorer.ascore(
            user_input=row["user_input"], response=row["response"],
            retrieved_contexts=row["retrieved_contexts"],
        )
        score = float(metric_result.value)
        if not math.isfinite(score) or not 0 <= score <= 1:
            result.update(status="unscorable", error="指标未返回有效的 0 到 1 分数")
        else:
            result.update(status="ok", score=score)
    except Exception as exc:
        result.update(status="error", error=type(exc).__name__)
        if isinstance(getattr(exc, "status_code", None), int):
            result["http_status"] = exc.status_code
    result["elapsed_ms"] = round((perf_counter() - started) * 1000, 3)
    return result


def summarize(scored, requested, common, generation_summary, *, modes=MODES):
    paired = [query_id for query_id in requested
              if all(scored[query_id, mode]["status"] == "ok" for mode in modes)]
    mode_stats = {}
    for mode in modes:
        valid = sum(scored[query_id, mode]["status"] == "ok" for query_id in requested)
        mode_stats[mode] = {
            "scored": valid, "unscored": len(requested) - valid,
            "mean_faithfulness_on_paired_queries": (
                fmean(scored[query_id, mode]["score"] for query_id in paired) if paired else None
            ),
            "generation_coverage_over_full_sample": generation_summary[mode]["answer_coverage_with_citations"],
            "full_answer_rate": generation_summary[mode].get("full_answer_rate"),
        }
    return {
        "shared_generation_queries": len(common), "requested_shared_queries": len(requested),
        "paired_scored_queries": len(paired), "paired_query_ids": paired, "modes": mode_stats,
    }


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


async def evaluate(output, requested, examples, *, modes=MODES, model, base_url, api_key):
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    from instructor import Mode
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness

    scored = {}
    async with AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=JUDGE_TIMEOUT, max_retries=0) as client:
        llm = llm_factory(
            model, client=client, provider="openai", mode=Mode.MD_JSON,
            temperature=JUDGE_TEMPERATURE, max_tokens=JUDGE_MAX_TOKENS, max_retries=1,
            **judge_options(model),
        )
        scorer = Faithfulness(llm=llm)
        with (output / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as file:
            for index, query_id in enumerate(requested, 1):
                for mode in modes:
                    key = (query_id, mode)
                    result = await score_example(scorer, examples[key])
                    scored[key] = result
                    file.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                    file.flush()
                if index % 5 == 0 or index == len(requested):
                    print(f"忠实度评分 {index}/{len(requested)} 组同题", flush=True)
    return scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path, help="已完成的旧版 50 题三模式生成评测目录")
    source.add_argument(
        "--llamaindex-dir", action="append", type=Path,
        help="已完成的 LlamaIndex 50 题生成评测目录，可重复传入多个模式做同题对比",
    )
    parser.add_argument("--dry-run", action="store_true", help="只核对输入与共同题")
    parser.add_argument("--limit", type=int, help="按固定顺序截取共同题进行试跑")
    parser.add_argument("--judge-model", help="统一评审模型，默认使用项目 .env 的 LLM_MODEL_ID")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须为正整数")

    try:
        if args.run_dir is not None:
            bundle = load_scoring_input(args.run_dir.resolve())
        else:
            bundle = load_llamaindex_scoring_input([d.resolve() for d in args.llamaindex_dir])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"忠实度输入校验失败：{exc}\n")

    modes = bundle["modes"]
    common = bundle["common"]
    examples = bundle["examples"]
    generation_summary = bundle["generation_summary"]
    requested = common[:args.limit]
    if args.dry_run:
        print(f"输入核对通过，模式 {list(modes)} 共同作答 {len(common)} 题，本次选中 {len(requested)} 题。")
        return

    from config import settings

    if not settings.llm_api_key:
        parser.error("项目 .env 缺少 LLM_API_KEY")
    model = args.judge_model or settings.llm_model_id
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    kind = "faithfulness_smoke" if len(requested) < len(common) else "faithfulness"
    prefix = "llamaindex_" if "llamaindex_runs" in bundle else ""
    output = args.results_dir / f"{run_id}_{bundle['split']}_{prefix}{kind}"
    output.mkdir(parents=True)
    config_payload = {
        "sample_manifest_sha256": bundle["sample_manifest_sha256"],
        "modes": list(modes),
        "shared_generation_query_ids": common, "query_ids": requested,
        "judge_model": model, "judge_host": urlsplit(settings.llm_base_url).hostname,
        "judge_temperature": JUDGE_TEMPERATURE, "judge_max_tokens": JUDGE_MAX_TOKENS,
        "request_timeout_seconds": JUDGE_TIMEOUT, "schema_mode": "MD_JSON", "ragas_version": version("ragas"),
        "judge_llm_options": judge_options(model),
    }
    if "llamaindex_runs" in bundle:
        config_payload["llamaindex_runs"] = bundle["llamaindex_runs"]
    else:
        config_payload["generation_run"] = bundle["generation_run"]
        config_payload["input_sha256"] = bundle["input_sha256"]
    write_json(output / "config.json", config_payload)
    scored = asyncio.run(evaluate(
        output, requested, examples, modes=modes, model=model, base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
    ))
    summary = summarize(scored, requested, common, generation_summary, modes=modes)
    write_json(output / "summary.json", summary)
    print(f"结果目录 {output}，{len(modes)} 组共同取得有效分数 {summary['paired_scored_queries']}/{len(requested)} 题。")
    if summary["paired_scored_queries"] != len(requested):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
