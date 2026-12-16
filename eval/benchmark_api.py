"""CMedTEB FastAPI 服务并发与 SSE 流式性能压测脚本。

用途：
1. 对 POST /api/v1/retrieve 按 1 / 2 / 4 并发施压，验证本地 4 GB GPU 在并发锁保护下的
   QPS、p50/p95 延迟与 0 OOM 稳定性（不消耗外部 LLM API 配额）；
2. 可选对 POST /api/v1/chat/stream 实测 SSE 首个阶段事件耗时、首字延迟（TTFT）与端到端总耗时。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter
from typing import Any, Dict, List, Sequence

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PREPARED_DIR = ROOT / "data" / "cmedteb" / "prepared"
RESULTS_DIR = ROOT / "eval" / "results" / "cmedteb"

FALLBACK_QUESTIONS = [
    "气虚体质的定义是什么？",
    "川崎病的诊断方法有哪些？",
    "空腹跳绳的注意事项是什么？",
    "淋巴细胞CD4计数的正常范围和临床意义？",
    "高血压患者日常用药需要注意什么？",
    "妊娠期甲亢治疗有哪些注意事项？",
]


def parse_concurrency_list(raw: str) -> List[int]:
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values or any(v < 1 for v in values):
        raise ValueError("并发列表必须为正整数，例如 1,2,4")
    return values


def load_benchmark_questions(split: str = "dev", limit: int = 20) -> List[str]:
    splits_path = PREPARED_DIR / "splits.json"
    queries_path = PREPARED_DIR / "queries.jsonl"
    if not (splits_path.is_file() and queries_path.is_file()):
        return (FALLBACK_QUESTIONS * ((limit // len(FALLBACK_QUESTIONS)) + 1))[:limit]

    query_ids = json.loads(splits_path.read_text(encoding="utf-8")).get(split, [])[:limit]
    wanted = set(query_ids)
    text_by_id: Dict[str, str] = {}
    with queries_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["query_id"] in wanted:
                text_by_id[row["query_id"]] = row["question"]
    questions = [text_by_id[qid] for qid in query_ids if qid in text_by_id]
    return questions or FALLBACK_QUESTIONS[:limit]


def summarize_latencies(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"p50": None, "p95": None, "min": None, "max": None}
    ordered = sorted(values)
    p95 = ordered[0] if len(ordered) == 1 else quantiles(ordered, n=20, method="inclusive")[-1]
    return {
        "p50": round(median(ordered), 2),
        "p95": round(p95, 2),
        "min": round(ordered[0], 2),
        "max": round(ordered[-1], 2),
    }


async def benchmark_retrieve(
    client: httpx.AsyncClient,
    questions: Sequence[str],
    *,
    concurrency: int,
    total_requests: int,
    strategy: str = "hybrid-rerank",
) -> Dict[str, Any]:
    """按指定并发度压测 POST /api/v1/retrieve。"""
    sem = asyncio.Semaphore(concurrency)
    latencies: List[float] = []
    errors: List[str] = []

    async def _one(index: int) -> None:
        question = questions[index % len(questions)]
        async with sem:
            started = perf_counter()
            try:
                resp = await client.post(
                    "/api/v1/retrieve",
                    json={"question": question, "strategy": strategy},
                )
                elapsed_ms = (perf_counter() - started) * 1000
                if resp.status_code == 200:
                    latencies.append(elapsed_ms)
                else:
                    errors.append(f"HTTP {resp.status_code}: {resp.text[:120]}")
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")

    wall_started = perf_counter()
    await asyncio.gather(*(_one(i) for i in range(total_requests)))
    wall_seconds = perf_counter() - wall_started

    ok_count = len(latencies)
    return {
        "concurrency": concurrency,
        "requests": total_requests,
        "succeeded": ok_count,
        "failed": len(errors),
        "error_rate": round(len(errors) / total_requests, 4) if total_requests else 0.0,
        "qps": round(ok_count / wall_seconds, 3) if wall_seconds > 0 else 0.0,
        "wall_seconds": round(wall_seconds, 2),
        "latency_ms": summarize_latencies(latencies),
        "sample_errors": errors[:5],
    }


async def benchmark_stream(
    client: httpx.AsyncClient,
    questions: Sequence[str],
    *,
    samples: int,
    mode: str = "llamaindex",
) -> Dict[str, Any]:
    """顺序实测 POST /api/v1/chat/stream 的阶段事件耗时、TTFT 与端到端延迟。"""
    first_stage_ms_list: List[float] = []
    ttft_ms_list: List[float] = []
    total_ms_list: List[float] = []
    degraded_count = 0
    citation_ok = 0
    errors: List[str] = []

    for idx in range(samples):
        question = questions[idx % len(questions)]
        started = perf_counter()
        first_stage_ms = None
        first_token_ms = None
        done_payload = None
        current_event = ""

        try:
            async with client.stream(
                "POST",
                "/api/v1/chat/stream",
                json={"question": question, "mode": mode},
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    errors.append(f"HTTP {resp.status_code}: {body.decode('utf-8', errors='ignore')[:120]}")
                    continue
                async for line in resp.aiter_lines():
                    if line.startswith("event: "):
                        current_event = line[len("event: "):].strip()
                    elif line.startswith("data: "):
                        payload = json.loads(line[len("data: "):].strip())
                        now_ms = (perf_counter() - started) * 1000
                        if current_event == "stage" and first_stage_ms is None:
                            first_stage_ms = now_ms
                        elif current_event == "token" and first_token_ms is None:
                            first_token_ms = now_ms
                        elif current_event == "done":
                            done_payload = payload

            total_ms = (perf_counter() - started) * 1000
            if done_payload is None:
                errors.append(f"样本 {idx + 1} 未收到 done 事件")
                continue

            total_ms_list.append(total_ms)
            if first_stage_ms is not None:
                first_stage_ms_list.append(first_stage_ms)
            if first_token_ms is not None:
                ttft_ms_list.append(first_token_ms)
            if done_payload.get("degraded"):
                degraded_count += 1
            if done_payload.get("status") in {"ok", "insufficient_evidence"}:
                citation_ok += 1
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

    return {
        "mode": mode,
        "samples": samples,
        "succeeded": len(total_ms_list),
        "failed": len(errors),
        "degraded_count": degraded_count,
        "valid_status_count": citation_ok,
        "first_stage_ms": summarize_latencies(first_stage_ms_list),
        "ttft_ms": summarize_latencies(ttft_ms_list),
        "total_ms": summarize_latencies(total_ms_list),
        "sample_errors": errors[:5],
    }


async def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    concurrencies = parse_concurrency_list(args.concurrency)
    questions = load_benchmark_questions(args.split, max(args.requests, args.stream_samples, 12))

    async with httpx.AsyncClient(base_url=args.base_url, timeout=args.timeout) as client:
        health_resp = await client.get("/health")
        health_resp.raise_for_status()
        health = health_resp.json()
        print(f"服务健康状态: {health}", flush=True)

        # 预热 1 次检索，避免首次 CUDA kernel 编译拉偏首档指标
        await client.post("/api/v1/retrieve", json={"question": questions[0], "strategy": args.strategy})

        retrieve_results = []
        for c in concurrencies:
            res = await benchmark_retrieve(
                client,
                questions,
                concurrency=c,
                total_requests=args.requests,
                strategy=args.strategy,
            )
            retrieve_results.append(res)
            print(
                f"[retrieve c={c}] ok={res['succeeded']}/{res['requests']} "
                f"qps={res['qps']} p50={res['latency_ms']['p50']}ms p95={res['latency_ms']['p95']}ms "
                f"failed={res['failed']}",
                flush=True,
            )

        stream_result = None
        if args.stream_samples > 0:
            stream_result = await benchmark_stream(
                client,
                questions,
                samples=args.stream_samples,
                mode=args.chat_mode,
            )
            print(
                f"[stream mode={args.chat_mode}] ok={stream_result['succeeded']}/{stream_result['samples']} "
                f"first_stage_p50={stream_result['first_stage_ms']['p50']}ms "
                f"ttft_p50={stream_result['ttft_ms']['p50']}ms "
                f"total_p50={stream_result['total_ms']['p50']}ms",
                flush=True,
            )

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "health": health,
        "strategy": args.strategy,
        "retrieve_concurrency": retrieve_results,
        "stream_chat": stream_result,
    }
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_api_benchmark"
    out_dir = args.output_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n压测报告已保存: {out_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="FastAPI 服务地址")
    parser.add_argument("--split", default="dev", choices=("dev", "holdout"), help="抽样题库切分")
    parser.add_argument("--strategy", default="hybrid-rerank", choices=("bm25", "dense", "hybrid", "hybrid-rerank"))
    parser.add_argument("--concurrency", default="1,2,4", help="检索压测并发档位，逗号分隔，例如 1,2,4")
    parser.add_argument("--requests", type=int, default=12, help="每个并发档位发送的检索请求总数")
    parser.add_argument("--stream-samples", type=int, default=3, help="SSE 流式对话实测条数，填 0 可跳过 LLM 调用")
    parser.add_argument("--chat-mode", default="llamaindex", choices=("llamaindex", "agentic"), help="流式实测模式")
    parser.add_argument("--timeout", type=float, default=90.0, help="单次 HTTP 请求超时秒数")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR, help="压测报告输出目录")
    args = parser.parse_args()
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
