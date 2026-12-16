"""CMedTEB 医学知识库 Agentic RAG 轻量 FastAPI 服务。

提供：
- GET  /health              : 服务与底层 Milvus/BM25/重排模型就绪探活
- POST /api/v1/retrieve     : 混合检索与精排接口（支持并发压测，不消耗外部 LLM 配额）
- POST /api/v1/chat         : 同步结构化问答（含超时自动降级、医疗安全护栏、JSONL 请求日志）
- POST /api/v1/chat/stream  : SSE 分阶段事件 + 答案流式吐字 + 最终引文校验
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, AsyncIterator, Dict, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent.cmedteb_llama_workflow import arun_agentic_workflow, build_agentic_workflow
from config import BASE_DIR, settings
from rag_modules.cmedteb_llama_engine import (
    CMedTEBLlamaReranker,
    CMedTEBLlamaRetriever,
    CMedTEBResponseSynthesizer,
    build_cmedteb_query_engine,
    hits_to_nodes,
    nodes_to_hits,
)
from rag_modules.cmedteb_retriever import TOP_K, open_cmedteb_retriever

STRATEGY = "hybrid-rerank"
DEFAULT_LOG_PATH = BASE_DIR / "logs" / "api_requests.jsonl"
_LOG_LOCK = Lock()

MEDICAL_DISCLAIMER = (
    "本回答仅基于医学知识库原文整理，不构成临床诊断、处方或急救建议；"
    "如症状持续、加重或出现急症，请及时前往正规医疗机构就诊。"
)

EMERGENCY_PATTERN = re.compile(
    r"(剧烈胸痛|胸闷大汗|呼吸困难|窒息|意识丧失|昏迷|抽搐|大出血|咳血|吐血|偏瘫|口角歪斜|剧烈头痛|吞服农药|中毒|自杀|轻生)"
)
EMERGENCY_WARNING = (
    "检测到可能涉及急危重症或紧急风险描述，请立即拨打 120 或前往最近医院急诊科，"
    "切勿仅依赖线上问答延误救治。"
)


def check_emergency_warning(question: str) -> Optional[str]:
    """轻量急危重症关键词护栏，命中时返回急救提示。"""
    if EMERGENCY_PATTERN.search(question or ""):
        return EMERGENCY_WARNING
    return None


def _sse_event(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _append_request_log(log_path: Optional[Path], record: Dict[str, Any]) -> None:
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _LOG_LOCK:
            with log_path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(line)
    except OSError:
        pass


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="待检索的医学问题")
    strategy: Literal["bm25", "dense", "hybrid", "hybrid-rerank"] = Field(
        default=STRATEGY,
        description="检索策略，默认 hybrid-rerank",
    )


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="用户医学问题")
    mode: Literal["agentic", "llamaindex"] = Field(
        default="agentic",
        description="agentic: LlamaIndex Workflows 自适应补搜；llamaindex: 单轮混合检索重排",
    )
    timeout_s: float = Field(
        default=35.0,
        ge=0.05,
        le=180.0,
        description="Agentic 阶段超时预算（秒），超时将自动降级为单轮输出",
    )


def create_app(
    *,
    retriever: Optional[Any] = None,
    retrieval_config: Optional[Dict[str, Any]] = None,
    llm: Optional[Any] = None,
    device: Optional[str] = None,
    log_path: Optional[Path] = DEFAULT_LOG_PATH,
) -> FastAPI:
    """构建 FastAPI 应用；测试时可直接注入 mock retriever 与 llm。"""

    state: Dict[str, Any] = {
        "retriever": retriever,
        "config": retrieval_config or {},
        "llm": llm,
        "device": device or settings.device,
        "ready": retriever is not None,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["retriever"] is not None:
            state["ready"] = True
            yield
            return
        async with AsyncExitStack() as stack:
            loaded_retriever, loaded_config = stack.enter_context(
                open_cmedteb_retriever((STRATEGY,), device=state["device"])
            )
            state["retriever"] = loaded_retriever
            state["config"] = loaded_config
            state["ready"] = True
            try:
                yield
            finally:
                state["ready"] = False
                state["retriever"] = None

    app = FastAPI(
        title="CMedTEB Medical Agentic RAG API",
        version="1.0.0",
        description="中文医学知识库混合检索、BGE 精排与 LlamaIndex Workflows 自适应问答服务",
        lifespan=lifespan,
    )

    def _require_retriever() -> Any:
        if not state["ready"] or state["retriever"] is None:
            raise HTTPException(status_code=503, detail="检索服务尚未就绪")
        return state["retriever"]

    def _run_single_round_recall(active_retriever: Any, question: str) -> list[dict[str, Any]]:
        llama_retriever = CMedTEBLlamaRetriever(active_retriever, strategy=STRATEGY, defer_rerank=True)
        reranker = CMedTEBLlamaReranker(
            reranker=getattr(active_retriever, "reranker", None),
            top_n=TOP_K,
            title_map=getattr(active_retriever, "title_map", None),
            predict_lock=getattr(active_retriever, "_rerank_lock", None),
        )
        nodes = llama_retriever.retrieve(question)
        reranked_nodes = reranker.postprocess_nodes(nodes, query_str=question)
        return nodes_to_hits(reranked_nodes)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        cfg = state["config"]
        dense_cfg = cfg.get("dense", {})
        reranker_cfg = cfg.get("reranker", {})
        return {
            "status": "ok" if state["ready"] else "initializing",
            "strategy": STRATEGY,
            "device": state["device"],
            "milvus_index_type": dense_cfg.get("index_type", settings.milvus_index_type),
            "reranker_model": reranker_cfg.get("model", settings.reranker_model_name),
            "reranker_fp16": reranker_cfg.get("fp16", settings.reranker_fp16),
        }

    @app.post("/api/v1/retrieve")
    async def retrieve(req: RetrieveRequest) -> Dict[str, Any]:
        active_retriever = _require_retriever()
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="question 不能为空")

        trace_id = uuid.uuid4().hex[:12]
        started = perf_counter()
        hits = await asyncio.to_thread(active_retriever.search, question, req.strategy)
        elapsed_ms = round((perf_counter() - started) * 1000, 2)

        compact_hits = [
            {
                "rank": idx,
                "doc_id": item["doc_id"],
                "chunk_id": item["chunk_id"],
                "start_index": item["start_index"],
                "end_index": item["end_index"],
                "score": item.get("rerank_score", item.get("rrf_score", item.get("score", item.get("bm25_score")))),
                "text": item["text"],
            }
            for idx, item in enumerate(hits, start=1)
        ]
        _append_request_log(
            log_path,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trace_id": trace_id,
                "endpoint": "/api/v1/retrieve",
                "mode": req.strategy,
                "status": "ok",
                "degraded": False,
                "degrade_reason": None,
                "emergency_triggered": False,
                "retry_count": 0,
                "ttft_ms": None,
                "elapsed_ms": elapsed_ms,
                "citation_count": len(compact_hits),
                "error": None,
            },
        )
        return {
            "trace_id": trace_id,
            "question": question,
            "strategy": req.strategy,
            "count": len(compact_hits),
            "elapsed_ms": elapsed_ms,
            "hits": compact_hits,
        }

    @app.post("/api/v1/chat")
    async def chat(req: ChatRequest) -> Dict[str, Any]:
        active_retriever = _require_retriever()
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="question 不能为空")

        trace_id = uuid.uuid4().hex[:12]
        started = perf_counter()
        emergency_warning = check_emergency_warning(question)
        degraded = False
        degrade_reason: Optional[str] = None

        if req.mode == "agentic":
            workflow = build_agentic_workflow(active_retriever, strategy=STRATEGY, llm=state["llm"])
            try:
                result = await asyncio.wait_for(
                    arun_agentic_workflow(workflow, question),
                    timeout=req.timeout_s,
                )
            except (asyncio.TimeoutError, Exception) as exc:
                degraded = True
                degrade_reason = "timeout" if isinstance(exc, asyncio.TimeoutError) else type(exc).__name__
                engine = build_cmedteb_query_engine(active_retriever, strategy=STRATEGY, llm=state["llm"])
                result = await asyncio.to_thread(engine.query_dict, question)
        else:
            engine = build_cmedteb_query_engine(active_retriever, strategy=STRATEGY, llm=state["llm"])
            result = await asyncio.to_thread(engine.query_dict, question)

        elapsed_ms = round((perf_counter() - started) * 1000, 2)
        trace = dict(result.get("trace") or {})
        trace["trace_id"] = trace_id
        if degraded:
            trace["degraded"] = True
            trace["degrade_reason"] = degrade_reason

        response = {
            "trace_id": trace_id,
            "question": question,
            "mode": req.mode,
            "status": result.get("status", "ok"),
            "answer": result.get("answer", ""),
            "citations": result.get("citations", []),
            "disclaimer": MEDICAL_DISCLAIMER,
            "emergency_warning": emergency_warning,
            "degraded": degraded,
            "degrade_reason": degrade_reason,
            "elapsed_ms": elapsed_ms,
            "trace": trace,
        }
        _append_request_log(
            log_path,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trace_id": trace_id,
                "endpoint": "/api/v1/chat",
                "mode": req.mode,
                "status": response["status"],
                "degraded": degraded,
                "degrade_reason": degrade_reason,
                "emergency_triggered": emergency_warning is not None,
                "retry_count": trace.get("retry_count", 0),
                "ttft_ms": None,
                "elapsed_ms": elapsed_ms,
                "citation_count": len(response["citations"]),
                "error": trace.get("error"),
            },
        )
        return response

    @app.post("/api/v1/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        active_retriever = _require_retriever()
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="question 不能为空")

        trace_id = uuid.uuid4().hex[:12]
        emergency_warning = check_emergency_warning(question)

        async def event_generator() -> AsyncIterator[str]:
            started = perf_counter()
            degraded = False
            degrade_reason: Optional[str] = None
            missing_aspects: list[str] = []
            trace: Dict[str, Any] = {"trace_id": trace_id, "mode": req.mode, "strategy": STRATEGY}

            yield _sse_event(
                "stage",
                {
                    "trace_id": trace_id,
                    "stage": "retrieving",
                    "message": "正在执行检索与证据审计…",
                    "emergency_warning": emergency_warning,
                },
            )

            t_ret = perf_counter()
            hits: list[dict[str, Any]] = []
            if req.mode == "agentic":
                workflow = build_agentic_workflow(
                    active_retriever,
                    strategy=STRATEGY,
                    llm=state["llm"],
                    enable_generation=False,
                )
                try:
                    wf_res = await asyncio.wait_for(
                        arun_agentic_workflow(workflow, question),
                        timeout=req.timeout_s,
                    )
                    wf_trace = wf_res.get("trace") or {}
                    trace.update(wf_trace)
                    missing_aspects = list(wf_trace.get("missing_aspects") or [])
                    hits = list(wf_res.get("evidence_hits") or [])
                except (asyncio.TimeoutError, Exception) as exc:
                    degraded = True
                    degrade_reason = "timeout" if isinstance(exc, asyncio.TimeoutError) else type(exc).__name__
                    hits = await asyncio.to_thread(_run_single_round_recall, active_retriever, question)
                    trace["degraded"] = True
                    trace["degrade_reason"] = degrade_reason
            else:
                hits = await asyncio.to_thread(_run_single_round_recall, active_retriever, question)

            retrieval_ms = round((perf_counter() - t_ret) * 1000, 2)
            nodes = hits_to_nodes(hits)

            yield _sse_event(
                "stage",
                {
                    "trace_id": trace_id,
                    "stage": "evidence_ready",
                    "degraded": degraded,
                    "degrade_reason": degrade_reason,
                    "retry_count": trace.get("retry_count", 0),
                    "evidence_count": min(len(nodes), 3),
                    "retrieval_ms": retrieval_ms,
                },
            )

            synthesizer = CMedTEBResponseSynthesizer(llm=state["llm"])
            ttft_ms: Optional[float] = None
            synth_result: Dict[str, Any] = {
                "status": "generation_error",
                "answer": "",
                "citations": [],
                "invalid_citation_numbers": [],
                "evidence": [],
            }
            async for item in synthesizer.astream_synthesize(
                question, nodes, missing_aspects=missing_aspects
            ):
                if item["type"] == "token":
                    if ttft_ms is None:
                        ttft_ms = round((perf_counter() - started) * 1000, 2)
                    yield _sse_event("token", {"delta": item["delta"]})
                elif item["type"] == "result":
                    synth_result = item["data"]

            elapsed_ms = round((perf_counter() - started) * 1000, 2)
            trace["timings"] = {
                **(trace.get("timings") or {}),
                "retrieval_stage_ms": retrieval_ms,
                "ttft_ms": ttft_ms,
                "total_ms": elapsed_ms,
            }
            if "error" in synth_result:
                trace["error"] = synth_result["error"]

            done_payload = {
                "trace_id": trace_id,
                "question": question,
                "mode": req.mode,
                "status": synth_result["status"],
                "answer": synth_result["answer"],
                "citations": synth_result["citations"],
                "disclaimer": MEDICAL_DISCLAIMER,
                "emergency_warning": emergency_warning,
                "degraded": degraded,
                "degrade_reason": degrade_reason,
                "ttft_ms": ttft_ms,
                "elapsed_ms": elapsed_ms,
                "trace": trace,
            }
            _append_request_log(
                log_path,
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "trace_id": trace_id,
                    "endpoint": "/api/v1/chat/stream",
                    "mode": req.mode,
                    "status": done_payload["status"],
                    "degraded": degraded,
                    "degrade_reason": degrade_reason,
                    "emergency_triggered": emergency_warning is not None,
                    "retry_count": trace.get("retry_count", 0),
                    "ttft_ms": ttft_ms,
                    "elapsed_ms": elapsed_ms,
                    "citation_count": len(done_payload["citations"]),
                    "error": trace.get("error"),
                },
            )
            yield _sse_event("done", done_payload)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Trace-Id": trace_id},
        )

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="启动 CMedTEB 医学 Agentic RAG FastAPI 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=settings.device, help="向量编码与重排设备（cuda 或 cpu）")
    args = parser.parse_args()

    app = create_app(device=args.device)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
