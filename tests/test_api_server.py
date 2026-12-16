"""验证 FastAPI 服务化、SSE 流式输出、超时降级、医疗安全护栏、JSONL 日志与重排并发锁。"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole

from api_server import EMERGENCY_WARNING, MEDICAL_DISCLAIMER, create_app
from rag_modules.cmedteb_retriever import CMedTEBRetriever


def _hit(doc_id: str, text: str, score: float = 0.85) -> dict:
    return {
        "doc_id": doc_id,
        "chunk_id": f"{doc_id}:0",
        "text": text,
        "start_index": 0,
        "end_index": len(text),
        "rrf_score": score,
    }


class FakeStreamingLLM:
    """模拟支持同步 chat、异步 achat 与异步流式 astream_chat 的 LLM。"""

    def __init__(self, payloads, *, stream_chunks=None, slow_achat_seconds: float = 0.0):
        self._payloads = iter(payloads)
        self._stream_chunks = list(stream_chunks or ["气虚体质表现为乏力气短 [1]。"])
        self._slow_achat_seconds = slow_achat_seconds

    def _next_content(self) -> str:
        item = next(self._payloads)
        return item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)

    def chat(self, messages, **kwargs):
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=self._next_content()))

    async def achat(self, messages, **kwargs):
        if self._slow_achat_seconds > 0:
            await asyncio.sleep(self._slow_achat_seconds)
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=self._next_content()))

    async def astream_chat(self, messages, **kwargs):
        async def _gen():
            for piece in self._stream_chunks:
                yield SimpleNamespace(delta=piece)

        return _gen()


def _make_mock_retriever():
    hits = [
        _hit("d1", "气虚体质以元气不足、疲乏气短为主要特征。", score=0.9),
        _hit("d2", "胸痛伴大汗需警惕急性冠脉综合征，建议立即急诊。", score=0.8),
    ]
    retriever = Mock()
    retriever.search.return_value = hits
    retriever.reranker = Mock()
    retriever.reranker.predict.return_value = [0.92, 0.45]
    retriever.title_map = None
    retriever._rerank_lock = threading.Lock()
    return retriever


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events = []
    for block in raw_text.strip().split("\n\n"):
        event_name = ""
        data_str = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: "):].strip()
            elif line.startswith("data: "):
                data_str = line[len("data: "):].strip()
        if event_name and data_str:
            events.append((event_name, json.loads(data_str)))
    return events


def test_health_and_sync_chat_with_guardrail_and_log(tmp_path):
    retriever = _make_mock_retriever()
    llm = FakeStreamingLLM([
        {"action": "direct", "queries": [], "reason": "单点问题"},
        {"sufficient": True, "supporting_doc_ids": ["d1"], "missing_aspects": [], "searchable_gap": False},
        {"status": "ok", "answer": "出现剧烈胸痛需警惕急症并及时就医 [1]。"},
    ])
    log_path = tmp_path / "api_requests.jsonl"
    app = create_app(retriever=retriever, llm=llm, device="cpu", log_path=log_path)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        resp = client.post("/api/v1/chat", json={"question": "突然剧烈胸痛怎么办？", "mode": "agentic"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["degraded"] is False
        assert body["disclaimer"] == MEDICAL_DISCLAIMER
        assert body["emergency_warning"] == EMERGENCY_WARNING
        assert len(body["citations"]) == 1
        assert body["citations"][0]["doc_id"] == "d1"

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    log_row = json.loads(lines[0])
    assert log_row["trace_id"] == body["trace_id"]
    assert log_row["emergency_triggered"] is True
    assert log_row["status"] == "ok"


def test_sync_chat_degrades_to_single_round_on_timeout(tmp_path):
    retriever = _make_mock_retriever()
    llm = FakeStreamingLLM(
        [
            {"status": "ok", "answer": "降级单轮回答 [1]。"},
        ],
        slow_achat_seconds=0.3,
    )
    app = create_app(retriever=retriever, llm=llm, device="cpu", log_path=tmp_path / "log.jsonl")

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={"question": "气虚体质是什么？", "mode": "agentic", "timeout_s": 0.05},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["degraded"] is True
        assert body["degrade_reason"] == "timeout"
        assert body["status"] == "ok"
        assert body["citations"][0]["doc_id"] == "d1"


def test_stream_chat_emits_stage_tokens_and_validated_done(tmp_path):
    retriever = _make_mock_retriever()
    llm = FakeStreamingLLM(
        [
            {"action": "direct", "queries": [], "reason": "单点问题"},
            {"sufficient": True, "supporting_doc_ids": ["d1"], "missing_aspects": [], "searchable_gap": False},
        ],
        stream_chunks=["气虚体质以元气不足为主，", "常见乏力气短 [1]。"],
    )
    log_path = tmp_path / "stream.jsonl"
    app = create_app(retriever=retriever, llm=llm, device="cpu", log_path=log_path)

    with TestClient(app) as client:
        resp = client.post("/api/v1/chat/stream", json={"question": "气虚体质有什么表现？", "mode": "agentic"})
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

    names = [name for name, _ in events]
    assert names[0] == "stage"
    assert "token" in names
    assert names[-1] == "done"

    token_text = "".join(payload["delta"] for name, payload in events if name == "token")
    assert token_text == "气虚体质以元气不足为主，常见乏力气短 [1]。"

    done_payload = events[-1][1]
    assert done_payload["status"] == "ok"
    assert done_payload["disclaimer"] == MEDICAL_DISCLAIMER
    assert done_payload["ttft_ms"] is not None
    assert done_payload["citations"][0]["doc_id"] == "d1"
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == 1


def test_rerank_lock_serializes_concurrent_predictions():
    active = 0
    max_concurrent = 0
    counter_lock = threading.Lock()

    class SlowReranker:
        def predict(self, pairs, **kwargs):
            nonlocal active, max_concurrent
            with counter_lock:
                active += 1
                max_concurrent = max(max_concurrent, active)
            time.sleep(0.05)
            with counter_lock:
                active -= 1
            return [0.9 for _ in pairs]

    retriever = CMedTEBRetriever(reranker=SlowReranker())
    candidates = [_hit("d1", "示例文本")]

    threads = [
        threading.Thread(target=retriever.rerank, args=("问题", candidates))
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert max_concurrent == 1


def test_retrieve_endpoint_and_benchmark_helpers(tmp_path):
    import httpx
    from eval.benchmark_api import benchmark_retrieve, benchmark_stream

    retriever = _make_mock_retriever()
    llm = FakeStreamingLLM([], stream_chunks=["回答片段1，", "回答片段2 [1]。"])
    app = create_app(retriever=retriever, llm=llm, device="cpu", log_path=tmp_path / "bench.jsonl")

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            ret_res = await benchmark_retrieve(
                client,
                ["气虚体质的定义是什么？", "川崎病的诊断方法？"],
                concurrency=2,
                total_requests=4,
            )
            stream_res = await benchmark_stream(
                client,
                ["气虚体质的定义是什么？"],
                samples=1,
                mode="llamaindex",
            )
            return ret_res, stream_res

    ret_res, stream_res = asyncio.run(_run())
    assert ret_res["succeeded"] == 4
    assert ret_res["failed"] == 0
    assert ret_res["qps"] > 0
    assert stream_res["succeeded"] == 1
    assert stream_res["failed"] == 0
    assert stream_res["ttft_ms"]["p50"] is not None
    assert stream_res["valid_status_count"] == 1
