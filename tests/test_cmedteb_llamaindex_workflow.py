"""验证基于 LlamaIndex 与 llama-index-workflows 的检索解耦、路由规划及补搜闭环。"""

import json
from unittest.mock import Mock

from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole

from agent.cmedteb_llama_workflow import build_agentic_workflow, run_agentic_workflow
from rag_modules.cmedteb_llama_engine import build_cmedteb_query_engine


def _hit(doc_id, chunk_index=0, *, score=0.5):
    text = f"医学资料 {doc_id}:{chunk_index}"
    return {
        "doc_id": doc_id,
        "chunk_id": f"{doc_id}:{chunk_index}",
        "text": text,
        "start_index": 0,
        "end_index": len(text),
        "rrf_score": score,
    }


class FakeLlamaLLM:
    """模拟 LlamaIndex OpenAILike 的同步/异步 chat 响应序列。"""

    def __init__(self, payloads):
        self._payloads = iter(payloads)
        self.calls = []

    def _next_response(self, messages):
        self.calls.append(messages)
        content = next(self._payloads)
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=content))

    def chat(self, messages, **kwargs):
        return self._next_response(messages)

    async def achat(self, messages, **kwargs):
        return self._next_response(messages)


def test_query_engine_decouples_recall_and_rerank():
    hits = [_hit("a", score=0.9), _hit("b", score=0.8), _hit("c", score=0.7)]
    retriever = Mock()
    retriever.search.return_value = hits
    retriever.reranker = Mock()
    # 让原本排第 2 的文档 b 重排分数最高
    retriever.reranker.predict.return_value = [0.2, 0.95, 0.4]

    llm = FakeLlamaLLM([
        {"status": "ok", "answer": "文档 b 提供了核心依据 [1]。"},
    ])
    engine = build_cmedteb_query_engine(retriever, strategy="hybrid-rerank", llm=llm)
    result = engine.query_dict("测试医学问题")

    retriever.search.assert_called_once_with("测试医学问题", "hybrid")
    retriever.reranker.predict.assert_called_once()
    assert result["status"] == "ok"
    assert result["citations"][0]["doc_id"] == "b"
    assert result["trace"]["framework"] == "llamaindex"
    assert result["trace"]["ranking"][0]["doc_id"] == "b"


def test_agentic_workflow_direct_sufficient_path():
    hits = [_hit("a"), _hit("b"), _hit("c")]
    retriever = Mock()
    retriever.search.return_value = hits
    retriever.reranker = Mock()
    retriever.reranker.predict.return_value = [0.9, 0.6, 0.3]

    llm = FakeLlamaLLM([
        {"action": "direct", "queries": [], "reason": "单一临床概念"},
        {"sufficient": True, "supporting_doc_ids": ["a"], "missing_aspects": [], "searchable_gap": False},
        {"status": "ok", "answer": "结合资料可以确认答案 [1]。"},
    ])
    workflow = build_agentic_workflow(retriever, strategy="hybrid-rerank", llm=llm)
    result = run_agentic_workflow(workflow, "气虚体质的定义是什么？")

    trace = result["trace"]
    assert result["status"] == "ok"
    assert trace["framework"] == "llamaindex-workflows"
    assert trace["plan"]["action"] == "direct"
    assert trace["retrieval_calls"] == 1
    assert trace["retry_count"] == 0
    assert trace["model_calls"] == 3
    assert trace["stop_reason"] == "evidence_sufficient"
    assert result["citations"][0]["doc_id"] == "a"


def test_agentic_workflow_decompose_preserves_original_and_retries_on_gap():
    first_a = _hit("a", score=0.9)
    first_b = _hit("b", score=0.8)
    first_c = _hit("c", score=0.7)
    extra_d = _hit("d", score=0.85)

    def fake_search(query, strategy):
        assert strategy == "hybrid"
        if query == "补搜妊娠期禁忌":
            return [extra_d]
        return [first_a, first_b, first_c]

    def fake_predict(pairs, **kwargs):
        score_map = {"a:0": 0.9, "b:0": 0.8, "c:0": 0.7, "d:0": 0.99}
        return [next(val for k, val in score_map.items() if k in text) for _, text in pairs]

    retriever = Mock()
    retriever.search.side_effect = fake_search
    retriever.reranker = Mock()
    retriever.reranker.predict.side_effect = fake_predict

    llm = FakeLlamaLLM([
        {"action": "decompose", "queries": ["甲亢 妊娠禁忌"], "reason": "需补充妊娠禁忌维度"},
        {"sufficient": False, "supporting_doc_ids": ["a"], "missing_aspects": ["妊娠期用药禁忌"], "searchable_gap": True},
        {"query": "补搜妊娠期禁忌"},
        {"sufficient": True, "supporting_doc_ids": ["d", "a"], "missing_aspects": [], "searchable_gap": False},
        {"status": "ok", "answer": "综合适应证与妊娠禁忌说明如下 [1][2]。"},
    ])
    workflow = build_agentic_workflow(retriever, strategy="hybrid-rerank", llm=llm, workers=1)
    question = "妊娠合并甲亢如何选药及有哪些禁忌？"
    result = run_agentic_workflow(workflow, question)

    trace = result["trace"]
    assert result["status"] == "ok"
    assert trace["plan"]["action"] == "decompose"
    assert trace["plan"]["queries"][0] == question
    assert trace["retrieval_calls"] == 3  # 首轮 2 路 + 补搜 1 路
    assert trace["retry_count"] == 1
    assert trace["retry"]["top3_changed"] is True
    assert trace["stop_reason"] == "retry_budget_used"
    assert len(trace["evidence_checks"]) == 2
    assert trace["evidence"][0]["doc_id"] == "d"
    # 确保重排器始终使用原问题评分
    for call in retriever.reranker.predict.call_args_list:
        assert all(pair[0] == question for pair in call.args[0])


def test_agentic_workflow_short_circuits_when_top3_unchanged_and_discloses_gap():
    first_hits = [_hit("a"), _hit("b"), _hit("c"), _hit("d")]
    extra_e = _hit("e")

    def fake_search(query, strategy):
        if query == "补充机制":
            return [extra_e]
        return first_hits

    def fake_predict(pairs, **kwargs):
        score_map = {"a:0": 0.95, "b:0": 0.85, "c:0": 0.75, "d:0": 0.2, "e:0": 0.1}
        return [next(val for k, val in score_map.items() if k in text) for _, text in pairs]

    retriever = Mock()
    retriever.search.side_effect = fake_search
    retriever.reranker = Mock()
    retriever.reranker.predict.side_effect = fake_predict

    llm = FakeLlamaLLM([
        {"action": "direct", "queries": [], "reason": "单题直查"},
        {"sufficient": False, "supporting_doc_ids": ["a"], "missing_aspects": ["具体剂量"], "searchable_gap": True},
        {"query": "补充机制"},
        {"status": "ok", "answer": "已有资料支持主要作用 [1]。"},
    ])
    workflow = build_agentic_workflow(retriever, strategy="hybrid-rerank", llm=llm)
    result = run_agentic_workflow(workflow, "药物作用与剂量")

    trace = result["trace"]
    assert result["status"] == "insufficient_evidence"
    assert "具体剂量" in result["answer"]
    assert trace["retry"]["top3_changed"] is False
    assert trace["stop_reason"] == "evidence_unchanged"
    assert len(trace["evidence_checks"]) == 1


def test_agentic_workflow_handles_empty_input():
    retriever = Mock()
    llm = FakeLlamaLLM([])
    workflow = build_agentic_workflow(retriever, strategy="hybrid-rerank", llm=llm)
    result = run_agentic_workflow(workflow, "   ")

    assert result["status"] == "invalid_input"
    retriever.search.assert_not_called()


def test_agentic_workflow_low_rerank_score_skips_initial_audit_and_audits_after_retry():
    first_hits = [_hit("a"), _hit("b"), _hit("c")]
    extra_d = _hit("d")

    def fake_search(query, strategy):
        if query == "补充医学关键词":
            return [extra_d]
        return first_hits

    def fake_predict(pairs, **kwargs):
        # 首轮 top1=0.40 (< 0.55)，补搜后 d=0.92 改变 Top-3
        score_map = {"a:0": 0.40, "b:0": 0.30, "c:0": 0.20, "d:0": 0.92}
        return [next(val for k, val in score_map.items() if k in text) for _, text in pairs]

    retriever = Mock()
    retriever.search.side_effect = fake_search
    retriever.reranker = Mock()
    retriever.reranker.predict.side_effect = fake_predict

    # 注意只有 4 次 LLM 调用：plan -> rewrite -> post_retry check_evidence -> synthesize（跳过首轮 check_evidence）
    llm = FakeLlamaLLM([
        {"action": "direct", "queries": [], "reason": "单题直查"},
        {"query": "补充医学关键词"},
        {"sufficient": True, "supporting_doc_ids": ["d", "a"], "missing_aspects": [], "searchable_gap": False},
        {"status": "ok", "answer": "补搜后拿到充分依据 [1][2]。"},
    ])
    workflow = build_agentic_workflow(retriever, strategy="hybrid-rerank", llm=llm)
    result = run_agentic_workflow(workflow, "冷门症状排查")

    trace = result["trace"]
    assert result["status"] == "ok"
    assert trace["model_calls"] == 4
    assert trace["retry_count"] == 1
    assert trace["retry"]["top3_changed"] is True
    assert trace["evidence_checks"][0]["status"] == "skipped_low_rerank_score"
    assert trace["evidence_checks"][1]["status"] == "ok"
    assert trace["evidence"][0]["doc_id"] == "d"


def test_agentic_workflow_low_rerank_score_still_audits_when_top3_unchanged():
    first_hits = [_hit("a"), _hit("b"), _hit("c")]
    extra_e = _hit("e")

    def fake_search(query, strategy):
        if query == "换词再查":
            return [extra_e]
        return first_hits

    def fake_predict(pairs, **kwargs):
        # 首轮 top1=0.35 (< 0.55)，补搜后 e=0.10 未进入 Top-3（top3_changed == False）
        score_map = {"a:0": 0.35, "b:0": 0.25, "c:0": 0.15, "e:0": 0.10}
        return [next(val for k, val in score_map.items() if k in text) for _, text in pairs]

    retriever = Mock()
    retriever.search.side_effect = fake_search
    retriever.reranker = Mock()
    retriever.reranker.predict.side_effect = fake_predict

    llm = FakeLlamaLLM([
        {"action": "direct", "queries": [], "reason": "单题直查"},
        {"query": "换词再查"},
        {"sufficient": True, "supporting_doc_ids": ["a"], "missing_aspects": [], "searchable_gap": False},
        {"status": "ok", "answer": "经复核已有首轮证据支持 [1]。"},
    ])
    workflow = build_agentic_workflow(retriever, strategy="hybrid-rerank", llm=llm)
    result = run_agentic_workflow(workflow, "低分但实际已命中问题")

    trace = result["trace"]
    assert result["status"] == "ok"
    assert trace["model_calls"] == 4
    assert trace["retry"]["top3_changed"] is False
    assert trace["evidence_checks"][0]["status"] == "skipped_low_rerank_score"
    assert trace["evidence_checks"][1]["status"] == "ok"
    assert trace["stop_reason"] == "retry_budget_used"


def test_agentic_eval_load_resumed_rows_handles_truncation_and_mismatch(tmp_path):
    import pytest
    from eval.evaluate_cmedteb_agentic_retrieval import _load_resumed_rows

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(
        json.dumps({"split": "holdout", "strategy": "hybrid-rerank"}),
        encoding="utf-8",
    )
    pq_path = run_dir / "per_query.jsonl"
    pq_path.write_text(
        json.dumps({"query_id": "q1", "status": "ok"}) + "\n"
        + '{"query_id": "q2", "broken": ',
        encoding="utf-8",
    )

    loaded = _load_resumed_rows(run_dir, {"q1", "q2"}, split="holdout", strategy="hybrid-rerank")
    assert list(loaded) == ["q1"]
    assert pq_path.read_text(encoding="utf-8") == json.dumps({"query_id": "q1", "status": "ok"}) + "\n"

    with pytest.raises(ValueError, match="配置不一致"):
        _load_resumed_rows(run_dir, {"q1"}, split="dev", strategy="hybrid-rerank")
