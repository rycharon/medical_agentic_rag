"""补搜完成后，证据检查只针对实际改变的入模片段。"""

from unittest.mock import Mock

import pytest

from archive.langgraph_cmedteb_rag.agent import cmedteb_evidence
from rag_modules.qa_pipeline import RetrievalOutcome, run_qa


def _hit(doc_id, chunk_index=0):
    text = f"分块 {doc_id}:{chunk_index}"
    return {
        "doc_id": doc_id, "chunk_id": f"{doc_id}:{chunk_index}", "text": text,
        "start_index": 0, "end_index": len(text),
    }


@pytest.mark.parametrize("change", ("below_top3", "reorder_top3", "replace_top3_chunk"))
def test_recheck_only_when_selected_evidence_changes(monkeypatch, change):
    question = "需要回答两个知识点"
    first_ranking = [_hit(doc_id) for doc_id in "abcd"]
    supplemental = _hit("b", 1) if change == "replace_top3_chunk" else _hit("e")
    reranked = [*first_ranking[:3], supplemental, first_ranking[3]]
    if change == "reorder_top3":
        reranked[:2] = reversed(reranked[:2])
    if change == "replace_top3_chunk":
        reranked = [first_ranking[0], supplemental, *first_ranking[2:]]
    retriever = Mock()
    retriever.search.return_value = [supplemental]
    retriever.rerank.return_value = reranked
    request = Mock(side_effect=[
        {
            "sufficient": False, "supporting_doc_ids": ["a"],
            "missing_aspects": ["缺少第二个知识点的证据"], "searchable_gap": True,
        },
        {"query": "第二个知识点的说明"},
        {
            "sufficient": True, "supporting_doc_ids": ["a"],
            "missing_aspects": [], "searchable_gap": False,
        },
    ])
    monkeypatch.setattr(cmedteb_evidence.settings, "llm_api_key", "fixture-key")
    monkeypatch.setattr(cmedteb_evidence, "_request_json", request)
    initial = RetrievalOutcome(first_ranking, {
        "queries": [question], "retrieval_calls": 1, "model_calls": 1, "latency_ms": {},
    })
    workflow = cmedteb_evidence.build_evidence_workflow(retriever, "hybrid-rerank")
    result = run_qa(
        question, lambda text: cmedteb_evidence.run_agentic_retrieval(workflow, text, initial),
        strategy="hybrid-rerank", mode="agentic", generate=False,
    )

    trace = result["trace"]
    changed = change != "below_top3"
    assert trace["retry"]["top3_changed"] is changed
    assert trace["retrieval_calls"] == 2 and trace["retry_count"] == 1
    assert request.call_count == 2 + int(changed)
    assert len(trace["evidence_checks"]) == 1 + int(changed)
    assert trace["model_calls"] == 3 + int(changed)
    assert trace["stop_reason"] == ("retry_budget_used" if changed else "evidence_unchanged")
    assert result["status"] == ("ok" if changed else "insufficient_evidence")
    assert [hit["chunk_id"] for hit in trace["final_ranking"]] == [hit["chunk_id"] for hit in reranked]
    if not changed:
        assert trace["missing_aspects"] == ["缺少第二个知识点的证据"]
