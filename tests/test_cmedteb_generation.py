"""生成评测只复用已保存的证据，并独立核算引用位置。"""

import hashlib
import json
from unittest.mock import Mock

import pytest

from eval import evaluate_cmedteb_generation as generation
from rag_modules import qa_pipeline


def test_saved_evidence_and_gap_are_used_for_generation(monkeypatch):
    evidence = {
        "number": 1, "rank": 1, "doc_id": "d", "chunk_id": "d:0",
        "text": "已查到的内容", "start_index": 0, "end_index": 6,
    }
    original = {
        "query_id": "q", "question": "两个知识点是什么？", "status": "insufficient_evidence",
        "trace": {
            "evidence": [evidence], "missing_aspects": ["第二个知识点"],
            "retrieval_calls": 4, "model_calls": 4,
        },
    }
    response = Mock(return_value='{"status":"ok","answer":"已有资料支持第一点 [1]。"}')
    monkeypatch.setattr(qa_pipeline.settings, "llm_api_key", "local-test")
    monkeypatch.setattr(qa_pipeline, "_request_answer", response)
    result = generation.generate_case(original, "agentic", "hybrid-rerank")

    response.assert_called_once_with(original["question"], [evidence], missing_aspects=["第二个知识点"])
    assert result["status"] == "insufficient_evidence"
    assert result["trace"]["retrieval_calls"] == 0 and result["trace"]["model_calls"] == 1
    assert result["citations"] == [evidence] and "第二个知识点" in result["answer"]
    assert generation.summarize([result])["partial_answers_with_citations"] == 1
    assert generation.faithfulness_record(result, "agentic")["retrieved_contexts"] == [evidence["text"]]


def test_invalid_citations_contribute_to_denominator(monkeypatch):
    evidence = {
        "number": 1, "rank": 1, "doc_id": "d", "chunk_id": "d:0",
        "text": "证据", "start_index": 0, "end_index": 2,
    }
    original = {
        "query_id": "q", "question": "测试题", "status": "ok", "trace": {"evidence": [evidence]},
    }
    monkeypatch.setattr(qa_pipeline.settings, "llm_api_key", "local-test")
    monkeypatch.setattr(
        qa_pipeline, "_request_answer",
        Mock(return_value='{"status":"ok","answer":"示例 [1] [9] [9]"}'),
    )

    row = generation.generate_case(original, "single", "hybrid-rerank")
    summary = generation.summarize([row])
    assert row["status"] == "citation_error"
    assert (summary["located_citations"], summary["invalid_citations"]) == (1, 1)
    assert summary["citation_location_success_rate"] == 0.5
    assert summary["answer_coverage_with_citations"] == 0.0


def test_generation_sample_uses_frozen_split_and_seed(tmp_path, monkeypatch):
    split = {"holdout": [str(i) for i in range(60)], "dev": ["60"]}
    split_file = tmp_path / "splits.json"
    split_file.write_text(json.dumps(split), encoding="utf-8")
    digest = generation.file_digest(split_file)
    fixed_ids = sorted(
        split["holdout"], key=lambda query_id: hashlib.sha256(f"42:{query_id}".encode()).digest()
    )[:50]
    sample = {
        "split": "holdout", "population_size": 60, "sample_size": 50,
        "seed": 42, "splits_sha256": digest, "query_ids": fixed_ids,
    }
    sample_file = tmp_path / "sample.json"
    sample_file.write_text(json.dumps(sample), encoding="utf-8")
    monkeypatch.setattr(generation, "SAMPLE_FILE", sample_file)
    config = {"split": "holdout", "query_ids": split["holdout"]}
    ids = generation.choose_queries(
        config, split, digest, dry_run=False, limit=None,
    )
    assert ids == fixed_ids and len(ids) == len(set(ids)) == 50
    assert set(ids).issubset(split["holdout"]) and set(ids).isdisjoint(split["dev"])
    sample["query_ids"] = list(reversed(fixed_ids))
    sample_file.write_text(json.dumps(sample), encoding="utf-8")
    with pytest.raises(ValueError, match="抽样规则"):
        generation.choose_queries(config, split, digest, dry_run=False, limit=None)


def test_load_llamaindex_scoring_input_and_summarize(tmp_path, monkeypatch):
    from eval import evaluate_cmedteb_faithfulness as faith

    sample_ids = ["q1", "q2"]
    sample_file = tmp_path / "sample.json"
    sample_file.write_text(json.dumps({"query_ids": sample_ids}), encoding="utf-8")
    monkeypatch.setattr(faith, "BASE_DIR", tmp_path)
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "cmedteb_generation_sample.json").write_text(
        sample_file.read_text(encoding="utf-8"), encoding="utf-8"
    )

    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "summary.json").write_text(json.dumps({"mode": "llamaindex", "full_answer_rate": 0.5}), encoding="utf-8")
    (dir_b / "summary.json").write_text(json.dumps({"mode": "agentic", "full_answer_rate": 1.0}), encoding="utf-8")

    ev = {"chunk_id": "d1:0", "text": "医学证据原文"}
    rows_a = [
        {"query_id": "q1", "question": "问题1", "status": "ok", "answer": "回答1 [1]", "trace": {"evidence": [ev]}},
        {"query_id": "q2", "question": "问题2", "status": "generation_error", "answer": "", "trace": {"evidence": [ev]}},
    ]
    rows_b = [
        {"query_id": "q1", "question": "问题1", "status": "ok", "answer": "回答1b [1]", "trace": {"evidence": [ev]}},
        {"query_id": "q2", "question": "问题2", "status": "insufficient_evidence", "answer": "部分回答2 [1]", "trace": {"evidence": [ev]}},
    ]
    (dir_a / "per_query.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_a) + "\n", encoding="utf-8")
    (dir_b / "per_query.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_b) + "\n", encoding="utf-8")

    bundle = faith.load_llamaindex_scoring_input([dir_a, dir_b])
    assert bundle["modes"] == ("llamaindex", "agentic")
    assert bundle["common"] == ["q1"]
    assert bundle["examples"]["q1", "llamaindex"]["retrieved_contexts"] == ["医学证据原文"]

    scored = {
        ("q1", "llamaindex"): {"status": "ok", "score": 0.9},
        ("q1", "agentic"): {"status": "ok", "score": 1.0},
    }
    summary = faith.summarize(scored, ["q1"], bundle["common"], bundle["generation_summary"], modes=bundle["modes"])
    assert summary["paired_scored_queries"] == 1
    assert summary["modes"]["llamaindex"]["mean_faithfulness_on_paired_queries"] == 0.9
    assert summary["modes"]["agentic"]["mean_faithfulness_on_paired_queries"] == 1.0
