"""验证改写对照的输入边界、回退和指标口径。"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from eval import evaluate_cmedteb_query_rewrite as experiment


def mock_client(content):
    """返回一个只产生指定模型正文的 OpenAI 兼容客户端。"""
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )
    return client


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"query": "药物不良反应"}', ("药物不良反应", "rewritten", None)),
        ('{"query": "原题"}', ("原题", "unchanged", None)),
        ('{"query": " "}', ("原题", "fallback", "ValueError")),
        ('{"query": ["词一", "词二"]}', ("原题", "fallback", "ValueError")),
    ],
)
def test_rewrite_returns_one_query_or_falls_back(content, expected):
    client = mock_client(content)
    assert experiment.rewrite_query(client, "原题") == expected
    client.chat.completions.create.assert_called_once()
    messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert json.loads(messages[1]["content"]) == {"question": "原题"}


def test_rewrite_transport_error_falls_back():
    client = Mock()
    client.chat.completions.create.side_effect = TimeoutError("test")
    assert experiment.rewrite_query(client, "原题") == ("原题", "fallback", "TimeoutError")


def test_only_recall_query_changes_and_hit_metrics_are_distinct(monkeypatch):
    original = "原题"
    client = mock_client('{"query": "检索改写"}')
    a = [{"doc_id": doc_id} for doc_id in ("n1", "n2", "n3", "g1")]
    b = [{"doc_id": doc_id} for doc_id in ("g1", "g2", "g3", "n1")]
    search = Mock(side_effect=[a, b])
    rerank = Mock(side_effect=lambda model, query, pool, top_k: [
        {**hit, "rerank_score": 1.0 / index} for index, hit in enumerate(pool, 1)
    ])
    monkeypatch.setattr(experiment, "search_candidates", search)
    monkeypatch.setattr(experiment, "rerank_chunks", rerank)
    gold = {"g1": 1, "g2": 1, "g3": 1}
    retriever, model = object(), object()

    direct = experiment.evaluate_arm(retriever, model, original, gold)
    rewritten = experiment.evaluate_arm(retriever, model, original, gold, client)
    assert [call.args[1] for call in search.call_args_list] == [original, "检索改写"]
    assert [call.args[1] for call in rerank.call_args_list] == [original, original]
    client.chat.completions.create.assert_called_once()
    assert direct["hit"] and not direct["hit_at_3"] and not direct["full_hit_at_3"]
    assert rewritten["hit"] and rewritten["hit_at_3"] and rewritten["full_hit_at_3"]

    result = experiment.summarize([{
        "query_id": "q", "positive_count": len(gold), "original": direct, "rewritten": rewritten,
    }])
    assert result["gained_hit"] == []
    assert result["gained_hit_at_3"] == result["gained_full_hit_at_3"] == ["q"]
    assert result["original"]["hit_rate"] == 1.0
    assert result["rewritten"]["full_hit_at_3_rate"] == 1.0
    assert result["added_latency_ms_paired"]["queries"] == 1
