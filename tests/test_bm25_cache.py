"""BM25 的本地缓存保留分数与定位，并在源文件变化后重建。"""

import json

import numpy as np

from rag_modules import sparse_retriever
from rag_modules.sparse_retriever import BM25Retriever


def _sample_corpus(path):
    records = [
        {"doc_id": "a", "chunk_id": "a:0", "text": "气虚 疲劳"},
        {"doc_id": "a", "chunk_id": "a:1", "text": "气虚 饮食"},
        {"doc_id": "b", "chunk_id": "b:0", "text": "阴虚 症状"},
        {"doc_id": "c", "chunk_id": "c:0", "text": "运动"},
        {"doc_id": "d", "chunk_id": "d:0", "text": "睡眠"},
    ]
    path.write_text(
        "\n\n".join(json.dumps(row, ensure_ascii=False) for row in records) + "\n",
        encoding="utf-8",
    )


def test_cache_reuses_postings_and_preserves_results(tmp_path, monkeypatch):
    corpus = tmp_path / "chunks.jsonl"
    cache = tmp_path / "index.sqlite3"
    _sample_corpus(corpus)
    cold = BM25Retriever(corpus, cache_path=cache)
    questions = ("气虚 疲劳", "气虚 饮食", "阴虚 症状", "雪")
    expected = [cold.search(question, 20, group_by="doc_id") for question in questions]
    assert expected[0][0]["chunk_id"] == "a:0"

    def fail_to_rebuild(*_):
        raise AssertionError("有效缓存应跳过分块分词")

    monkeypatch.setattr(BM25Retriever, "_tokenized_chunks", fail_to_rebuild)
    warm = BM25Retriever(corpus, cache_path=cache)
    for question, hits in zip(questions, expected, strict=True):
        assert warm.search(question, 20, group_by="doc_id") == hits
        tokens = sparse_retriever.tokenize(question)
        np.testing.assert_array_equal(warm._index.get_scores(tokens), cold._index.get_scores(tokens))


def test_cache_rebuilds_for_changed_content_and_format(tmp_path, monkeypatch):
    corpus = tmp_path / "chunks.jsonl"
    cache = tmp_path / "index.sqlite3"
    _sample_corpus(corpus)
    BM25Retriever(corpus, cache_path=cache)
    original_cache = cache.read_bytes()
    original_data = corpus.read_bytes()
    corpus.write_bytes(original_data.replace("疲劳".encode(), "头晕".encode(), 1))
    rebuilt = BM25Retriever(corpus, cache_path=cache)
    assert rebuilt.search("头晕", 1)[0]["chunk_id"] == "a:0"
    assert cache.read_bytes() != original_cache

    after_data_change = cache.read_bytes()
    monkeypatch.setattr(sparse_retriever, "CACHE_FORMAT_VERSION", sparse_retriever.CACHE_FORMAT_VERSION + 1)
    BM25Retriever(corpus, cache_path=cache)
    assert cache.read_bytes() != after_data_change


def test_broken_cache_can_be_rebuilt(tmp_path):
    corpus = tmp_path / "chunks.jsonl"
    cache = tmp_path / "index.sqlite3"
    _sample_corpus(corpus)
    cache.write_bytes(b"invalid sqlite file")
    rebuilt = BM25Retriever(corpus, cache_path=cache)
    assert rebuilt.search("气虚 疲劳", 1)[0]["chunk_id"] == "a:0"
    assert cache.read_bytes().startswith(b"SQLite format 3")
