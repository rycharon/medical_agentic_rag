"""验证短标题过滤、Step 2 全链路切分/建库/BM25 索引及重排非破坏性注入。"""

import json
from unittest.mock import Mock

from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from data.build_cmedteb_index import V2_FIELDS, index_identity, selected_units
from data.prepare_cmedteb import chunk_spans, write_corpus
from rag_modules.cmedteb_llama_engine import CMedTEBLlamaReranker
from rag_modules.reranker import extract_doc_title, format_rerank_text, load_title_map, rerank_chunks
from rag_modules.sparse_retriever import BM25Retriever


class _CharTokenizer:
    """按单字符模拟 BertTokenizerFast，方便离线精准验证切块与偏移。"""

    model_max_length = 24

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def encode(self, text, truncation=False, verbose=False, add_special_tokens=True):
        extra = 2 if add_special_tokens else 0
        return list(range(len(text) + extra))

    def __call__(self, texts, add_special_tokens=True, return_offsets_mapping=False, truncation=False, verbose=False):
        extra = 2 if add_special_tokens else 0
        input_ids = [list(range(len(t) + extra)) for t in texts]
        out = {"input_ids": input_ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [[(i, i + 1) for i in range(len(t))] for t in texts]
        return out


def test_extract_doc_title_skips_overlong_or_single_line():
    assert extract_doc_title("  \n短标题\n正文") == "短标题"
    assert extract_doc_title("没有换行的整段医学文本内容") == ""
    too_long = "这是一条超过三十个字符的非常冗长的患者主诉首行内容描述用来触发跳过规则\n后续正文"
    assert len(too_long.split("\n", 1)[0]) > 30
    assert extract_doc_title(too_long) == ""


def test_load_title_map_builds_and_reuses_cache(tmp_path):
    docs_path = tmp_path / "documents.jsonl"
    cache_path = tmp_path / "doc_titles.json"
    docs_path.write_text(
        "\n".join([
            json.dumps({"doc_id": "1", "text": "脑皮一跳一跳疼是什么原因\n脑皮一般指脑部..."}, ensure_ascii=False),
            json.dumps({"doc_id": "2", "text": "\n\n高血压用药注意事项\n长期规范用药。"}, ensure_ascii=False),
            json.dumps({"doc_id": "3", "text": "这条首行标题故意写得特别长超过三十个字符看看会不会被跳过不注入\n正文"}, ensure_ascii=False),
        ]) + "\n",
        encoding="utf-8",
    )

    first = load_title_map(docs_path, cache_path=cache_path)
    assert first == {"1": "脑皮一跳一跳疼是什么原因", "2": "高血压用药注意事项"}
    assert cache_path.is_file()

    docs_path_stat = docs_path.stat()
    second = load_title_map(docs_path, cache_path=cache_path)
    assert second == first
    assert docs_path.stat().st_mtime_ns == docs_path_stat.st_mtime_ns


def test_format_rerank_text_respects_length_and_retrieval_text():
    titles = {"d1": "妊娠期甲亢治疗", "d2": "A" * 40}
    head = {"doc_id": "d1", "start_index": 0, "text": "妊娠期甲亢治疗\n首选丙硫氧嘧啶。"}
    tail = {"doc_id": "d1", "start_index": 394, "text": "、注意事项包括监测肝功能。"}
    long_title_tail = {"doc_id": "d2", "start_index": 394, "text": "、正文片段"}
    prepared = {"doc_id": "d1", "start_index": 394, "text": "原文本", "retrieval_text": "妊娠期甲亢治疗\n原文本"}

    assert format_rerank_text(head, titles) == head["text"]
    assert format_rerank_text(tail, titles) == "妊娠期甲亢治疗\n、注意事项包括监测肝功能。"
    assert format_rerank_text(long_title_tail, titles) == "、正文片段"
    assert format_rerank_text(prepared, titles) == "妊娠期甲亢治疗\n原文本"


def test_rerank_chunks_and_llama_reranker_preserve_original_text():
    titles = {"d1": "脊髓栓系手术"}
    candidates = [
        {"doc_id": "d2", "chunk_id": "d2:0", "start_index": 0, "end_index": 6, "text": "普通脂肪瘤"},
        {"doc_id": "d1", "chunk_id": "d1:1", "start_index": 390, "end_index": 400, "text": "需尽早松解终丝"},
    ]
    model = Mock()
    model.predict.return_value = [0.2, 0.95]

    ranked = rerank_chunks(model, "脊髓栓系怎么办", candidates, top_k=2, title_map=titles)
    pairs = model.predict.call_args.args[0]
    assert pairs == [
        ("脊髓栓系怎么办", "普通脂肪瘤"),
        ("脊髓栓系怎么办", "脊髓栓系手术\n需尽早松解终丝"),
    ]
    assert ranked[0]["doc_id"] == "d1"
    assert ranked[0]["text"] == "需尽早松解终丝"

    nodes = [
        NodeWithScore(
            node=TextNode(id_="d2:0", text="普通脂肪瘤", metadata={"doc_id": "d2", "start_index": 0}),
            score=0.5,
        ),
        NodeWithScore(
            node=TextNode(id_="d1:1", text="需尽早松解终丝", metadata={"doc_id": "d1", "start_index": 390}),
            score=0.4,
        ),
    ]
    llama_reranker = CMedTEBLlamaReranker(reranker=model, top_n=2, title_map=titles)
    out_nodes = llama_reranker.postprocess_nodes(nodes, query_bundle=QueryBundle("脊髓栓系怎么办"))
    assert out_nodes[0].node.metadata["doc_id"] == "d1"
    assert out_nodes[0].node.get_content() == "需尽早松解终丝"


def test_prepare_and_bm25_and_index_identity_v2(tmp_path, monkeypatch):
    from collections import Counter
    import data.prepare_cmedteb as prep

    monkeypatch.setattr(prep, "CHUNK_TOKENS", 22)
    monkeypatch.setattr(prep, "OVERLAP_TOKENS", 4)

    records = [
        {"doc_id": "short", "text": "短标题\n短正文内容"},
        {"doc_id": "long", "text": "短标题\n" + "甲乙丙丁戊己庚辛壬癸" * 4},
        {"doc_id": "longtitle", "text": ("超长标题" * 9) + "\n" + "子丑寅卯辰巳午未" * 4},
    ]
    stats = Counter()
    write_corpus(iter(records), tmp_path, _CharTokenizer(), stats)

    units = [json.loads(line) for line in (tmp_path / "retrieval_units.jsonl").read_text(encoding="utf-8").splitlines()]
    long_units = [u for u in units if u["doc_id"] == "long"]
    assert len(long_units) >= 2
    assert long_units[0]["retrieval_text"] == long_units[0]["text"]
    assert long_units[1]["retrieval_text"] == "短标题\n" + long_units[1]["text"]
    assert all(u["token_count"] <= 24 for u in units)

    # 长标题文档不应该注入超长标题
    lt_units = [u for u in units if u["doc_id"] == "longtitle"]
    assert len(lt_units) >= 2
    assert lt_units[0]["title"] == ""
    assert all(u["retrieval_text"] == u["text"] for u in lt_units)

    # 字符偏移依然严格对应原始 doc["text"]
    docs = {r["doc_id"]: r["text"] for r in records}
    for u in units:
        assert docs[u["doc_id"]][u["start_index"]:u["end_index"]] == u["text"]

    # BM25 索引应命中由注入标题带来的词汇，并返回原 text
    bm25 = BM25Retriever(tmp_path / "retrieval_units.jsonl", cache_path=tmp_path / "bm25.sqlite3")
    hits = bm25.search("短标题", top_k=20)
    hit_chunks = {h["chunk_id"]: h for h in hits}
    assert long_units[1]["chunk_id"] in hit_chunks
    assert hit_chunks[long_units[1]["chunk_id"]]["text"] == long_units[1]["text"]

    # v2 index_identity 校验与 selected_units
    manifest = {
        "raw_files": {"corpus.jsonl": {"sha256": "abc"}},
        "tokenizer": {"model": "BAAI/bge-small-zh-v1.5", "model_revision": "rev"},
        "chunking": {
            "max_observed_utf8_bytes": stats["max_text_bytes"],
            "max_input_tokens": 24,
            "title_injection_max_chars": 30,
        },
    }
    name, _, cfg = index_identity(manifest, "sha", len(units), 512)
    assert name.startswith("cmedteb_dense_v2_")
    assert tuple(cfg["fields"]) == V2_FIELDS
    with (tmp_path / "retrieval_units.jsonl").open("rb") as f:
        rows = list(selected_units(f, len(units), None, stats["max_text_bytes"], 24, fields=V2_FIELDS))
    assert len(rows) == len(units)


def test_recursive_chunk_spans_respect_sentence_boundaries_and_decimals(monkeypatch):
    import data.prepare_cmedteb as prep

    monkeypatch.setattr(prep, "OVERLAP_TOKENS", 12)
    text = (
        "短标题\n"
        "血糖正常值为3.9-6.1mmol/L。\n"
        "第一条注意饮食控制。\n"
        "第二条建议适量运动并监测指标。\n"
        "无标点超长英文序列ABCDEFGHIJKLMNOPQRST"
    )
    offsets = [(i, i + 1) for i in range(len(text))]
    spans = list(chunk_spans(text, offsets, window=36))
    pieces = [text[s:e] for s, e in spans]

    # 小数点 3.9 / 6.1 不会被 "." 误切，换行与句末优先对齐
    assert any("3.9-6.1mmol/L。\n" in p for p in pieces)
    assert not any(p.startswith(".") or p.endswith("3.") for p in pieces)
    # 第一块尾部应落在完整句末（换行或句号）
    assert pieces[0].endswith(("。\n", "。"))
    # 相邻块存在完整句级重叠（除非单段超长兜底）
    assert "第一条注意饮食控制。\n" in pieces[0] and "第一条注意饮食控制。\n" in pieces[1]
    # 无标点长串触发兜底切分，且每块均不越界
    assert all(0 <= s < e <= len(text) for s, e in spans)
    assert spans[-1][1] == len(text)


def test_cmedteb_retriever_expands_recall_pool_and_llama_defer(monkeypatch):
    from rag_modules.cmedteb_llama_engine import CMedTEBLlamaRetriever
    from rag_modules.cmedteb_retriever import CMedTEBRetriever, TOP_K

    def make_hits(prefix, count):
        return [
            {
                "doc_id": f"{prefix}_{i}",
                "chunk_id": f"{prefix}_{i}:0",
                "text": f"正文 {prefix} {i}",
                "start_index": 0,
                "end_index": 8,
                "score": 1.0 - i * 0.01,
            }
            for i in range(count)
        ]

    dense_calls = []

    def fake_search_dense(milvus, model, query, *, collection_name, output_fields, top_k=3, **kwargs):
        dense_calls.append(top_k)
        return make_hits("d", top_k)

    monkeypatch.setattr("rag_modules.cmedteb_retriever.search_dense", fake_search_dense)

    bm25 = Mock()
    bm25.search.side_effect = lambda q, k, group_by="doc_id": [
        {**h, "bm25_score": 20.0 - i} for i, h in enumerate(make_hits("b", k))
    ]
    reranker = Mock()
    reranker.predict.side_effect = lambda pairs, **kwargs: [float(i) for i in range(len(pairs))]

    retriever = CMedTEBRetriever(
        collection="c",
        milvus=Mock(),
        embedding_model=Mock(),
        bm25=bm25,
        reranker=reranker,
        recall_depth=40,
        rerank_pool_k=40,
    )

    # 纯 hybrid 维持 TOP_K=20 口径
    hybrid_hits = retriever.search("测试问题", "hybrid")
    assert dense_calls[-1] == TOP_K
    assert len(hybrid_hits) == TOP_K

    # hybrid-rerank 放宽到单路 40、融合 40 进重排，最终仍返回 20
    reranked_hits = retriever.search("测试问题", "hybrid-rerank")
    assert dense_calls[-1] == 40
    assert bm25.search.call_args.args[1] == 40
    assert len(reranker.predict.call_args.args[0]) == 40
    assert len(reranked_hits) == TOP_K

    # LlamaIndex 解耦召回器也应拿到 40 条候选，交由 CMedTEBLlamaReranker 截断回 20
    llama_retriever = CMedTEBLlamaRetriever(retriever, strategy="hybrid-rerank", defer_rerank=True)
    nodes = llama_retriever.retrieve("测试问题")
    assert len(nodes) == 40
    out_nodes = CMedTEBLlamaReranker(reranker=reranker, top_n=TOP_K).postprocess_nodes(
        nodes, query_bundle=QueryBundle("测试问题")
    )
    assert len(out_nodes) == TOP_K


def test_resolve_reranker_source_and_fp16_cuda_guard(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    import torch
    from rag_modules.reranker import load_reranker, resolve_reranker_source

    local_dir = tmp_path / "local-reranker"
    local_dir.mkdir()
    assert resolve_reranker_source(str(local_dir)) == local_dir

    captured = []

    def fake_cross_encoder(model_path, **kwargs):
        captured.append((model_path, kwargs))
        return SimpleNamespace(model_path=model_path, kwargs=kwargs)

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=fake_cross_encoder))
    load_reranker(local_dir, device="cpu", fp16=True, local_files_only=True)
    load_reranker(local_dir, device="cuda", fp16=True, local_files_only=True)

    assert "model_kwargs" not in captured[0][1]
    assert captured[1][1]["model_kwargs"] == {"torch_dtype": torch.float16}


def test_benchmark_milvus_hnsw_helpers():
    from eval.benchmark_milvus_hnsw import _overlap_ratio, parse_ef_list, run_dense_arm

    assert parse_ef_list("64, 128, 64, 200") == [64, 128, 200]
    assert _overlap_ratio(["a", "b", "c"], ["a", "c", "d", "e"], 4) == 0.5

    client = Mock()
    client.search.return_value = [[
        {"entity": {"doc_id": "d1", "chunk_id": "d1:0"}, "distance": 0.9},
        {"entity": {"doc_id": "d2", "chunk_id": "d2:0"}, "distance": 0.8},
    ]]
    questions = [("q1", "测试问题", {"d1": 1, "d3": 1})]
    summary, hits = run_dense_arm(
        client,
        collection_name="col",
        query_vectors=[[0.1, 0.2]],
        questions=questions,
        output_fields=["doc_id", "chunk_id"],
        top_k=40,
        search_params={"metric_type": "COSINE", "params": {"ef": 64}},
        ref_rankings=[["d1", "d3"]],
    )
    assert len(hits) == 1
    assert summary["metrics_at_20"]["hit_at_3"] == 1
    assert summary["overlap_vs_flat"]["at_40"] == 0.5


def test_hnsw_index_identity_and_default_search_params():
    from rag_modules.dense_retriever import default_search_params

    manifest = {
        "raw_files": {"corpus.jsonl": {"sha256": "abc"}},
        "tokenizer": {"model": "BAAI/bge-small-zh-v1.5", "model_revision": "rev"},
        "chunking": {
            "max_observed_utf8_bytes": 1000,
            "max_input_tokens": 512,
            "title_injection_max_chars": 30,
        },
    }
    hnsw_name, _, hnsw_cfg = index_identity(manifest, "sha", 10, 512)
    flat_name, _, flat_cfg = index_identity(manifest, "sha", 10, 512, index_type="FLAT")
    assert hnsw_name != flat_name
    assert hnsw_cfg["index_type"] == "HNSW"
    assert hnsw_cfg["index_params"] == {"M": 16, "efConstruction": 200}
    assert flat_cfg["index_type"] == "FLAT"
    assert default_search_params(top_k=40) == {"metric_type": "COSINE", "params": {"ef": 128}}
    assert default_search_params(top_k=200) == {"metric_type": "COSINE", "params": {"ef": 200}}
    assert default_search_params(top_k=40, index_type="FLAT") == {"metric_type": "COSINE"}
