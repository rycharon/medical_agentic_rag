"""在 CMedTEB 上按原始文档召回、融合和重排。"""

import json
from contextlib import ExitStack, contextmanager
from threading import Lock

from config import BASE_DIR, settings
from data.build_cmedteb_index import FIELDS, index_identity, inspect_units
from rag_modules.dense_retriever import QUERY_PREFIX, load_embedding_model, search_dense
from rag_modules.hybrid_retriever import RRF_K, fuse_rankings
from rag_modules.reranker import (
    DEFAULT_TITLE_MAX_CHARS,
    extract_doc_title,
    format_rerank_text,
    load_reranker,
    load_title_map,
    rerank_chunks,
    resolve_reranker_source,
)

PREPARED_DIR = BASE_DIR / "data" / "cmedteb" / "prepared"
BM25_CACHE_PATH = PREPARED_DIR.parent / "indexes" / "bm25" / "index.sqlite3"
TITLE_CACHE_PATH = PREPARED_DIR.parent / "indexes" / "doc_titles.json"
TOP_K = 20
RECALL_DEPTH = 40
RERANK_POOL_K = 40
STRATEGIES = ("bm25", "dense", "hybrid", "hybrid-rerank")


class RetrievalError(RuntimeError):
    def __init__(self, stage, cause):
        self.stage = stage
        super().__init__(f"{type(cause).__name__}: {cause}")


class CMedTEBRetriever:
    def __init__(
        self,
        *,
        collection=None,
        milvus=None,
        embedding_model=None,
        bm25=None,
        reranker=None,
        title_map=None,
        fields=FIELDS,
        top_k=TOP_K,
        recall_depth=RECALL_DEPTH,
        rerank_pool_k=RERANK_POOL_K,
    ):
        self.collection = collection
        self.milvus = milvus
        self.embedding_model = embedding_model
        self.bm25 = bm25
        self.reranker = reranker
        self.title_map = title_map
        self.fields = tuple(fields)
        self.top_k = top_k
        self.recall_depth = recall_depth
        self.rerank_pool_k = rerank_pool_k
        self._encode_lock = Lock()
        self._rerank_lock = Lock()

    def rerank(self, question, candidates, *, top_k=None):
        limit = self.top_k if top_k is None else top_k
        return rerank_chunks(
            self.reranker,
            question,
            candidates,
            top_k=limit,
            title_map=self.title_map,
            predict_lock=self._rerank_lock,
        )

    def search(self, question, strategy, *, top_k=None, recall_depth=None, rerank_pool_k=None):
        if strategy not in STRATEGIES:
            raise ValueError(f"未知检索策略：{strategy}")

        final_top_k = self.top_k if top_k is None else top_k
        if strategy == "hybrid-rerank":
            arm_k = self.recall_depth if recall_depth is None else recall_depth
            fuse_k = self.rerank_pool_k if rerank_pool_k is None else rerank_pool_k
        elif strategy == "hybrid":
            arm_k = final_top_k if recall_depth is None else recall_depth
            fuse_k = final_top_k
        else:
            arm_k = final_top_k
            fuse_k = final_top_k

        stage = "dense"
        try:
            if strategy != "bm25":
                dense_hits = search_dense(
                    self.milvus, self.embedding_model, question,
                    collection_name=self.collection, output_fields=list(self.fields),
                    top_k=arm_k, group_by_field="doc_id",
                    encode_lock=self._encode_lock,
                )
                if len({hit["doc_id"] for hit in dense_hits}) != len(dense_hits):
                    raise ValueError("Milvus 文档分组结果含重复 doc_id")
                if strategy == "dense":
                    return dense_hits

            stage = "bm25"
            bm25_hits = self.bm25.search(question, arm_k, group_by="doc_id")
            if strategy == "bm25":
                return bm25_hits

            stage = "rrf"
            candidates = fuse_rankings(dense_hits, bm25_hits, fuse_k, id_field="doc_id")
            dense_by_id = {hit["doc_id"]: hit for hit in dense_hits}
            bm25_by_id = {hit["doc_id"]: hit for hit in bm25_hits}
            for hit in candidates:
                doc_id = hit["doc_id"]
                if doc_id in dense_by_id:
                    dense = dense_by_id[doc_id]
                    hit.update(dense_chunk_id=dense["chunk_id"], score=dense["score"])
                if doc_id in bm25_by_id:
                    sparse = bm25_by_id[doc_id]
                    hit.update(bm25_chunk_id=sparse["chunk_id"], bm25_score=sparse["bm25_score"])

            if strategy == "hybrid-rerank":
                stage = "rerank"
                return self.rerank(question, candidates, top_k=final_top_k)
            return candidates
        except Exception as exc:
            raise RetrievalError(stage, exc) from exc


def open_full_collection(stack, name, fingerprint, expected):
    from pymilvus import MilvusClient

    uri = f"http://{settings.milvus_host}:{settings.milvus_port}"
    client = MilvusClient(uri=uri, timeout=5)
    stack.callback(client.close)
    if not client.has_collection(name, timeout=5):
        raise RuntimeError(f"找不到本版本的全量 CMedTEB 集合 {name}")
    if client.describe_collection(name, timeout=5)["description"] != fingerprint:
        raise RuntimeError(f"集合 {name} 的索引版本与准备数据不一致")
    client.load_collection(name, timeout=60)
    result = client.query(name, output_fields=["count(*)"], consistency_level="Strong", timeout=30)
    actual = result[0]["count(*)"]
    if actual != expected:
        raise RuntimeError(f"全量集合 {name} 尚未就绪，目前 {actual:,}/{expected:,} 条")
    return client


@contextmanager
def open_cmedteb_retriever(
    strategies,
    *,
    device=None,
    recall_depth=RECALL_DEPTH,
    rerank_pool_k=RERANK_POOL_K,
    reranker_model=None,
    reranker_fp16=None,
):
    """加载所需资源，返回检索实例和可复现配置。"""
    if not strategies or set(strategies) - set(STRATEGIES):
        raise ValueError("至少选择一种支持的检索策略")
    if recall_depth < 1 or rerank_pool_k < 1:
        raise ValueError("recall_depth 和 rerank_pool_k 必须为正整数")
    manifest = json.loads((PREPARED_DIR / "manifest.json").read_text(encoding="utf-8"))
    units_path = PREPARED_DIR / "retrieval_units.jsonl"
    with units_path.open("rb") as file:
        units_sha, count = inspect_units(file)
    if count != manifest["counts"]["retrieval_units"]:
        raise RuntimeError("分块文件行数与准备清单不一致")
    name, fingerprint, index_config = index_identity(
        manifest, units_sha, count, settings.embedding_dim
    )
    fields = tuple(index_config.get("fields", FIELDS))
    device = device or settings.device
    config = {
        "retrieval_units_file": index_config["retrieval_units_file"],
        "retrieval_units_sha256": units_sha,
        "retrieval_units": count,
        "raw_files": manifest["raw_files"],
        "top_k": TOP_K,
        "group_by": "doc_id",
        "rrf_k": RRF_K,
    }
    resources = {
        "fields": fields,
        "recall_depth": recall_depth,
        "rerank_pool_k": rerank_pool_k,
    }
    with ExitStack() as stack:
        if any(strategy != "bm25" for strategy in strategies):
            client = open_full_collection(stack, name, fingerprint, count)
            model = load_embedding_model(
                model_name=index_config["model"], revision=index_config["model_revision"], device=device
            )
            resources.update(collection=name, milvus=client, embedding_model=model)
            config["dense"] = {
                "collection": name, "index_version": fingerprint, "device": str(model.device),
                "query_prefix": QUERY_PREFIX,
                **(
                    {"search_ef": max(settings.milvus_hnsw_ef, recall_depth)}
                    if index_config["index_type"] == "HNSW"
                    else {}
                ),
                **index_config,
            }
        if any(strategy != "dense" for strategy in strategies):
            from importlib.metadata import version

            from rag_modules.sparse_retriever import BM25_PARAMETERS, BM25Retriever

            resources["bm25"] = BM25Retriever(units_path, cache_path=BM25_CACHE_PATH)
            config["bm25"] = {
                "tokenizer": "Jieba NFKC lowercase HMM=False",
                "jieba_version": version("jieba"),
                "bm25okapi_version": version("rank-bm25"),
                **BM25_PARAMETERS,
            }
        if "hybrid-rerank" in strategies:
            model_ref = reranker_model or settings.reranker_model_name
            use_fp16 = (
                (settings.reranker_fp16 if reranker_fp16 is None else reranker_fp16)
                and str(device).startswith("cuda")
            )
            snapshot = resolve_reranker_source(model_ref)
            resources["reranker"] = load_reranker(
                snapshot, device=device, fp16=use_fp16, local_files_only=True
            )
            documents_path = PREPARED_DIR / "documents.jsonl"
            if documents_path.is_file():
                resources["title_map"] = load_title_map(documents_path, cache_path=TITLE_CACHE_PATH)
            config["reranker"] = {
                "model": str(model_ref), "model_revision": snapshot.name,
                "device": device, "fp16": use_fp16, "max_length": 512,
                "recall_depth": recall_depth, "rerank_pool_k": rerank_pool_k,
                "title_injection": bool(resources.get("title_map")),
            }
        yield CMedTEBRetriever(**resources), config
