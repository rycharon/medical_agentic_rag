"""在指定的 Milvus 集合上执行向量检索。"""

from contextlib import contextmanager, nullcontext

from config import settings

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


def load_embedding_model(*, model_name=None, revision=None, device=None):
    """从本地缓存加载建库或检索使用的 SentenceTransformer。"""
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    model_path = snapshot_download(
        model_name or settings.embedding_model_name,
        revision=revision,
        local_files_only=True,
    )
    return SentenceTransformer(
        model_path, device=device or settings.device, local_files_only=True
    )


@contextmanager
def open_dense_index(collection_name, *, embedding_model_name=None, embedding_model_revision=None):
    # 进入 with 时建立连接并加载模型。整轮评测复用这两个对象。
    # 这里才导入向量模型相关的库，闭卷模式可以直接启动。
    from pymilvus import MilvusClient

    uri = f"http://{settings.milvus_host}:{settings.milvus_port}"
    milvus = MilvusClient(uri=uri, timeout=5)

    try:
        if not milvus.has_collection(collection_name, timeout=5):
            raise RuntimeError(f"找不到向量集合 {collection_name}")

        milvus.load_collection(collection_name, timeout=30)

        model = load_embedding_model(
            model_name=embedding_model_name, revision=embedding_model_revision
        )

        # yield 把这两个对象交给 with 里面的评测代码。
        yield milvus, model
    finally:
        milvus.close()


def default_search_params(*, top_k=3, index_type=None, hnsw_ef=None):
    resolved_type = (index_type or settings.milvus_index_type).upper()
    if resolved_type == "HNSW":
        ef = max(settings.milvus_hnsw_ef if hnsw_ef is None else hnsw_ef, top_k)
        return {"metric_type": "COSINE", "params": {"ef": ef}}
    return {"metric_type": "COSINE"}


def search_dense(
    milvus,
    model,
    query,
    *,
    collection_name,
    output_fields,
    top_k=3,
    query_prefix=QUERY_PREFIX,
    group_by_field=None,
    encode_lock=None,
    search_params=None,
):
    with encode_lock if encode_lock is not None else nullcontext():
        vector = model.encode(query_prefix + query, normalize_embeddings=True)
    params = search_params or default_search_params(top_k=top_k)
    results = milvus.search(
        collection_name=collection_name,
        anns_field="embedding",
        data=[vector.tolist()],
        limit=top_k,
        search_params=params,
        output_fields=output_fields,
        timeout=15,
        **({"group_by_field": group_by_field} if group_by_field is not None else {}),
    )

    # 一个查询向量对应一组结果。保留指定字段并附上相似度。
    return [{**hit["entity"], "score": hit["distance"]} for hit in results[0]]
