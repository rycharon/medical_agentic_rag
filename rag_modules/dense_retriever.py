"""
Dense Vector Retriever Module.
Milvus 2.5 dense vector retriever with parent-child chunk mapping.
"""

from contextlib import contextmanager

from pymilvus import MilvusClient

from config import settings

COLLECTION_NAME = "medqa_textbooks_bge_small_zh_c500_o80_v2"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


@contextmanager
def open_textbook_index():
    # 进入 with 时建立连接并加载模型。整轮评测复用这两个对象。
    # 这里才导入向量模型相关的库，闭卷模式可以直接启动。
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    uri = f"http://{settings.milvus_host}:{settings.milvus_port}"
    milvus = MilvusClient(uri=uri, timeout=5)

    try:
        if not milvus.has_collection(COLLECTION_NAME, timeout=5):
            raise RuntimeError(f"找不到正式教材集合 {COLLECTION_NAME}")

        milvus.load_collection(COLLECTION_NAME, timeout=30)

        # 使用先前下载好的 BGE 权重，和入库使用同一个模型。
        model_path = snapshot_download(
            settings.embedding_model_name,
            local_files_only=True,
        )
        model = SentenceTransformer(
            model_path, device=settings.device, local_files_only=True
        )

        # yield 把这两个对象交给 with 里面的评测代码。
        yield milvus, model
    finally:
        milvus.close()


def search_textbooks(milvus, model, question, top_k=3):
    # 这里只用题干检索。选项会在下一步与教材一起交给生成模型。
    vector = model.encode(QUERY_PREFIX + question, normalize_embeddings=True)
    results = milvus.search(
        collection_name=COLLECTION_NAME,
        anns_field="embedding",
        data=[vector.tolist()],
        limit=top_k,
        search_params={"metric_type": "COSINE"},
        output_fields=["chunk_id", "text", "source_file", "start_index", "end_index"],
        timeout=15,
    )

    # 一个查询向量对应一组结果。返回正文、来源及相似度。
    return [{**hit["entity"], "score": hit["distance"]} for hit in results[0]]
