"""MedQA 正式教材集合的查询配置。"""

from rag_modules.dense_retriever import open_dense_index, search_dense

COLLECTION_NAME = "medqa_textbooks_bge_small_zh_c500_o80_v2"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
OUTPUT_FIELDS = ["chunk_id", "text", "source_file", "start_index", "end_index"]


def open_textbook_index():
    return open_dense_index(COLLECTION_NAME, embedding_model_name=EMBEDDING_MODEL_NAME)


def search_textbooks(milvus, model, question, top_k=3):
    return search_dense(
        milvus,
        model,
        question,
        collection_name=COLLECTION_NAME,
        output_fields=OUTPUT_FIELDS,
        top_k=top_k,
    )
