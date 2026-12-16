from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer

from ..paths import resolve_source_file
from .try_batch_import import COLLECTION_NAME
from .try_embeddings import MODEL_NAME, QUERY_PREFIX, QUESTION

TOP_K = 3


def search_textbooks(client, model, question, top_k):
    # 查询和入库使用同一个 BGE 模型。查询前缀沿用前面的实验。
    query_vector = model.encode(
        QUERY_PREFIX + question,
        normalize_embeddings=True,
    )

    # Milvus 一次可以接收多个查询向量。
    # 这里只有一个问题，所以把它的向量放进外层列表。
    results = client.search(
        collection_name=COLLECTION_NAME,
        anns_field="embedding",
        data=[query_vector.tolist()],
        limit=top_k,
        search_params={"metric_type": "COSINE"},
        # 除了相似度，还要取回正文及定位原文所需的字段。
        output_fields=["chunk_id", "text", "source_file", "start_index", "end_index"],
    )

    # 外层列表按查询排列。取第 0 组，就是本次问题命中的教材块。
    return results[0]


def main():
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    client = MilvusClient(uri="http://127.0.0.1:19530", timeout=5)

    try:
        hits = search_textbooks(client, model, QUESTION, TOP_K)
        print("问题：", QUESTION)

        # 字典按文件路径存放已读取的原文。
        # 多个命中来自同一文件时，只读一次教材。
        source_cache = {}

        for rank, hit in enumerate(hits, start=1):
            # entity 包含 output_fields 中点名要求返回的字段。
            evidence = hit["entity"]
            source_path = resolve_source_file(evidence["source_file"])
            start = evidence["start_index"]
            end = evidence["end_index"]

            if source_path not in source_cache:
                source_cache[source_path] = source_path.read_text(encoding="utf-8")

            # [start:end] 包含起点、不包含终点，和切分教材时的约定一致。
            original_text = source_cache[source_path][start:end]
            matches = original_text == evidence["text"]

            print(f"\n[{rank}] {evidence['chunk_id']}")
            # 使用 COSINE 时，Milvus 的 distance 字段越大表示越相似。
            print(f"相似度：{hit['distance']:.4f}")
            print(f"来源：{source_path}，字符 [{start}, {end})")
            print("原文核对：", matches)
            print("正文预览：", evidence["text"][:100])
    finally:
        client.close()


if __name__ == "__main__":
    main()
