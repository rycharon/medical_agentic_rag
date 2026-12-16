from pymilvus import DataType, MilvusClient
from sentence_transformers import SentenceTransformer

from .try_embeddings import (
    CHUNK_IDS,
    MODEL_NAME,
    QUERY_PREFIX,
    QUESTION,
    load_passages,
)

# 给两条数据单独建一个实验集合。
COLLECTION_NAME = "medqa_embedding_demo"


def main():
    # 复用上一步的两段教材、同一个模型和同一个问题，
    # 这样就能直接对照 Python 算出的相似度。
    passages = load_passages()
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    passage_vectors = model.encode(passages, normalize_embeddings=True)
    query_vector = model.encode(
        QUERY_PREFIX + QUESTION,
        normalize_embeddings=True,
    )

    client = MilvusClient(uri="http://127.0.0.1:19530", timeout=5)

    try:
        if not client.has_collection(COLLECTION_NAME):
            # Schema 定义集合里有哪些字段、每个字段存什么类型。
            # auto_id=False 表示由我们提供主键，直接使用分块时生成的 ID。
            schema = client.create_schema(auto_id=False)
            schema.add_field(
                "chunk_id", DataType.VARCHAR, is_primary=True, max_length=128
            )
            schema.add_field("text", DataType.VARCHAR, max_length=4096)
            schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=512)

            # 告诉 Milvus 去哪个字段比较向量，以及怎么计算相似度。
            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="embedding",
                index_type="FLAT",
                metric_type="COSINE",
            )

            client.create_collection(
                collection_name=COLLECTION_NAME,
                schema=schema,
                index_params=index_params,
            )

        # 将集合加载到可检索状态。重复运行时也可以复用已有集合。
        client.load_collection(COLLECTION_NAME)

        rows = []

        # zip 把同一段教材的 ID、正文和向量配成一条记录。
        # BGE 返回的是 NumPy 数组，tolist() 将它转成普通 Python 列表。
        for chunk_id, passage, vector in zip(CHUNK_IDS, passages, passage_vectors):
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "text": passage,
                    "embedding": vector.tolist(),
                }
            )

        # upsert 按主键写入。第一次是插入，再运行会更新同一批 ID。
        client.upsert(collection_name=COLLECTION_NAME, data=rows)

        results = client.search(
            collection_name=COLLECTION_NAME,
            anns_field="embedding",
            # 外层列表表示本次有一个查询向量，内层列表是它的 512 个数字。
            data=[query_vector.tolist()],
            limit=2,
            search_params={"metric_type": "COSINE"},
            # 把正文一起取回，这样才能看到分数对应的是哪段教材。
            output_fields=["text"],
            # 让紧接着写入的这次查询读到刚写进去的数据。
            consistency_level="Strong",
        )

        print("问题：", QUESTION)

        # 每个查询向量对应一组结果。results[0] 是第一个问题的命中列表。
        for rank, hit in enumerate(results[0], start=1):
            print(f"\n第 {rank} 名：{hit['chunk_id']}")
            # Milvus 返回字段名叫 distance，使用 COSINE 时数值越大越相似。
            print(f"相似度：{hit['distance']:.4f}")
            print("正文预览：", hit["entity"]["text"][:80])
    finally:
        client.close()


if __name__ == "__main__":
    main()
