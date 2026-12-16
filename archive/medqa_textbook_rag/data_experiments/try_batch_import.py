import json
from itertools import islice
from pathlib import Path

from pymilvus import DataType, MilvusClient
from sentence_transformers import SentenceTransformer

# 复用前面实验的模型名称和教材文件路径。
from .try_embeddings import CHUNKS_FILE, MODEL_NAME

COLLECTION_NAME = "medqa_textbooks_c500_o80_v2_trial"
SAMPLE_SIZE = 128
BATCH_SIZE = 32


def prepare_collection(client):
    """准备存放教材正文、向量和原文位置的集合。"""

    if not client.has_collection(COLLECTION_NAME):
        # 继续用 chunk_id 作为主键，一条记录对应一个教材块。
        schema = client.create_schema(auto_id=False)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("text", DataType.VARCHAR, max_length=4096)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=512)

        # 这三个字段用于定位原文。起止位置是字符下标，
        # 和分块脚本里的原文切片 text[start_index:end_index] 一致。
        schema.add_field("source_file", DataType.VARCHAR, max_length=512)
        schema.add_field("start_index", DataType.INT64)
        schema.add_field("end_index", DataType.INT64)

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

    # 无论是首次创建还是复用旧集合，都确保它处于可查询状态。
    client.load_collection(COLLECTION_NAME)


def main():
    with CHUNKS_FILE.open(encoding="utf-8") as file:
        # islice 只从文件开头读取指定数量的记录。
        # 分块脚本每行写一条 JSON，所以这里读取前 128 条。
        records = [json.loads(line) for line in islice(file, SAMPLE_SIZE)]

    if len(records) != SAMPLE_SIZE:
        raise ValueError(f"预期读取 {SAMPLE_SIZE} 条，实际读取 {len(records)} 条")

    # 模型在循环外加载一次，四个批次共用。
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    client = MilvusClient(uri="http://127.0.0.1:19530", timeout=5)

    try:
        prepare_collection(client)

        # start 依次为 0、32、64、96。每次取出 32 条记录。
        for start in range(0, len(records), BATCH_SIZE):
            batch = records[start : start + BATCH_SIZE]
            texts = [record["text"] for record in batch]

            # 这一批有 32 段正文，编码后得到形状为 (32, 512) 的数组。
            vectors = model.encode(
                texts,
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            rows = []
            for record, vector in zip(batch, vectors):
                meta = record["metadata"]
                rows.append(
                    {
                        "chunk_id": meta["chunk_id"],
                        "text": record["text"],
                        "embedding": vector.tolist(),
                        "source_file": meta["source_file"],
                        "start_index": meta["start_index"],
                        "end_index": meta["end_index"],
                    }
                )

            # upsert 按主键写入。重跑时，同一个 chunk_id 会更新原记录。
            result = client.upsert(collection_name=COLLECTION_NAME, data=rows)
            batch_number = start // BATCH_SIZE + 1
            print(f"第 {batch_number} 批写入 {result['upsert_count']} 条")

        # 再向数据库查一次总数。这里检查的是库里查得到多少条，
        # 写入日志只表示每次 upsert 处理了多少条。
        count_result = client.query(
            collection_name=COLLECTION_NAME,
            output_fields=["count(*)"],
            consistency_level="Strong",
        )
        stored_count = count_result[0]["count(*)"]
        print("集合实际记录数：", stored_count)
        if stored_count != SAMPLE_SIZE:
            raise RuntimeError(f"预期 {SAMPLE_SIZE} 条，数据库返回 {stored_count} 条")

        # 按主键读回第一条记录，核对实际存进去的引用位置。
        first_id = records[0]["metadata"]["chunk_id"]
        sample = client.get(
            collection_name=COLLECTION_NAME,
            ids=[first_id],
            output_fields=["chunk_id", "source_file", "start_index", "end_index"],
            consistency_level="Strong",
        )
        print("第一条记录的来源：", sample[0])
    finally:
        client.close()


if __name__ == "__main__":
    main()
