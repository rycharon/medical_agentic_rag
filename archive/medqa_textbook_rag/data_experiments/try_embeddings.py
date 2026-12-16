import json

from sentence_transformers import SentenceTransformer

from ..paths import CHUNKS_FILE

MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# 固定两条教材块的 ID，方便每次运行都比较同一组内容。
# 第一段介绍临床药理学，第二段介绍医学影像学。
CHUNK_IDS = [
    "medqa_zh_all_books_c500_o80_v2_000002",
    "medqa_zh_all_books_c500_o80_v2_010627",
]

QUESTION = "临床药理学主要研究什么？"

# BGE 对“用短问题检索长段落”提供了这个查询前缀。
# 只在问题前加这句话，教材正文按原样编码。
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


def load_passages():
    # 用字典保存找到的正文：键是块 ID，值是正文。
    # 逐行读 JSONL，只把实验所需的两段正文留在内存里。
    found = {}

    with CHUNKS_FILE.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            chunk_id = record["metadata"]["chunk_id"]

            if chunk_id in CHUNK_IDS:
                found[chunk_id] = record["text"]

            # 两段都找到了，就不用接着读剩下的文件。
            if len(found) == len(CHUNK_IDS):
                break

    # 如果没找到指定块，先报出缺失的 ID，方便检查文件版本。
    for chunk_id in CHUNK_IDS:
        if chunk_id not in found:
            raise ValueError(f"找不到文本块：{chunk_id}")

    # 按 CHUNK_IDS 的顺序取正文，后面的分数就能和 ID 一一对应。
    return [found[chunk_id] for chunk_id in CHUNK_IDS]


def main():
    passages = load_passages()

    # 用 CPU 加载模型。首次运行时，这一步会下载缺少的模型文件。
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    # 输入两段正文，得到两条向量，形状为 (2, 512)。
    # normalize_embeddings=True 把每条向量的长度缩放为 1，
    # 这样后面用点积就能得到余弦相似度。
    passage_vectors = model.encode(passages, normalize_embeddings=True)

    # 这里传入的是单个字符串，所以得到一条形状为 (512,) 的向量。
    query_vector = model.encode(
        QUERY_PREFIX + QUESTION,
        normalize_embeddings=True,
    )

    # @ 是矩阵乘法运算符。
    # 这里用两段教材的向量分别与问题向量做点积，得到两个分数。
    scores = passage_vectors @ query_vector

    print("问题：", QUESTION)
    print("问题向量形状：", query_vector.shape)
    print("教材向量形状：", passage_vectors.shape)

    # zip 把每个块的 ID、正文和相似度配成一组。
    for chunk_id, passage, score in zip(CHUNK_IDS, passages, scores):
        print(f"\n文本块：{chunk_id}")
        print(f"相似度：{score:.4f}")
        print("正文预览：", passage[:80])


if __name__ == "__main__":
    main()
