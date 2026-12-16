from huggingface_hub import snapshot_download
from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer

from .try_embeddings import MODEL_NAME, QUESTION
from .try_textbook_retrieval import search_textbooks

# 这是根据教材原文，为当前问题手工标出的参考证据。
# 000011 讲药效学和药动学，000012 含毒理学，
# 000013 含药物相互作用，000014 讲新药临床试验。
EXPECTED_IDS = {
    "medqa_zh_all_books_c500_o80_v2_000011",
    "medqa_zh_all_books_c500_o80_v2_000012",
    "medqa_zh_all_books_c500_o80_v2_000013",
    "medqa_zh_all_books_c500_o80_v2_000014",
}


def main():
    # 直接从已有缓存加载 BGE，沿用当前检索的模型和配置。
    model_path = snapshot_download(MODEL_NAME, local_files_only=True)
    model = SentenceTransformer(model_path, device="cpu", local_files_only=True)

    client = MilvusClient(uri="http://127.0.0.1:19530", timeout=5)
    try:
        # 一次检索取前 20 条。之后取同一份排名的前 3 条，
        # 就能比较两个 K 值，避免为同一个问题算两次向量。
        hits = search_textbooks(client, model, QUESTION, top_k=20)
    finally:
        client.close()

    print("问题：", QUESTION)

    for k in (3, 20):
        # hits[:k] 取排名最靠前的 k 条。
        # 用集合保存命中的 ID，后面可以直接比较两个集合。
        retrieved_ids = {hit["entity"]["chunk_id"] for hit in hits[:k]}

        # & 取交集，得到「标过且查到了」的证据。
        matched_ids = EXPECTED_IDS & retrieved_ids

        # - 取差集，得到「标过但没查到」的证据。
        missing_ids = EXPECTED_IDS - retrieved_ids

        recall = len(matched_ids) / len(EXPECTED_IDS)
        print(f"\nRecall@{k} = {len(matched_ids)}/{len(EXPECTED_IDS)} = {recall:.0%}")

        # sorted 让输出顺序固定，方便两次运行时对照。
        print("未命中的参考证据：", sorted(missing_ids))


if __name__ == "__main__":
    main()
