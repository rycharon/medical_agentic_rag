from dotenv import dotenv_values
from huggingface_hub import snapshot_download
from openai import OpenAI
from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer

from config import BASE_DIR

from ..paths import resolve_source_file
from .try_embeddings import MODEL_NAME, QUESTION
from .try_textbook_retrieval import TOP_K, search_textbooks


def main():
    # 读取当前项目的 .env。dotenv_values 返回一个字典，
    # 例如 config["LLM_MODEL_ID"] 就是接口实际使用的模型名。
    config = dotenv_values(BASE_DIR / ".env")
    required_keys = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL_ID")
    missing = [key for key in required_keys if not config.get(key)]
    if missing:
        raise ValueError(f"项目 .env 缺少配置：{', '.join(missing)}")

    # 找到模型的本地缓存目录，再从这个目录加载 BGE。
    # 这台电脑已有模型文件，因此检索阶段可以离线运行。
    model_path = snapshot_download(MODEL_NAME, local_files_only=True)
    model = SentenceTransformer(model_path, device="cpu", local_files_only=True)

    milvus = MilvusClient(uri="http://127.0.0.1:19530", timeout=5)
    try:
        hits = search_textbooks(milvus, model, QUESTION, TOP_K)
    finally:
        milvus.close()

    if not hits:
        print("没有检索到可用的教材片段。")
        return

    # enumerate 从 1 开始编号。编号由程序分配，
    # 模型看到的是 [1]、[2]、[3] 和对应的教材正文。
    evidence_blocks = []
    for number, hit in enumerate(hits, start=1):
        evidence = hit["entity"]
        evidence_blocks.append(f"[{number}]\n{evidence['text']}")

    # 用两个换行符隔开各段正文，让证据边界更清楚。
    context = "\n\n".join(evidence_blocks)

    # system 消息说明回答规则，user 消息包含本次的问题和教材。
    messages = [
        {
            "role": "system",
            "content": (
                "你是医学教材知识问答助手。只依据给出的教材片段回答。"
                "在每个主要结论后标注支持它的引用编号，例如 [3]。"
                "仅可使用材料中出现的编号。证据不足时说明能确定的内容和缺口。"
            ),
        },
        {
            "role": "user",
            "content": f"问题：{QUESTION}\n\n教材片段：\n{context}",
        },
    ]

    # OpenAI 是客户端类。base_url 决定请求发到你配置的模型服务。
    # 这次请求会把问题和三个教材片段发给该服务。
    with OpenAI(
        api_key=config["LLM_API_KEY"],
        base_url=config["LLM_BASE_URL"],
        timeout=30,
    ) as llm:
        response = llm.chat.completions.create(
            model=config["LLM_MODEL_ID"],
            messages=messages,
        )

    # choices[0] 取第一条回复，message.content 是回答正文。
    print("问题：", QUESTION)
    print("\n回答：", response.choices[0].message.content)

    # 展示给模型的编号和原文位置，供你逐条核对引用。
    print("\n可引用资料：")
    for number, hit in enumerate(hits, start=1):
        evidence = hit["entity"]
        print(
            f"[{number}] {evidence['chunk_id']} | "
            f"{resolve_source_file(evidence['source_file'])} | "
            f"字符 [{evidence['start_index']}, {evidence['end_index']})"
        )


if __name__ == "__main__":
    main()
