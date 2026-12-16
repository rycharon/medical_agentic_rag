"""医学教材单轮问答的命令行入口。"""

from config import BASE_DIR, settings
from rag_modules.llm import open_llm_client

from .paths import resolve_source_file
from .retrieval import open_textbook_index, search_textbooks


def generate_answer(question, evidence):
    """根据检索到的教材生成答案。"""

    # 给每段教材分配一个编号。下方打印来源时沿用这个顺序，
    # 所以模型回答里的 [1] 可以对应到第一段教材的原文位置。
    passages = "\n\n".join(
        f"[{number}]\n{chunk['text']}" for number, chunk in enumerate(evidence, start=1)
    )

    with open_llm_client() as client:
        response = client.chat.completions.create(
            model=settings.llm_model_id,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是医学教材知识问答助手。根据给出的教材片段回答问题，"
                        "在主要结论后标注支持它的编号，例如 [1]。"
                        "证据不足时说明缺少什么信息。"
                    ),
                },
                {
                    "role": "user",
                    "content": f"问题：{question}\n\n教材片段：\n{passages}",
                },
            ],
        )

    return (response.choices[0].message.content or "").strip()


def main():
    question = input("请输入一个医学教材问题：").strip()
    if not question:
        raise SystemExit("请输入非空问题。")
    if not settings.llm_api_key:
        raise SystemExit("项目 .env 缺少 LLM_API_KEY。")

    # search_textbooks 会把 Milvus 命中转成 Python 字典列表。
    # 检索完成后可以先关闭数据库连接，再用已取回的正文生成答案。
    with open_textbook_index() as (milvus, model):
        evidence = search_textbooks(milvus, model, question, top_k=3)

    if not evidence:
        raise SystemExit("未检索到可用的教材片段。")

    answer = generate_answer(question, evidence)
    if not answer:
        raise SystemExit("模型返回了空回答。")

    print("\n回答：", answer)
    print("\n检索来源：")
    for number, chunk in enumerate(evidence, start=1):
        source_path = resolve_source_file(chunk["source_file"]).relative_to(BASE_DIR)
        print(
            f"[{number}] {chunk['chunk_id']} | {source_path.as_posix()} | "
            f"字符 [{chunk['start_index']}, {chunk['end_index']})"
        )


if __name__ == "__main__":
    main()
