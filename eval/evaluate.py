"""对比 MedQA 开发集上的闭卷、纯向量检索和向量检索加重排。"""

import argparse
import json
from contextlib import nullcontext
from itertools import islice

from openai import APIError, AuthenticationError, OpenAI, PermissionDeniedError

from config import DATA_DIR, settings
from rag_modules.dense_retriever import open_textbook_index, search_textbooks
from rag_modules.reranker import load_reranker, rerank_chunks

DEV_FILE = DATA_DIR / "processed" / "medqa" / "dev.jsonl"
# 两种 RAG 模式都只把前 3 段交给生成模型。重排模式多召回候选，
# 目的是让重排模型决定这 3 个名额给谁，避免直接增加模型看到的段落数。
EVIDENCE_TOP_K = 3
RERANK_CANDIDATE_TOP_K = 20


def predict_choice(client, question, options, evidence=()):
    """把题干和选项交给模型，返回模型选择的字母。"""

    # sorted(options) 按 A、B、C、D、E 的顺序排列选项。
    # 每个选项占一行，便于模型区分。
    option_lines = [f"{letter}. {options[letter]}" for letter in sorted(options)]
    formatted_question = "\n".join([question, *option_lines])

    if evidence:
        # 每个命中的块是一条字典，这里只把正文附到模型输入中。
        passages = "\n\n".join(chunk["text"] for chunk in evidence)
        formatted_question += f"\n\n教材资料：\n{passages}"

    response = client.chat.completions.create(
        model=settings.llm_model_id,
        messages=[
            {
                "role": "system",
                "content": "请回答医学选择题。只输出 A、B、C、D、E 中的一个字母。",
            },
            {"role": "user", "content": formatted_question},
        ],
    )

    # strip 清除首尾空白，upper 将小写字母统一转为大写。
    # 如果模型返回空正文，就用空字符串继续评分。
    content = response.choices[0].message.content or ""
    return content.strip().upper()


def main():
    parser = argparse.ArgumentParser(description="MedQA 开发集评测")
    parser.add_argument(
        "--limit", type=int, default=50, help="未指定题目 ID 时，读取开发集前多少道题"
    )
    parser.add_argument("--mode", choices=["closed-book", "rag"], default="closed-book")
    parser.add_argument(
        "--rerank",
        action="store_true",
        help=f"先召回 {RERANK_CANDIDATE_TOP_K} 段，再重排取前 {EVIDENCE_TOP_K} 段",
    )
    parser.add_argument(
        "--question-id",
        nargs="+",
        metavar="ID",
        help="按开发集中的题目 ID 复查，支持一次传入多个 ID，优先于 --limit",
    )
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit 必须是正整数")
    if args.rerank and args.mode != "rag":
        parser.error("--rerank 需要搭配 --mode rag")
    if not settings.llm_api_key:
        raise SystemExit("项目 .env 缺少 LLM_API_KEY")

    with DEV_FILE.open(encoding="utf-8") as file:
        # JSONL 每行一题。用生成器按需解析，取前 N 题时只读需要的行。
        records = (json.loads(line) for line in file if line.strip())
        if args.question_id:
            # 题目 ID 来自原数据行号，与清洗后的位置不同。按 ID 扫描开发集，
            # 保留开发集原顺序。同一个 ID 传入两次也只跑一遍。
            requested_ids = set(args.question_id)
            questions = [row for row in records if row["id"] in requested_ids]
            missing_ids = requested_ids - {row["id"] for row in questions}
            if missing_ids:
                parser.error(f"开发集里找不到题目：{', '.join(sorted(missing_ids))}")
        else:
            # 纯向量和重排使用相同的 --limit，就会取到同一批题。
            questions = list(islice(records, args.limit))

    if not questions:
        raise SystemExit("开发集没有可评测的题目")

    correct = 0
    invalid = 0
    failed = 0

    # 模型权重只在启用重排时加载一次，所有题目共用它。
    reranker = load_reranker() if args.rerank else None
    mode_name = "rag-rerank" if args.rerank else args.mode
    retrieval_context = (
        open_textbook_index() if args.mode == "rag" else nullcontext((None, None))
    )

    # 整轮评测复用同一个客户端，退出 with 时关闭连接。
    with retrieval_context as (milvus, model), OpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=30,
        max_retries=1,
    ) as client:
        for index, record in enumerate(questions, start=1):
            try:
                # 闭卷保留空证据。纯向量模式直接取 Top-3。
                evidence = []
                if args.mode == "rag":
                    candidates = search_textbooks(
                        milvus,
                        model,
                        record["question"],
                        top_k=RERANK_CANDIDATE_TOP_K if args.rerank else EVIDENCE_TOP_K,
                    )
                    evidence = candidates
                    if args.rerank:
                        # 原名次从 1 开始，便于看哪些段落由后面进入了前三。
                        original_ranks = {
                            chunk["chunk_id"]: rank
                            for rank, chunk in enumerate(candidates, start=1)
                        }
                        evidence = rerank_chunks(
                            reranker, record["question"], candidates, top_k=EVIDENCE_TOP_K
                        )
                        selected = [
                            (chunk["chunk_id"], original_ranks[chunk["chunk_id"]])
                            for chunk in evidence
                        ]
                        print(
                            f"{record['id']} 入模证据（块 ID，重排前名次） {selected}",
                            flush=True,
                        )

                # 三种模式共用生成和评分规则。标准答案留在下方评分时读取。
                prediction = predict_choice(
                    client, record["question"], record["options"], evidence
                )
            except (AuthenticationError, PermissionDeniedError) as exc:
                raise SystemExit(f"接口鉴权失败，请检查配置（HTTP {exc.status_code}）")
            except APIError as exc:
                failed += 1
                print(
                    f"{index}/{len(questions)} {record['id']} 请求失败 {type(exc).__name__}",
                    flush=True,
                )
                continue

            expected = record["answer_idx"]
            if prediction not in record["options"]:
                invalid += 1
                shown_prediction = "格式无效"
            else:
                shown_prediction = prediction
                if prediction == expected:
                    correct += 1

            print(
                f"{index}/{len(questions)} {record['id']} "
                f"预测 {shown_prediction} | 标准答案 {expected}",
                flush=True,
            )

    # 格式无效计为答错。接口失败单独统计，从评分分母中扣除。
    scored = len(questions) - failed
    print(f"\n计划评测 {len(questions)} 题，已评分 {scored} 题")
    print(f"格式无效 {invalid} 题，接口失败 {failed} 题")
    if scored:
        print(f"{mode_name}准确率 {correct}/{scored} = {correct / scored:.1%}")
    else:
        print("本轮没有成功评分的题目")


if __name__ == "__main__":
    main()
