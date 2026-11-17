import json
from pathlib import Path

# 当前脚本在 data 目录，向上一级就是项目根目录
project_dir = Path(__file__).resolve().parents[1]

question_file = (
    project_dir / "data_clean" / "data_clean" / "questions" / "Mainland" / "dev.jsonl"
)

with question_file.open(encoding="utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]

print("题目数量：", len(records))
print("字段名称：", list(records[0].keys()))

for index, record in enumerate(records[:2], start=1):
    print(f"\n第 {index} 道题：")
    print(json.dumps(record, ensure_ascii=False, indent=2))


def format_question(record):
    lines = [record["question"]]

    for label, content in record["options"].items():
        lines.append(f"{label}. {content}")

    return "\n".join(lines)


# 用题干完整的第二道题验证格式
sample = records[1]
model_input = format_question(sample)

print("\n整理后的模型输入：")
print(model_input)

# 标准答案单独保留，供后面的评测程序使用
expected_answer = sample["answer_idx"]

invalid_cases = []  # 可以明确判断的数据错误
review_cases = []  # 需要进一步查看的疑似问题

for row_number, record in enumerate(records, start=1):
    case_id = f"medqa_mainland_dev_{row_number:06d}"

    question = record["question"]
    options = record["options"]
    answer_idx = record["answer_idx"]

    errors = []

    if not question.strip():
        errors.append("题干为空")

    if answer_idx not in options:
        errors.append("答案字母不在选项中")
    elif options[answer_idx] != record["answer"]:
        errors.append("答案字母与答案文本不一致")

    if errors:
        invalid_cases.append(
            {
                "id": case_id,
                "errors": errors,
            }
        )

    # 逗号结尾只是可疑信号，不能据此自动删除题目
    if question.rstrip().endswith(("，", ",")):
        review_cases.append(
            {
                "id": case_id,
                "reason": "题干以逗号结尾，疑似不完整",
                "question": question,
            }
        )

print("\n明确的数据错误数量：", len(invalid_cases))
print("待复核的题目数量：", len(review_cases))

for case in review_cases[:5]:
    print(case)

seen_questions = {}
duplicate_cases = []
conflict_cases = []

for row_number, record in enumerate(records, start=1):
    case_id = f"medqa_mainland_dev_{row_number:06d}"

    # 将题干和选项转换成可用于比较的字符串
    signature = json.dumps(
        {
            "question": record["question"],
            "options": record["options"],
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    if signature not in seen_questions:
        seen_questions[signature] = {
            "id": case_id,
            "answer_idx": record["answer_idx"],
        }
        continue

    first_case = seen_questions[signature]

    duplicate_info = {
        "first_id": first_case["id"],
        "duplicate_id": case_id,
    }

    if record["answer_idx"] == first_case["answer_idx"]:
        duplicate_cases.append(duplicate_info)
    else:
        conflict_cases.append(duplicate_info)

print("\n答案一致的额外重复记录数：", len(duplicate_cases))
print("答案冲突的额外记录数：", len(conflict_cases))
print("去重后的题干与选项组合数：", len(seen_questions))
print("重复记录示例：", duplicate_cases[:3])

# 与 dev.jsonl 位于同一目录
test_file = question_file.with_name("test.jsonl")

with test_file.open(encoding="utf-8") as file:
    test_records = [json.loads(line) for line in file if line.strip()]

overlap_cases = []
overlap_signatures = set()

for row_number, record in enumerate(test_records, start=1):
    test_id = f"medqa_mainland_test_{row_number:06d}"

    signature = json.dumps(
        {
            "question": record["question"],
            "options": record["options"],
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    if signature in seen_questions:
        dev_case = seen_questions[signature]
        overlap_signatures.add(signature)

        overlap_cases.append(
            {
                "dev_id": dev_case["id"],
                "test_id": test_id,
                "answer_consistent": (dev_case["answer_idx"] == record["answer_idx"]),
            }
        )

conflict_count = sum(not case["answer_consistent"] for case in overlap_cases)

print("\n测试集原始记录数：", len(test_records))
print("跨集合重复的不同题目数：", len(overlap_signatures))
print("跨集合重复记录中的答案冲突数：", conflict_count)
print("跨集合重复示例：", overlap_cases[:3])

def inspect_duplicates(rows, split_name):
    seen = {}
    duplicates = []
    conflicts = []

    for row_number, record in enumerate(rows, start=1):
        case_id = f"medqa_mainland_{split_name}_{row_number:06d}"

        signature = json.dumps(
            {
                "question": record["question"],
                "options": record["options"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )

        if signature not in seen:
            seen[signature] = {
                "id": case_id,
                "answer_idx": record["answer_idx"],
            }
            continue

        first_case = seen[signature]
        pair = {
            "first_id": first_case["id"],
            "duplicate_id": case_id,
        }

        if record["answer_idx"] == first_case["answer_idx"]:
            duplicates.append(pair)
        else:
            conflicts.append(pair)

    return seen, duplicates, conflicts


test_unique, test_duplicates, test_conflicts = inspect_duplicates(
    test_records, "test"
)

print("\n测试集答案一致的额外重复记录数：", len(test_duplicates))
print("测试集答案冲突的额外记录数：", len(test_conflicts))
print("测试集不同题目数：", len(test_unique))