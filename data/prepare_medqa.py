# json 是 Python 自带的模块。
# 我们用它完成两个方向的转换：
# 1. json.loads()：JSON 字符串 → Python 字典等对象
# 2. json.dumps()：Python 字典等对象 → JSON 字符串
import json

# Path 用来表示和操作文件路径，例如拼接路径、打开文件、创建文件夹。
from pathlib import Path

# ============================================================
# 一、设置输入路径、输出路径和人工复核名单
# ============================================================

# __file__ 表示当前脚本文件的路径。
#
# 当前脚本的位置是：
# D:\桌面\agent\medical_agentic_rag\data\prepare_medqa.py
#
# resolve()：将路径转换成绝对路径。
# parents[0]：脚本所在的 data 文件夹。
# parents[1]：data 的上一级，也就是项目根目录 medical_agentic_rag。
#
# 这样写之后，无论终端当前在哪个目录，
# 程序都可以根据脚本的位置找到项目数据。
PROJECT_DIR = Path(__file__).resolve().parents[1]

# 对于 Path 对象，/ 表示“拼接路径”。
# 这里拼接出原始题库所在的文件夹。
#
# 这个文件夹里应该有：
# dev.jsonl：原始开发集
# test.jsonl：原始测试集
INPUT_DIR = PROJECT_DIR / "data_clean/data_clean/questions/Mainland"

# 清洗结果保存到新的文件夹。
# 后续的 save_jsonl() 会向这里写文件。
OUTPUT_DIR = PROJECT_DIR / "data/processed/medqa"

# 大写变量名是一种约定，表示这些值作为程序配置使用。
#
# REVIEW_IDS 是一个集合（set），保存暂时需要排除的题目 ID。
# 之前检查发现，开发集第一道题疑似不完整，因此先放入复核名单。
#
# “待复核”不表示已经确定题目错误。
# 后续如果确认题目可用，可以调整这份名单。
REVIEW_IDS = {"medqa_mainland_dev_000001"}


# ============================================================
# 二、根据“题干 + 选项”生成题目签名
# ============================================================


def make_signature(record):
    """
    接收一条题目记录，返回用于判断重复的字符串。

    参数：
        record：一条题目数据，是一个 Python 字典。

    返回：
        由题干和选项生成的 JSON 字符串。

    为什么只使用题干和选项？
        题干和选项完全相同，才属于我们当前定义的重复候选。

    为什么不把标准答案放进去？
        这样才能发现：
        “题目相同，但是标准答案不同”的冲突情况。
    """

    # 先创建一个只包含 question 和 options 的字典。
    # 再将这个字典转换成字符串，作为另一张字典的键。
    #
    # ensure_ascii=False：
    #     让中文保持可读形式，不转换成 \uXXXX。
    #
    # sort_keys=True：
    #     按固定顺序排列字典的键。
    #     避免因为字段排列顺序不同，生成不同的字符串。
    return json.dumps(
        {
            "question": record["question"],
            "options": record["options"],
        },
        ensure_ascii=False,
        sort_keys=True,
    )


# ============================================================
# 三、读取一个集合，检查内部重复并保留首次出现的记录
# ============================================================


def load_unique_questions(split):
    """
    读取指定集合，生成题目 ID，并检查集合内部重复。

    参数：
        split：集合名称，例如 "dev" 或 "test"。

    返回两个对象：
        unique：去重后保留的题目字典。
        excluded：被排除记录的处理日志列表。
    """

    # unique 是一个字典，结构大致为：
    #
    # {
    #     "题目签名1": 完整题目记录1,
    #     "题目签名2": 完整题目记录2,
    # }
    #
    # 字典的键不会重复，因此适合用来登记已经出现过的题目。
    unique = {}

    # excluded 是一个列表。
    # 列表里的每个元素都是一条处理日志，记录排除了哪条数据及原因。
    excluded = []

    # f"{split}.jsonl" 是格式化字符串。
    # 当 split 是 "dev" 时，结果是 "dev.jsonl"。
    #
    # open() 打开文件；没有指定模式时，默认以读取模式打开。
    # encoding="utf-8" 指定中文文件的编码。
    #
    # with 语句会在代码块结束时自动关闭文件。
    with (INPUT_DIR / f"{split}.jsonl").open(encoding="utf-8") as file:

        # JSONL 文件每行保存一个 JSON 对象，因此逐行处理。
        #
        # enumerate() 在遍历每一行时，同时提供行号。
        # start=1 表示行号从 1 开始。
        #
        # row_number：原始文件行号
        # line：这一行的文本内容
        for row_number, line in enumerate(file, start=1):

            # strip() 去掉字符串两端的空白字符。
            # 如果这一行是空行，continue 会跳过本轮循环。
            if not line.strip():
                continue

            # 将这一行 JSON 文本解析成 Python 字典。
            record = json.loads(line)

            # 给记录增加 id 字段。
            #
            # split 用来区分开发集和测试集。
            # row_number:06d 表示将整数补齐为六位：
            # 1 → 000001，42 → 000042。
            #
            # ID 使用原始文件行号生成。
            # 清洗后继续保留这个 ID，便于追溯原始数据。
            record["id"] = f"medqa_mainland_{split}_{row_number:06d}"

            # 调用前面定义的函数，生成本题的签名。
            signature = make_signature(record)

            # 如果签名已经登记，说明此前出现过相同题干和选项。
            if signature in unique:

                # 取出第一次出现的题目记录。
                first = unique[signature]

                # 相同题目却标了不同答案，需要停止处理并复核。
                #
                # raise ValueError(...) 会抛出异常，
                # 程序不会继续执行后面的导出步骤。
                if first["answer_idx"] != record["answer_idx"]:
                    raise ValueError(f"重复题答案冲突：{record['id']}")

                # 如果答案一致，保留第一次出现的记录，
                # 将当前重复记录的信息加入排除日志。
                #
                # append() 表示向列表末尾添加一个元素。
                excluded.append(
                    {
                        "id": record["id"],
                        "reason": "duplicate_within_split",
                        "first_id": first["id"],
                    }
                )

            else:
                # 首次出现的题目，登记到 unique 中。
                # 这里保存完整记录，包括题干、选项、答案和 ID。
                unique[signature] = record

    # 返回两个结果。
    # 调用处可以用两个变量分别接收。
    return unique, excluded


# ============================================================
# 四、将记录保存为 JSONL 文件
# ============================================================


def save_jsonl(path, records):
    """
    将多条记录逐行保存为 JSONL 文件。

    参数：
        path：输出文件路径，是一个 Path 对象。
        records：可以逐条遍历的记录，每条记录都是字典。
    """

    # "w" 表示写入模式：
    # 文件不存在时创建；文件已存在时覆盖。
    #
    # main() 只会向 OUTPUT_DIR 中的派生文件写入。
    with path.open("w", encoding="utf-8") as file:

        for record in records:
            # 将一条字典转换为一行 JSON 字符串。
            #
            # "\n" 是换行符，保证每条记录独占一行。
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


# ============================================================
# 五、组织完整的数据准备流程
# ============================================================


def main():

    # 分别读取开发集和测试集，完成各自内部的去重。
    #
    # load_unique_questions() 返回两个结果：
    # 第一个赋给 dev/test，第二个赋给对应的 excluded 变量。
    dev, dev_excluded = load_unique_questions("dev")
    test, test_excluded = load_unique_questions("test")

    # 此时 dev 和 test 都是：
    # “题目签名 → 完整题目记录”的字典。
    #
    # 遍历字典时，默认取得它的键，也就是题目签名。
    #
    # list(dev) 先复制出一份键列表。
    # 后面删除 dev 中的记录时，不会改变正在遍历的列表。
    for signature in list(dev):

        # 根据签名取出开发集中的完整题目。
        record = dev[signature]

        # 如果这个签名也在 test 中，
        # 说明开发集和测试集存在同一道题。
        if signature in test:

            # 跨集合重复也需要检查标准答案是否一致。
            if record["answer_idx"] != test[signature]["answer_idx"]:
                raise ValueError(f"跨集合答案冲突：{record['id']}")

            # 记录排除原因，以及对应的测试集题目 ID。
            dev_excluded.append(
                {
                    "id": record["id"],
                    "reason": "overlap_with_test",
                    "test_id": test[signature]["id"],
                }
            )

            # del 删除字典中指定键对应的条目。
            #
            # 我们从开发集排除这道题，
            # 测试集中对应的题目继续保留。
            del dev[signature]

        # elif 表示：前面的 if 不成立时，再检查这个条件。
        #
        # 如果本题不属于跨集合重复，但在人工复核名单中，
        # 就以“待人工复核”为原因暂时排除。
        elif record["id"] in REVIEW_IDS:

            dev_excluded.append(
                {
                    "id": record["id"],
                    "reason": "pending_manual_review",
                }
            )

            del dev[signature]

    # 创建输出文件夹。
    #
    # parents=True：
    #     如果中间的 processed 等文件夹不存在，也一并创建。
    #
    # exist_ok=True：
    #     如果文件夹已经存在，不因此报错。
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # dev.values() 取得字典中所有“值”，也就是完整题目记录。
    # 题目签名只是内部查重工具，不需要作为字典键写入输出文件。
    save_jsonl(
        OUTPUT_DIR / "dev.jsonl",
        dev.values(),
    )

    save_jsonl(
        OUTPUT_DIR / "test.jsonl",
        test.values(),
    )

    # 两个列表使用 +，会生成一个拼接后的列表。
    # 将开发集和测试集的排除日志合并保存。
    save_jsonl(
        OUTPUT_DIR / "excluded.jsonl",
        dev_excluded + test_excluded,
    )

    # len() 用来计算字典条目数或列表元素数。
    print("清洗后开发集题目数：", len(dev))
    print("清洗后测试集题目数：", len(test))
    print(
        "排除记录数：",
        len(dev_excluded) + len(test_excluded),
    )
    print("输出目录：", OUTPUT_DIR)


if __name__ == "__main__":
    main()
