import json
from pathlib import Path

# ============================================================
# 一、设置输入与输出文件
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data/processed/textbooks"

# 输入：上一步生成的完整分块文件。
INPUT_FILE = DATA_DIR / "chunks_c500_o80_v2.jsonl"

# 输出：保留的文本块和排除记录。
# 使用新的文件名，保留上一步的完整分块结果。
KEPT_FILE = DATA_DIR / "chunks_c500_o80_v2_filtered.jsonl"
EXCLUDED_FILE = DATA_DIR / "chunks_c500_o80_v2_excluded.jsonl"


# ============================================================
# 二、定义筛选规则
# ============================================================


def has_letter_or_number(text):
    """
    判断文本中是否至少包含一个字母或数字。

    Python 的 isalnum() 支持 Unicode 字符：
    汉字、英文字母、数字等通常返回 True；
    空格、换行和普通标点返回 False。

    注意：
        返回 True 只表示通过这一项基础检查，
        不代表文本内容完整、准确或没有 OCR 错误。
    """

    # for char in text：逐个取出字符串中的字符。
    #
    # char.isalnum()：检查当前字符是否属于字母或数字。
    #
    # any()：只要其中有一个结果为 True，就返回 True。
    # 如果没有任何字符符合条件，就返回 False。
    return any(char.isalnum() for char in text)


# ============================================================
# 三、定义保存 JSONL 的工具函数
# ============================================================


def save_jsonl(path, records):
    """每条记录保存为一行 JSON。"""

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


# ============================================================
# 四、读取、筛选并保存
# ============================================================


def main():
    # 每行解析为一个字典。
    # 每条记录仍然包含 text 和 metadata 两部分。
    with INPUT_FILE.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    kept_records = []
    excluded_records = []

    for record in records:
        content = record["text"]

        if has_letter_or_number(content):
            # 通过基础检查，完整保留原记录。
            #
            # 不重新生成 chunk_id，也不修改正文和字符位置。
            # 这样筛选后仍能追溯到原始分块及教材。
            kept_records.append(record)

        else:
            # 排除记录也保留正文和元数据，
            # 并额外写明原因，方便后续检查或恢复。
            excluded_records.append(
                {
                    "reason": "no_letter_or_number",
                    "text": content,
                    "metadata": record["metadata"],
                }
            )

    save_jsonl(KEPT_FILE, kept_records)
    save_jsonl(EXCLUDED_FILE, excluded_records)

    print("输入文本块数：", len(records))
    print("保留文本块数：", len(kept_records))
    print("排除文本块数：", len(excluded_records))

    # 预览前三条排除记录，检查规则是否符合预期。
    for record in excluded_records[:3]:
        print("\n排除记录：")
        print("ID：", record["metadata"]["chunk_id"])

        # repr() 会把换行显示为 \n，方便看清短文本的实际内容。
        print("正文：", repr(record["text"]))
        print("原因：", record["reason"])


if __name__ == "__main__":
    main()
