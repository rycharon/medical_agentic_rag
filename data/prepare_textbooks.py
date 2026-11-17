import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

# ============================================================
# 一、设置路径与切分参数
# ============================================================

# 当前脚本在 data 文件夹，parents[1] 是项目根目录。
PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_DIR
    / "data_clean"
    / "data_clean"
    / "textbooks"
    / "zh_paragraph"
    / "all_books.txt"
)

# 教材处理结果单独保存在 textbooks 文件夹。
OUTPUT_DIR = PROJECT_DIR / "data/processed/textbooks"

# 将参数集中放在这里，方便以后修改和比较。
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80

# 记录当前切分方案的版本。
# 后续修改原始文本或切分规则时，应同步更新版本。
SPLIT_VERSION = "c500_o80_v2"

# 这是汇总教材文件的标识，不代表一本具体教材的书名。
SOURCE_ID = "medqa_zh_all_books"


def main():
    # ========================================================
    # 二、读取完整教材
    # ========================================================

    text = INPUT_FILE.read_text(encoding="utf-8")

    # 转换成相对于项目根目录的路径，方便记录来源。
    source_file = INPUT_FILE.relative_to(PROJECT_DIR).as_posix()

    # ========================================================
    # 三、创建切分器，并执行全量切分
    # ========================================================

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # 依次尝试段落、换行、标点，最后按字符拆分。
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", ""],
        # 用字符数计算长度，而不是 token 数。
        length_function=len,
        # 将标点保留在前一段的末尾。
        keep_separator="end",
        # 自动记录各块在输入文本中的起始字符位置。
        add_start_index=True,
    )

    # 这次使用完整的 text，而不是前 10,000 个字符。
    # 返回的每个 Document 都有正文和 metadata。
    documents = splitter.create_documents(
        texts=[text],
        metadatas=[
            {
                "dataset": "MedQA",
                "source_id": SOURCE_ID,
                "source_file": source_file,
                "split_version": SPLIT_VERSION,
            }
        ],
    )

    # ========================================================
    # 四、补充元数据，并检查原文位置
    # ========================================================

    # 保存每个块的长度，后面计算最短、最长块。
    chunk_lengths = []

    # 用集合登记已经出现过的完整文本，识别额外重复。
    seen_texts = set()

    short_count = 0
    duplicate_count = 0

    for index, document in enumerate(documents, start=1):
        content = document.page_content
        char_count = len(content)

        start = document.metadata["start_index"]
        end = start + char_count

        # 检查位置是否合法，并验证是否可以从原文取回相同内容。
        # 任意一个块定位失败，就停止程序，不进入后面的写文件步骤。
        if start < 0 or text[start:end] != content:
            raise ValueError(f"第 {index} 个块无法准确定位原文")

        # 检查块长是否符合我们设置的上限。
        if char_count > CHUNK_SIZE:
            raise ValueError(f"第 {index} 个块超过长度上限")

        # 添加块编号、结束位置和字符数。
        document.metadata["chunk_id"] = f"{SOURCE_ID}_{SPLIT_VERSION}_{index:06d}"
        document.metadata["end_index"] = end
        document.metadata["char_count"] = char_count

        # 短文本只是待观察的候选，不直接判定为无用数据。
        # 例如，短文本可能是标题，也可能是图表提取的噪声。
        is_short = char_count < 100
        document.metadata["is_short_chunk"] = is_short

        if is_short:
            short_count += 1

        # 判断完整文本此前是否出现过。
        # 仅对后续重复出现的块标记 True，第一次出现标记 False。
        is_duplicate = content in seen_texts
        document.metadata["is_duplicate_text"] = is_duplicate

        if is_duplicate:
            duplicate_count += 1

        # 将本块文本登记到集合中。
        seen_texts.add(content)
        chunk_lengths.append(char_count)

    # ========================================================
    # 五、保存分块文件
    # ========================================================

    # 所有块检查通过后，创建输出目录并保存。
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    chunks_file = OUTPUT_DIR / f"chunks_{SPLIT_VERSION}.jsonl"

    # "w" 模式会创建文件；同名派生文件已存在时会覆盖。
    with chunks_file.open("w", encoding="utf-8") as file:
        for document in documents:

            # 每行保存两部分：
            # text：后续用于向量化和 BM25 检索的正文。
            # metadata：编号、来源、位置及质量检查标记。
            record = {
                "text": document.page_content,
                "metadata": document.metadata,
            }

            # dumps 会处理正文中的换行符，
            # 保证一条记录仍然只占 JSONL 文件的一行。
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ========================================================
    # 六、保存本次处理的统计信息
    # ========================================================

    summary = {
        "source_file": source_file,
        "source_char_count": len(text),
        "split_version": SPLIT_VERSION,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "chunk_count": len(documents),
        # 如果列表为空，使用 0，避免 min/max 对空列表报错。
        "min_chunk_chars": min(chunk_lengths) if chunk_lengths else 0,
        "max_chunk_chars": max(chunk_lengths) if chunk_lengths else 0,
        "short_chunk_count": short_count,
        "duplicate_extra_count": duplicate_count,
    }

    summary_file = OUTPUT_DIR / f"summary_{SPLIT_VERSION}.json"

    with summary_file.open("w", encoding="utf-8") as file:
        # json.dump() 直接向文件写入 Python 对象。
        # indent=2 使用缩进，方便我们阅读统计文件。
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("文本块总数：", len(documents))
    print("不足 100 字符的块数：", short_count)
    print("额外重复文本数：", duplicate_count)
    print("分块文件：", chunks_file)
    print("统计文件：", summary_file)


# 直接运行当前脚本时，执行 main()。
if __name__ == "__main__":
    main()
