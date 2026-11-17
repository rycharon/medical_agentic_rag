from pathlib import Path

# 从已安装的库中导入文本切分工具。
# RecursiveCharacterTextSplitter 可以按多种分隔符逐级拆分文本。
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ============================================================
# 一、读取教材，准备本次实验使用的文本
# ============================================================

# 当前脚本位于 data 文件夹，向上一级取得项目根目录。
PROJECT_DIR = Path(__file__).resolve().parents[1]

TEXTBOOK_FILE = (
    PROJECT_DIR
    / "data_clean"
    / "data_clean"
    / "textbooks"
    / "zh_paragraph"
    / "all_books.txt"
)

# 读取教材，得到一个完整的字符串。
text = TEXTBOOK_FILE.read_text(encoding="utf-8")

# [:10000] 取得字符串开头的 10,000 个字符。
# 本次用这段文本观察切分效果。
sample_text = text[:10000]


# ============================================================
# 二、创建切分器，设置切分规则
# ============================================================

# 这里创建一个“切分器对象”，可以理解为：
# 准备好一个工具，并为它设置工作参数。
splitter = RecursiveCharacterTextSplitter(
    # 每个文本块最多包含 600 个字符。
    chunk_size=600,
    # 尝试让相邻文本块保留一些重复内容，
    # 减少边界处上下文被完全切断的问题。
    #
    # 实际重叠受段落和句子长度影响，不保证每次恰好 80 个字符。
    chunk_overlap=80,
    # 按列表顺序尝试切分边界：
    # 先双换行，再单换行，再句号等标点。
    #
    # 最后的空字符串 "" 表示：
    # 如果前面的边界仍无法拆开过长文本，就按字符拆分。
    separators=[
        "\n\n",
        "\n",
        "。",
        "！",
        "？",
        "；",
        "，",
        "",
    ],
    # 使用 Python 的 len() 计算长度。
    # 因此这里的 600 和 80 都是字符数，不是 token 数。
    length_function=len,
    # 把切分使用的标点保留在前一段末尾。
    # 例如按句号切分时，句号仍跟随它前面的句子。
    keep_separator="end",
    add_start_index=True,
)


# ============================================================
# 三、执行切分，检查结果
# ============================================================

# 调用切分器的 split_text() 方法。
# 输入：一段字符串。
# 输出：一个列表，列表里的每个元素都是一个文本块字符串。
chunks = splitter.split_text(sample_text)

print("实验文本字符数：", len(sample_text))
print("切分后的块数：", len(chunks))

# 逐个计算文本块的长度。
chunk_lengths = [len(chunk) for chunk in chunks]

print("各块字符数：", chunk_lengths)


# ============================================================
# 四、查看前两个文本块
# ============================================================

# chunks[:2] 只取前两个文本块。
# enumerate() 同时提供从 1 开始的显示编号。
for index, chunk in enumerate(chunks[:2], start=1):
    print(f"\n第 {index} 个文本块，字符数：{len(chunk)}")
    print(chunk)

# ============================================================
# 五、为文本块添加来源和位置
# ============================================================

# 前面 split_text() 返回的是“字符串列表”。
#
# create_documents() 使用相同规则切分，
# 但返回的是 Document 对象列表。
#
# 每个 Document 主要有两个部分：
# page_content：文本块的正文
# metadata：来源、位置等附加信息，是一个字典
documents = splitter.create_documents(
    # 这个方法接收文本列表。
    # 当前只有一段实验文本，所以用 [] 将它放进列表。
    texts=[sample_text],
    # 每份输入文本对应一份元数据。
    # 切分后的块会继承这些来源信息。
    metadatas=[
        {
            "dataset": "MedQA",
            # 这是教材汇总文件的标识，不代表某本书的书名。
            "source_id": "medqa_zh_all_books",
            # 记录相对于项目根目录的路径。
            # relative_to() 去掉前面的项目绝对路径。
            # as_posix() 将路径分隔符统一显示成 /。
            "source_file": (TEXTBOOK_FILE.relative_to(PROJECT_DIR).as_posix()),
        }
    ],
)

for index, document in enumerate(documents, start=1):

    # 取得这个块在输入文本中的起始位置。
    # start_index 由 add_start_index=True 自动添加。
    start = document.metadata["start_index"]

    # 如果工具没有找到原文位置，会返回负数。
    # 此时停止检查，避免保存错误的位置。
    if start < 0:
        raise ValueError(f"第 {index} 个块无法定位原文")

    # 字符区间采用 Python 的切片规则：
    # 包含 start 指向的字符，不包含 end 指向的字符。
    end = start + len(document.page_content)

    # 为文本块增加编号。
    # c600_o80_v1 表示当前切分方案的版本：
    # 块长 600、重叠目标 80、版本 1。
    document.metadata["chunk_id"] = f"medqa_zh_all_books_c600_o80_v1_{index:06d}"

    document.metadata["end_index"] = end
    document.metadata["char_count"] = len(document.page_content)

    # 根据保存的位置回到原文取出相应内容。
    # 两者应该完全相同，才能准确追溯来源。
    if sample_text[start:end] != document.page_content:
        raise ValueError(f"第 {index} 个块与原文位置不匹配")


# ============================================================
# 六、查看前两个块的元数据
# ============================================================

for document in documents[:2]:
    print("\n文本块元数据：")
    print(document.metadata)

    print("正文前 80 个字符：")
    print(document.page_content[:80])
