from pathlib import Path

# ============================================================
# 一、找到教材文件
# ============================================================

# 当前脚本位于项目的 data 文件夹。
# parents[1] 取得项目根目录 medical_agentic_rag。
PROJECT_DIR = Path(__file__).resolve().parents[1]

# 拼接出教材汇总文件的完整路径。
TEXTBOOK_FILE = (
    PROJECT_DIR
    / "data_clean"
    / "data_clean"
    / "textbooks"
    / "zh_paragraph"
    / "all_books.txt"
)


# ============================================================
# 二、读取教材，观察文本结构
# ============================================================

# read_text() 将整个文件读取为一个字符串。
# encoding="utf-8" 指定文件编码，确保中文正常读取。
text = TEXTBOOK_FILE.read_text(encoding="utf-8")

# splitlines() 按换行符拆分字符串，返回一个列表。
# 列表中的每个元素对应原文的一行。
#
# 注意：一行不一定就是一个完整段落，
# 也不一定适合直接作为一个检索块。
lines = text.splitlines()

# 筛选出非空行，暂时只用于统计和预览。
#
# line.strip() 去掉两端空白后，如果仍有内容，就保留该行。
# 这里保留的是原来的 line，并没有修改它的正文。
nonempty_lines = [line for line in lines if line.strip()]

# 分别计算每个非空行的字符数，得到一个数字列表。
line_lengths = [len(line) for line in nonempty_lines]


# ============================================================
# 三、输出基础统计
# ============================================================

# len(text) 统计字符串中的字符数量，包括换行等字符。
# 字符数不是文件字节数，也不是模型的 token 数。
print("教材文件：", TEXTBOOK_FILE.name)
print("总字符数：", len(text))
print("总行数：", len(lines))
print("非空行数：", len(nonempty_lines))

# 先判断列表是否非空，再计算最大值和最小值。
# 避免文件为空时，max()、min() 因没有数据而报错。
if line_lengths:
    print("最短非空行字符数：", min(line_lengths))
    print("最长非空行字符数：", max(line_lengths))


# ============================================================
# 四、预览前五个非空行
# ============================================================

# [:5] 表示只取列表的前五个元素。
# enumerate(..., start=1) 为预览内容增加从 1 开始的序号。
for index, line in enumerate(nonempty_lines[:5], start=1):
    print(f"\n第 {index} 个非空行，字符数：{len(line)}")

    # [:200] 只显示前 200 个字符，避免终端输出过长。
    # 这里只截断显示，不修改内存中的原始文本。
    print(line[:200])
