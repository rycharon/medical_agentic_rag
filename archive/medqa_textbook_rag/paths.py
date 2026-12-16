"""MedQA 归档的数据路径与旧教材来源映射。"""

from pathlib import Path

ARCHIVE_DIR = Path(__file__).resolve().parent
RAW_DIR = ARCHIVE_DIR / "data_clean" / "data_clean"
QUESTIONS_DIR = RAW_DIR / "questions" / "Mainland"
TEXTBOOK_DIR = RAW_DIR / "textbooks" / "zh_paragraph"
TEXTBOOK_FILE = TEXTBOOK_DIR / "all_books.txt"
PROCESSED_DIR = ARCHIVE_DIR / "data" / "processed"
MEDQA_DIR = PROCESSED_DIR / "medqa"
TEXTBOOK_CHUNKS_DIR = PROCESSED_DIR / "textbooks"
CHUNKS_FILE = TEXTBOOK_CHUNKS_DIR / "chunks_c500_o80_v2_filtered.jsonl"


def resolve_source_file(source_file: str) -> Path:
    """把旧索引记录的仓库相对路径映射到归档中的原始教材。"""
    relative_path = Path(source_file.replace("\\", "/"))
    if relative_path.anchor:
        raise ValueError(f"无效的教材来源路径：{source_file}")
    source_path = (ARCHIVE_DIR / relative_path).resolve()
    if not source_path.is_relative_to(TEXTBOOK_DIR):
        raise ValueError(f"无效的教材来源路径：{source_file}")
    return source_path
