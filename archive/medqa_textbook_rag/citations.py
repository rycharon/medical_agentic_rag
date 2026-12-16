"""按旧教材块 ID 离线回查原文。"""

import argparse
import json

from .paths import TEXTBOOK_CHUNKS_DIR, resolve_source_file


def find_chunk(chunk_id):
    for version in ("c500_o80_v2", "c600_o80_v1"):
        if chunk_id.startswith(f"medqa_zh_all_books_{version}_"):
            chunks_file = TEXTBOOK_CHUNKS_DIR / f"chunks_{version}.jsonl"
            with chunks_file.open(encoding="utf-8") as file:
                for line in file:
                    record = json.loads(line)
                    if record["metadata"]["chunk_id"] == chunk_id:
                        return record
            break
    raise ValueError(f"找不到教材块：{chunk_id}")


def main():
    parser = argparse.ArgumentParser(description="按历史 chunk_id 回查教材原文")
    parser.add_argument("chunk_id")
    args = parser.parse_args()
    try:
        record = find_chunk(args.chunk_id)
        metadata = record["metadata"]
        path = resolve_source_file(metadata["source_file"])
        source = path.read_text(encoding="utf-8")
        start, end = metadata["start_index"], metadata["end_index"]
        if not 0 <= start < end <= len(source) or source[start:end] != record["text"]:
            raise ValueError(f"教材原文与分块内容不一致：{args.chunk_id}")
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f"{exc}\n")

    print(f"{args.chunk_id} | {path} | 字符 [{start}, {end})")
    print(source[start:end])


if __name__ == "__main__":
    main()
