"""将 CMedTEB 检索语料、查询和标注转换为本项目的数据格式。"""

import argparse
from bisect import bisect_left
import hashlib
import json
import random
import re
import sys
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from rag_modules.reranker import DEFAULT_TITLE_MAX_CHARS, extract_doc_title
CMEDTEB_DIR = PROJECT_DIR / "data" / "cmedteb"
SOURCE_URL = "https://huggingface.co/datasets/PhilipGAQ/CMedTEB"
CORPUS = "corpus.jsonl"
QUERIES = "test_queries.jsonl"
QRELS = "test_qrels.jsonl"
CHUNK_TOKENS = 448
OVERLAP_TOKENS = 64
MAX_TEXT_BYTES = 16_384
BATCH_SIZE = 256
SPLIT_SEED = 42
DEV_SIZE = 100
SEPARATORS = (
    re.compile(r"\n\n+"),
    re.compile(r"\n"),
    re.compile(r"[。！？!?]+"),
    re.compile(r"[；;：:，,]+"),
    re.compile(r"\s+"),
)


def read_jsonl(path, digest):
    with path.open("rb") as file:
        for line_number, line in enumerate(file, start=1):
            digest.update(line)
            location = f"{path.name}:{line_number}"
            try:
                record = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"{location} 无法解析 UTF-8 JSON：{exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{location} 缺少 JSON 对象")
            yield location, record


def normalize_id(value, field, location):
    if type(value) is int or (isinstance(value, str) and value.strip()):
        return str(value)
    raise ValueError(f"{location} 无效的 {field}={value!r}")


def normalize_text_records(path, digest, ids, id_field, text_field):
    for location, row in read_jsonl(path, digest):
        record_id = normalize_id(row.get("id"), "id", location)
        if record_id in ids:
            raise ValueError(f"{location} 重复的 {id_field}={record_id!r}")
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{location} {id_field}={record_id!r} 正文为空或类型无效")
        ids.add(record_id)
        extra = {
            key: value
            for key, value in row.items()
            if key not in {"id", "text", id_field, text_field}
        }
        yield {id_field: record_id, text_field: text, **extra}


def write_line(file, record):
    file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _span_token_count(starts, left, right):
    return bisect_left(starts, right) - bisect_left(starts, left)


def _split_by_tokens(starts, start, end, window):
    t_start = bisect_left(starts, start)
    t_end = bisect_left(starts, end)
    spans = []
    cur = t_start
    while cur < t_end:
        nxt = min(cur + window, t_end)
        c_left = start if cur == t_start else starts[cur]
        c_right = end if nxt == t_end else starts[nxt]
        if c_right > c_left:
            spans.append((c_left, c_right))
        cur = nxt
    return spans or [(start, end)]


def _split_atomic_spans(text, start, end, starts, max_tokens, window, level=0):
    """按段落/换行/句末/分句标点递归拆分为原子语义区间，兼顾完整句子与句级重叠。"""
    if start >= end:
        return []
    limit = max_tokens if level < 3 else window
    if _span_token_count(starts, start, end) <= limit:
        return [(start, end)]
    if level >= len(SEPARATORS):
        return _split_by_tokens(starts, start, end, window)

    pattern = SEPARATORS[level]
    pieces = []
    cur = start
    for match in pattern.finditer(text, start, end):
        pos = match.end()
        if pos > cur:
            pieces.append((cur, pos))
            cur = pos
    if cur < end:
        pieces.append((cur, end))

    if len(pieces) <= 1:
        # 若段落/行仍超过 window，继续降级拆分；若不超过 window 但超过 max_tokens，也降级到句末标点
        return _split_atomic_spans(text, start, end, starts, max_tokens, window, level + 1)

    atoms = []
    for p_start, p_end in pieces:
        atoms.extend(_split_atomic_spans(text, p_start, p_end, starts, max_tokens, window, level + 1))
    return atoms


def chunk_spans(text, offsets, window):
    """基于递归语义边界切片并合并为不超过 window token 的块，保留约 OVERLAP_TOKENS 重叠。"""
    starts = [pair[0] for pair in offsets]
    atom_limit = min(window, max(OVERLAP_TOKENS, window // 3))
    atoms = _split_atomic_spans(text, 0, len(text), starts, atom_limit, window)
    if not atoms:
        return

    idx = 0
    total = len(atoms)
    while idx < total:
        block_start = atoms[idx][0]
        end_idx = idx + 1
        while end_idx < total and _span_token_count(starts, block_start, atoms[end_idx][1]) <= window:
            end_idx += 1

        block_end = atoms[end_idx - 1][1]
        yield block_start, block_end
        if end_idx == total:
            return

        # 尽量按完整句子回退，使相邻块保留约 OVERLAP_TOKENS 重叠并严格向前推进
        next_idx = end_idx
        while (
            next_idx > idx + 1
            and _span_token_count(starts, atoms[next_idx - 1][0], block_end) <= OVERLAP_TOKENS
        ):
            next_idx -= 1
        if next_idx == end_idx and end_idx - 1 > idx:
            if _span_token_count(starts, atoms[end_idx - 1][0], block_end) <= window // 2:
                next_idx = end_idx - 1
        idx = max(next_idx, idx + 1)


def checked_span(text, start, end, token_count, tokenizer, *, prefix=""):
    """复核最终检索文本长度，必要时继续切小并保留对应的原文区间。"""
    retrieval_text = f"{prefix}{text[start:end]}" if prefix else text[start:end]
    size_bytes = len(retrieval_text.encode("utf-8"))
    if start < end and token_count <= tokenizer.model_max_length and size_bytes <= MAX_TEXT_BYTES:
        yield start, end, retrieval_text, token_count, size_bytes
        return

    if end - start < 2:
        raise ValueError(f"字符区间 [{start}, {end}) 无法生成有效的检索单元")

    # 截断后的单词可能被拆成不同数量的 token。直接对新区间拼接前缀重新编码。
    middle = (start + end) // 2
    for index, (left, right) in enumerate(((start, middle), (middle, end))):
        sub_prefix = prefix if index == 0 or prefix else ""
        candidate = f"{sub_prefix}{text[left:right]}" if sub_prefix else text[left:right]
        count = len(tokenizer.encode(candidate, truncation=False, verbose=False))
        yield from checked_span(text, left, right, count, tokenizer, prefix=sub_prefix)


def write_corpus(records, output_dir, tokenizer, stats):
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    base_window = min(CHUNK_TOKENS, tokenizer.model_max_length - special_tokens)
    if base_window <= OVERLAP_TOKENS:
        raise ValueError("tokenizer 的可用正文长度必须大于目标重叠长度")

    with (
        (output_dir / "documents.jsonl").open("w", encoding="utf-8", newline="\n") as documents,
        (output_dir / "retrieval_units.jsonl").open("w", encoding="utf-8", newline="\n") as units,
    ):
        while batch := list(islice(records, BATCH_SIZE)):
            encoded = tokenizer(
                [record["text"] for record in batch],
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
                verbose=False,
            )
            for record, offsets in zip(batch, encoded["offset_mapping"], strict=True):
                doc_id, text = record["doc_id"], record["text"]
                write_line(documents, record)
                title = extract_doc_title(text, max_chars=DEFAULT_TITLE_MAX_CHARS)
                title_prefix = f"{title}\n" if title else ""
                full_count = len(offsets) + special_tokens

                if full_count <= tokenizer.model_max_length:
                    spans = [(0, len(text))]
                    prefixes = [""]
                    token_counts = [full_count]
                else:
                    title_tokens = (
                        len(tokenizer.encode(title_prefix, add_special_tokens=False))
                        if title_prefix
                        else 0
                    )
                    window = base_window - title_tokens
                    if window <= OVERLAP_TOKENS:
                        title_prefix = ""
                        window = base_window
                    spans = list(chunk_spans(text, offsets, window))
                    prefixes = ["" if idx == 0 else title_prefix for idx in range(len(spans))]
                    chunks = [
                        f"{prefix}{text[start:end]}" if prefix else text[start:end]
                        for (start, end), prefix in zip(spans, prefixes, strict=True)
                    ]
                    inputs = tokenizer(chunks, truncation=False, verbose=False)["input_ids"]
                    token_counts = [len(tokens) for tokens in inputs]

                chunk_count = 0
                for (start, end), prefix, count in zip(spans, prefixes, token_counts, strict=True):
                    try:
                        for left, right, retrieval_text, tokens, size_bytes in checked_span(
                            text, start, end, count, tokenizer, prefix=prefix
                        ):
                            injected = bool(prefix)
                            write_line(units, {
                                "chunk_id": f"{doc_id}:{chunk_count}",
                                "doc_id": doc_id,
                                "title": title,
                                "text": text[left:right],
                                "retrieval_text": retrieval_text,
                                "start_index": left,
                                "end_index": right,
                                "token_count": tokens,
                                "text_bytes": size_bytes,
                            })
                            chunk_count += 1
                            stats["title_injected_units"] += int(injected)
                            stats["max_token_count"] = max(stats["max_token_count"], tokens)
                            stats["max_text_bytes"] = max(stats["max_text_bytes"], size_bytes)
                    except ValueError as exc:
                        raise ValueError(f"doc_id={doc_id!r} {exc}") from exc
                stats["documents"] += 1
                stats["split_documents"] += int(chunk_count > 1)
                stats["retrieval_units"] += chunk_count

            if stats["documents"] // 50_000 != (stats["documents"] - len(batch)) // 50_000:
                print(f"已处理 {stats['documents']:,} 篇文档", flush=True)

    if not stats["documents"]:
        raise ValueError(f"{CORPUS} 没有可用文档")


def write_qrels(path, digest, output_dir, query_ids, doc_ids):
    grades = {}
    positive_queries = set()
    positive_count = 0
    with (output_dir / "qrels.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for location, row in read_jsonl(path, digest):
            query_id = normalize_id(row.get("qid"), "qid", location)
            doc_id = normalize_id(row.get("docid"), "docid", location)
            relevance = row.get("relevance")
            label = f"{location} query_id={query_id!r} doc_id={doc_id!r}"
            if query_id not in query_ids or doc_id not in doc_ids:
                raise ValueError(f"{label} 无法回查查询或文档")
            if type(relevance) is not int or relevance < 0:
                raise ValueError(f"{label} 无效的 relevance={relevance!r}")
            pair = (query_id, doc_id)
            if pair in grades:
                problem = "重复标注" if grades[pair] == relevance else "冲突标注"
                raise ValueError(f"{label} {problem}，原值 {grades[pair]}，当前值 {relevance}")
            grades[pair] = relevance
            if relevance > 0:
                positive_queries.add(query_id)
                positive_count += 1
            write_line(file, {"query_id": query_id, "doc_id": doc_id, "relevance": relevance})

    if missing := sorted(query_ids - positive_queries):
        raise ValueError(f"以下查询没有正相关文档：{', '.join(missing)}")
    return len(grades), positive_count


def write_splits(output_dir, query_ids):
    if len(query_ids) <= DEV_SIZE:
        raise ValueError(f"{QUERIES} 仅有 {len(query_ids)} 条查询，无法划分开发集和验收集")
    ids = sorted(query_ids)
    random.Random(SPLIT_SEED).shuffle(ids)
    write_json(output_dir / "splits.json", {
        "seed": SPLIT_SEED,
        "method": "sort query_id as strings, then shuffle with Python random.Random",
        "dev": ids[:DEV_SIZE],
        "holdout": ids[DEV_SIZE:],
    })


def prepare(raw_dir, output_dir, tokenizer, model_name, model_revision, tokenizer_versions):
    doc_ids, query_ids = set(), set()
    digests = {name: hashlib.sha256() for name in (CORPUS, QUERIES, QRELS)}
    records = normalize_text_records(raw_dir / CORPUS, digests[CORPUS], doc_ids, "doc_id", "text")
    stats = Counter()
    write_corpus(records, output_dir, tokenizer, stats)

    records = normalize_text_records(
        raw_dir / QUERIES, digests[QUERIES], query_ids, "query_id", "question"
    )
    with (output_dir / "queries.jsonl").open("w", encoding="utf-8", newline="\n") as queries:
        for record in records:
            write_line(queries, record)
    write_splits(output_dir, query_ids)
    qrels_count, positive_count = write_qrels(
        raw_dir / QRELS, digests[QRELS], output_dir, query_ids, doc_ids
    )

    write_json(output_dir / "manifest.json", {
        "source_url": SOURCE_URL,
        "raw_files": {
            name: {"sha256": digests[name].hexdigest(), "rows": rows}
            for name, rows in ((CORPUS, len(doc_ids)), (QUERIES, len(query_ids)), (QRELS, qrels_count))
        },
        "counts": {
            "documents": len(doc_ids),
            "retrieval_units": stats["retrieval_units"],
            "split_documents": stats["split_documents"],
            "queries": len(query_ids),
            "qrels": qrels_count,
            "positive_qrels": positive_count,
            "dev": DEV_SIZE,
            "holdout": len(query_ids) - DEV_SIZE,
        },
        "tokenizer": {
            "model": model_name,
            "model_revision": model_revision,
            "class": type(tokenizer).__name__,
            **tokenizer_versions,
        },
        "chunking": {
            "strategy": "recursive_semantic_tokens",
            "target_body_tokens": CHUNK_TOKENS,
            "target_overlap_tokens": OVERLAP_TOKENS,
            "special_tokens": tokenizer.num_special_tokens_to_add(pair=False),
            "max_input_tokens": tokenizer.model_max_length,
            "max_utf8_bytes": MAX_TEXT_BYTES,
            "max_observed_input_tokens": stats["max_token_count"],
            "max_observed_utf8_bytes": stats["max_text_bytes"],
            "title_injection_max_chars": DEFAULT_TITLE_MAX_CHARS,
            "title_injected_units": stats["title_injected_units"],
            "character_offsets": "zero-based Python str indices, start inclusive, end exclusive",
        },
    })
    return stats["documents"], stats["retrieval_units"], len(query_ids), qrels_count


def publish(staged, output_dir):
    """整目录发布已校验的文件，保留旧产物直到新版就位。"""
    previous = staged.with_name("previous")
    if output_dir.exists():
        filenames = {path.name for path in staged.iterdir()}
        if not output_dir.is_dir() or any(
            path.name not in filenames or not path.is_file() for path in output_dir.iterdir()
        ):
            raise ValueError(f"输出目录包含其他文件：{output_dir}，请指定独立的 --output-dir")
        output_dir.rename(previous)
    try:
        staged.rename(output_dir)
    except OSError:
        if previous.exists() and not output_dir.exists():
            previous.rename(output_dir)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=CMEDTEB_DIR / "raw" / "retrieval")
    parser.add_argument("--output-dir", type=Path, default=CMEDTEB_DIR / "prepared")
    args = parser.parse_args()
    raw_dir, output_dir = args.raw_dir.resolve(), args.output_dir.resolve()
    if raw_dir.is_relative_to(output_dir) or output_dir.is_relative_to(raw_dir):
        parser.error("原始输入与准备产物须位于独立目录")

    # 支持从任何工作目录直接运行 data/prepare_cmedteb.py。
    if not __package__:
        sys.path.insert(0, str(PROJECT_DIR))
    from config import settings
    from huggingface_hub import snapshot_download
    from tokenizers import __version__ as tokenizers_version
    from transformers import AutoTokenizer, __version__ as transformers_version

    try:
        for filename in (CORPUS, QUERIES, QRELS):
            if not (raw_dir / filename).is_file():
                raise FileNotFoundError(f"找不到原始数据：{raw_dir / filename}")
        model_name = settings.embedding_model_name
        snapshot = Path(snapshot_download(model_name, local_files_only=True))
        tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
        if not tokenizer.is_fast:
            raise ValueError("需要支持字符偏移的 fast tokenizer")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".prepare-cmedteb-", dir=output_dir.parent) as scratch:
            staged = Path(scratch) / "prepared"
            staged.mkdir()
            documents, chunks, queries, qrels = prepare(
                raw_dir, staged, tokenizer, model_name, snapshot.name,
                {"transformers": transformers_version, "tokenizers": tokenizers_version},
            )
            publish(staged, output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"准备 CMedTEB 失败：{exc}\n")
    print(f"完成 {documents:,} 篇文档、{chunks:,} 个检索单元、{queries:,} 条查询、{qrels:,} 条标注")
    print(f"产物目录 {output_dir}")


if __name__ == "__main__":
    main()
