"""在传入的 JSONL 分块文件上使用 Jieba 和 BM25 检索。"""

import hashlib
import json
import logging
import os
import re
import sqlite3
import sys
import unicodedata
from array import array
from collections import Counter
from contextlib import closing
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

NON_WORD_CHARS = re.compile(r"[\W_]+")
BM25_PARAMETERS = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}
CACHE_FORMAT_VERSION = 2
LOGGER = logging.getLogger(__name__)


def tokenize(text: str) -> list[str]:
    """对语料和查询用同一种规则分词。"""
    # NFKC 统一全角和半角写法，lower 统一英文字母大小写。
    # 标点替换为空格，避免把标点两侧原本独立的词连到一起。
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = NON_WORD_CHARS.sub(" ", normalized)
    return [word for word in jieba.lcut(normalized, HMM=False) if word.strip()]


class _PostingsBM25(BM25Okapi):
    """保留 BM25Okapi 的 IDF 处理，用紧凑倒排表存储文档词频。"""

    def _initialize(self, corpus):
        self._postings = {}
        total_length = 0
        for position, tokens in enumerate(corpus):
            self.doc_len.append(len(tokens))
            total_length += len(tokens)
            for word, frequency in Counter(tokens).items():
                if word not in self._postings:
                    self._postings[word] = array("I")
                self._postings[word].extend((position, frequency))
            self.corpus_size += 1

        if not self._postings:
            raise ValueError("BM25 语料没有可索引的词")
        self.avgdl = total_length / self.corpus_size
        self._length_penalty = self.k1 * (
            1 - self.b + self.b * np.asarray(self.doc_len) / self.avgdl
        )
        return {word: len(postings) // 2 for word, postings in self._postings.items()}

    def get_scores(self, query):
        scores = np.zeros(self.corpus_size)
        for word in query:
            postings = self._postings.get(word)
            if postings is None:
                continue
            pairs = np.frombuffer(postings, dtype=np.uint32)
            positions, frequencies = pairs[::2], pairs[1::2]
            scores[positions] += self.idf[word] * (
                frequencies * (self.k1 + 1) / (frequencies + self._length_penalty[positions])
            )
        return scores

    @classmethod
    def from_snapshot(cls, corpus_size, length_penalty, terms):
        index = cls.__new__(cls)
        index.k1 = BM25_PARAMETERS["k1"]
        index.corpus_size = corpus_size
        index._length_penalty = length_penalty
        index._postings = {}
        index.idf = {}
        for word, idf, pairs in terms:
            if (
                not isinstance(word, str) or word in index.idf
                or not isinstance(idf, (int, float)) or not isfinite(idf)
                or not isinstance(pairs, bytes) or not pairs or len(pairs) % 8
            ):
                raise ValueError("BM25 缓存含无效词项")
            index._postings[word] = pairs
            index.idf[word] = idf
        return index


def _source_stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _cache_identity(file):
    with jieba.get_dict_file() as dictionary:
        dictionary_sha256 = hashlib.file_digest(dictionary, "sha256").hexdigest()
    corpus_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    file.seek(0)
    return json.dumps({
        "format": CACHE_FORMAT_VERSION,
        "corpus_sha256": corpus_sha256,
        "byteorder": sys.byteorder,
        "jieba": version("jieba"),
        "jieba_dictionary_sha256": dictionary_sha256,
        "unicode_version": unicodedata.unidata_version,
        "normalization": "NFKC lowercase",
        "non_word_pattern": NON_WORD_CHARS.pattern,
        "hmm": False,
        "rank_bm25": version("rank-bm25"),
        "bm25": BM25_PARAMETERS,
    }, sort_keys=True)


def _read_snapshot(path, identity, source_size):
    if not path.is_file():
        return None
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            row = db.execute(
                "SELECT identity, corpus_size, term_count, offsets, length_penalty FROM snapshot"
            ).fetchone()
            if row is None or row[0] != identity:
                return None
            _, corpus_size, term_count, offset_data, penalty_data = row
            offsets = array("Q")
            offsets.frombytes(offset_data)
            penalties = np.frombuffer(penalty_data, dtype=np.float64)
            if (
                corpus_size <= 0 or term_count <= 0 or len(offsets) != corpus_size
                or len(penalties) != corpus_size or offsets[-1] >= source_size
                or not np.isfinite(penalties).all()
            ):
                raise ValueError("BM25 缓存索引大小或偏移量无效")
            terms = db.execute("SELECT word, idf, pairs FROM postings")
            index = _PostingsBM25.from_snapshot(corpus_size, penalties, terms)
            if len(index.idf) != term_count:
                raise ValueError("BM25 缓存词项数量不一致")
            return index, offsets
    except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
        LOGGER.warning("读取 BM25 缓存失败，重新构建：%s", exc)
        return None


def _write_snapshot(path, identity, index, offsets):
    pending = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=".bm25-", suffix=".sqlite3", delete=False) as file:
            pending = Path(file.name)
        with closing(sqlite3.connect(pending)) as db, db:
            db.execute("""CREATE TABLE snapshot (
                identity TEXT, corpus_size INTEGER, term_count INTEGER,
                offsets BLOB, length_penalty BLOB
            )""")
            db.execute("CREATE TABLE postings (word TEXT, idf REAL, pairs BLOB)")
            db.execute("INSERT INTO snapshot VALUES (?, ?, ?, ?, ?)", (
                identity, index.corpus_size, len(index.idf), offsets.tobytes(),
                index._length_penalty.tobytes(),
            ))
            db.executemany("INSERT INTO postings VALUES (?, ?, ?)", (
                (word, index.idf[word], postings) for word, postings in index._postings.items()
            ))
        os.replace(pending, path)
        print(f"已保存 CMedTEB BM25 索引：{path}", flush=True)
    except (OSError, sqlite3.Error) as exc:
        LOGGER.warning("保存 BM25 缓存失败，本次使用内存索引：%s", exc)
    finally:
        if pending is not None:
            try:
                pending.unlink(missing_ok=True)
            except OSError as exc:
                LOGGER.warning("清理临时 BM25 缓存失败：%s", exc)


class BM25Retriever:
    """索引 JSONL 的 text 字段，命中后按字节位置回读分块。"""

    def __init__(self, chunks_file: Path, *, cache_path: Path | None = None):
        self._chunks_file = chunks_file
        with chunks_file.open("rb") as file:
            source_stat = os.fstat(file.fileno())
            self._source_stamp = _source_stamp(source_stat)
            cached = None
            identity = None
            if cache_path is not None:
                identity = _cache_identity(file)
                cached = _read_snapshot(cache_path, identity, source_stat.st_size)
            if cached is None:
                if cache_path is not None:
                    print("正在构建 CMedTEB BM25 倒排索引…", flush=True)
                self._offsets = array("Q")
                self._index = _PostingsBM25(self._tokenized_chunks(file), **BM25_PARAMETERS)
            else:
                self._index, self._offsets = cached
                print(f"已加载本地 CMedTEB BM25 索引：{cache_path}", flush=True)
            if _source_stamp(os.fstat(file.fileno())) != self._source_stamp:
                raise RuntimeError("BM25 初始化期间分块文件已变化")
        if _source_stamp(chunks_file.stat()) != self._source_stamp:
            raise RuntimeError("BM25 初始化期间分块文件已被替换")
        if cached is None and cache_path is not None:
            _write_snapshot(cache_path, identity, self._index, self._offsets)

    def _tokenized_chunks(self, file):
        while True:
            offset = file.tell()
            line = file.readline()
            if not line:
                break
            if not line.strip():
                continue
            self._offsets.append(offset)
            record = json.loads(line)
            yield tokenize(record.get("retrieval_text") or record["text"])

    def search(self, question: str, top_k: int, *, group_by: str | None = None) -> list[dict]:
        words = tokenize(question)
        if not words or top_k < 1:
            return []

        scores = self._index.get_scores(words)
        positions = np.flatnonzero(scores > 0)
        positions = positions[np.argsort(-scores[positions], kind="stable")]
        hits, groups = [], set()
        with self._chunks_file.open("rb") as file:
            if _source_stamp(os.fstat(file.fileno())) != self._source_stamp:
                raise RuntimeError("BM25 索引对应的分块文件已变化，请重新加载索引")
            for position in positions:
                file.seek(self._offsets[position])
                record = json.loads(file.readline())
                if "metadata" in record:
                    record = {**record["metadata"], "text": record["text"]}
                if group_by is not None:
                    key = record[group_by]
                    if key in groups:
                        continue
                    groups.add(key)
                hits.append({**record, "bm25_score": float(scores[position])})
                if len(hits) == top_k:
                    break
        return hits
