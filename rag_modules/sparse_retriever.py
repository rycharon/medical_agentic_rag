"""在本地教材分块上用 Jieba 分词和 BM25 召回候选段落。"""

import json
import re
import unicodedata
from pathlib import Path

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from config import DATA_DIR


# 与正式 Milvus 集合使用同一版过滤后的教材块，才能按 chunk_id 合并两路结果。
CHUNKS_FILE = DATA_DIR / "processed" / "textbooks" / "chunks_c500_o80_v2_filtered.jsonl"
NON_WORD_CHARS = re.compile(r"[\W_]+")


def tokenize(text: str) -> list[str]:
    """对教材和题干用同一种规则分词，保证 BM25 按相同的词匹配。"""
    # NFKC 统一全角和半角写法，lower 统一英文字母大小写。
    # 标点替换为空格，避免把标点两侧原本独立的词连到一起。
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = NON_WORD_CHARS.sub(" ", normalized)
    return [word for word in jieba.lcut(normalized, HMM=False) if word.strip()]


class BM25Retriever:
    """在一次评测中构建并复用内存索引，查询时返回带来源的教材块。"""

    def __init__(self, chunks_file: Path = CHUNKS_FILE):
        self._chunks = []
        tokenized_chunks = []
        with chunks_file.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                record = json.loads(line)
                text = record["text"]
                # 两个列表按同样的顺序写入，BM25 分数的下标对应原教材块。
                tokenized_chunks.append(tokenize(text))
                self._chunks.append({**record["metadata"], "text": text})

        if not self._chunks:
            raise ValueError(f"BM25 索引没有可读取的教材块：{chunks_file}")

        self._index = BM25Okapi(tokenized_chunks)

    def search(self, question: str, top_k: int) -> list[dict]:
        words = tokenize(question)
        if not words:
            return []

        scores = self._index.get_scores(words)
        # 按分数从高到低取候选。同分时保留教材文件中的先后顺序，方便复现实验。
        positions = np.argsort(-scores, kind="stable")[:top_k]
        # 分数为 0 说明没有匹配到可用关键词，避免把这类块硬凑进候选。
        return [
            {**self._chunks[i], "bm25_score": float(scores[i])}
            for i in positions
            if scores[i] > 0
        ]
