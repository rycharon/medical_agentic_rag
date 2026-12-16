"""CMedTEB 文档级检索指标。"""

from math import log2


def _dcg(grades):
    return sum(
        (2**relevance - 1) / log2(rank + 1)
        for rank, relevance in enumerate(grades, start=1)
    )


def score_ranking(ranked_ids, qrels):
    """接收按名次排列的唯一 doc_id，以及该查询的 doc_id → relevance。"""
    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("文档排名包含重复 doc_id")
    relevant = {doc_id for doc_id, relevance in qrels.items() if relevance > 0}
    if not relevant:
        raise ValueError("查询没有正相关文档")
    ideal = sorted((qrels[doc_id] for doc_id in relevant), reverse=True)[:10]
    grades = [qrels.get(doc_id, 0) for doc_id in ranked_ids[:10]]
    return {
        "ndcg@10": _dcg(grades) / _dcg(ideal),
        "recall@3": len(relevant.intersection(ranked_ids[:3])) / len(relevant),
        "recall@20": len(relevant.intersection(ranked_ids[:20])) / len(relevant),
    }
