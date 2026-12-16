"""用 RRF 融合向量与 BM25 的教材块排名。"""


RRF_K = 60


def fuse_rankings(
    dense_hits: list[dict], bm25_hits: list[dict], top_k: int, *, id_field: str = "chunk_id"
) -> list[dict]:
    """按指定 ID 合并候选，再按 RRF 得分排序。"""
    candidates = {}

    # 向量相似度和 BM25 分数的范围不同。RRF 只用名次，每路按
    # 1 / (60 + 名次) 贡献一项。两路都命中同一块时，贡献相加。
    for rank_field, hits in (("dense_rank", dense_hits), ("bm25_rank", bm25_hits)):
        for rank, hit in enumerate(hits, start=1):
            candidate = candidates.setdefault(
                hit[id_field],
                {**hit, "dense_rank": None, "bm25_rank": None, "rrf_score": 0.0},
            )
            # 同一条记录在一路里最多计一次，保留它出现的最靠前名次。
            if candidate[rank_field] is None:
                candidate[rank_field] = rank
                candidate["rrf_score"] += 1 / (RRF_K + rank)

    # Python 的排序是稳定的。同分时，沿用两路候选首次出现的顺序。
    ranked = sorted(candidates.values(), key=lambda item: item["rrf_score"], reverse=True)
    return ranked[:top_k]
