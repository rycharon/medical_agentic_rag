"""用 BGE 对 Milvus 召回的教材段落重排。"""

from config import settings


def load_reranker():
    # 只在启用重排时加载模型，整轮评测复用同一个实例。
    from sentence_transformers import CrossEncoder

    # max_length 限制的是「题干 + 教材段落」合起来的 token 数。
    return CrossEncoder(
        settings.reranker_model_name,
        device=settings.device,
        max_length=512,
    )


def rerank_chunks(model, question, candidates, top_k=3):
    if not candidates:
        return []

    # 每个元素是一对文本。模型给每个「问题、段落」组合打一个分。
    pairs = [(question, chunk["text"]) for chunk in candidates]
    scores = model.predict(pairs, batch_size=8, show_progress_bar=False)

    # 复制段落字典并附上重排分数，原有向量分数和来源位置也一起保留。
    ranked = [
        {**chunk, "rerank_score": float(score)}
        for chunk, score in zip(candidates, scores)
    ]
    ranked.sort(key=lambda chunk: chunk["rerank_score"], reverse=True)
    return ranked[:top_k]
