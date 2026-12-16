"""用 BGE 对检索候选段落重排，并支持为长文档后续分块注入首行标题。"""

import json
import os
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Optional

from config import BASE_DIR, settings

DEFAULT_TITLE_MAX_CHARS = 30
TITLE_CACHE_VERSION = 2


def resolve_reranker_source(
    model_name_or_path: str | Path,
    *,
    local_files_only: bool = False,
) -> Path:
    """将重排模型路径或 HuggingFace ID 解析为本地可加载目录。"""
    candidate = Path(model_name_or_path)
    if candidate.exists():
        return candidate
    if not candidate.is_absolute():
        project_relative = BASE_DIR / candidate
        if project_relative.exists():
            return project_relative

    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(str(model_name_or_path), local_files_only=True))
    except Exception:
        if local_files_only:
            raise
        return Path(snapshot_download(str(model_name_or_path), local_files_only=False))


def extract_doc_title(text: str, *, max_chars: int = DEFAULT_TITLE_MAX_CHARS) -> str:
    """提取文档第一行非空文本作为轻量标题；若无换行或标题过长则返回空字符串。"""
    stripped = text.lstrip()
    if not stripped or "\n" not in stripped:
        return ""
    first_line = stripped.split("\n", 1)[0].strip()
    if not first_line or len(first_line) > max_chars:
        return ""
    return first_line


def _read_title_cache(cache_path: Path, source_size: int, source_mtime_ns: int, max_chars: int) -> Optional[dict[str, str]]:
    if not cache_path.is_file():
        return None
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            payload.get("version") != TITLE_CACHE_VERSION
            or payload.get("source_size") != source_size
            or payload.get("source_mtime_ns") != source_mtime_ns
            or payload.get("max_chars") != max_chars
            or not isinstance(payload.get("titles"), dict)
        ):
            return None
        return payload["titles"]
    except (OSError, ValueError, TypeError):
        return None


def _write_title_cache(
    cache_path: Path, source_size: int, source_mtime_ns: int, max_chars: int, titles: dict[str, str]
) -> None:
    pending = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": TITLE_CACHE_VERSION,
            "source_size": source_size,
            "source_mtime_ns": source_mtime_ns,
            "max_chars": max_chars,
            "titles": titles,
        }
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=cache_path.parent, prefix=".titles-", suffix=".json", delete=False
        ) as file:
            pending = Path(file.name)
            json.dump(payload, file, ensure_ascii=False, separators=(",", ":"))
        os.replace(pending, cache_path)
    except OSError:
        if pending is not None:
            pending.unlink(missing_ok=True)


def load_title_map(
    documents_path: Path,
    *,
    cache_path: Optional[Path] = None,
    max_chars: int = DEFAULT_TITLE_MAX_CHARS,
) -> dict[str, str]:
    """从 documents.jsonl 加载 doc_id -> title 映射，优先复用本地缓存。"""
    stat = documents_path.stat()
    if cache_path is not None:
        cached = _read_title_cache(cache_path, stat.st_size, stat.st_mtime_ns, max_chars)
        if cached is not None:
            return cached

    titles: dict[str, str] = {}
    with documents_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            title = extract_doc_title(record["text"], max_chars=max_chars)
            if title:
                titles[record["doc_id"]] = title

    if cache_path is not None:
        _write_title_cache(cache_path, stat.st_size, stat.st_mtime_ns, max_chars, titles)
    return titles


def format_rerank_text(chunk: Mapping[str, Any], title_map: Optional[Mapping[str, str]] = None) -> str:
    """构造送入 BGE Cross-Encoder 的文本，仅对长文档后续分块补全短标题。

    不修改原始 chunk['text']，保证 [start_index, end_index) 引文校验不受影响。
    """
    if chunk.get("retrieval_text"):
        return chunk["retrieval_text"]
    text = chunk["text"]
    if chunk.get("start_index", 0) <= 0:
        return text
    doc_id = chunk.get("doc_id", "")
    title = chunk.get("title") or (title_map.get(doc_id, "") if title_map else "")
    if title and len(title) <= DEFAULT_TITLE_MAX_CHARS and not text.lstrip().startswith(title):
        return f"{title}\n{text}"
    return text


def load_reranker(
    model_name_or_path=None,
    *,
    device=None,
    fp16: bool = False,
    local_files_only: bool = False,
):
    # 只在启用重排时加载模型，整轮评测复用同一个实例。
    from sentence_transformers import CrossEncoder

    target_device = device or settings.device
    kwargs: dict[str, Any] = {
        "device": target_device,
        "max_length": 512,
        "local_files_only": local_files_only,
    }
    if fp16 and str(target_device).startswith("cuda"):
        import torch

        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}

    # max_length 限制的是「题干 + 教材段落」合起来的 token 数。
    return CrossEncoder(
        model_name_or_path or settings.reranker_model_name,
        **kwargs,
    )


def rerank_chunks(model, question, candidates, top_k=3, *, title_map=None, predict_lock=None):
    if not candidates:
        return []

    # 每个元素是一对文本。模型给每个「问题、段落」组合打一个分。
    pairs = [(question, format_rerank_text(chunk, title_map)) for chunk in candidates]
    lock = (
        predict_lock
        if hasattr(predict_lock, "__enter__") and hasattr(predict_lock, "__exit__")
        else nullcontext()
    )
    with lock:
        scores = model.predict(pairs, batch_size=8, show_progress_bar=False)

    # 复制段落字典并附上重排分数，原有向量分数、原文本和来源位置也一起保留。
    ranked = [
        {**chunk, "rerank_score": float(score)}
        for chunk, score in zip(candidates, scores)
    ]
    ranked.sort(key=lambda chunk: chunk["rerank_score"], reverse=True)
    return ranked[:top_k]
