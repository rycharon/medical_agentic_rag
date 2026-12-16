"""基于 LlamaIndex 框架的 CMedTEB 医学 RAG 核心引擎组件。

包含标准化的 LlamaIndex 抽象组件：
1. create_llama_llm: 基于 llama-index-llms-openai-like 构建 OpenAILike 对话模型
2. CMedTEBLlamaRetriever(BaseRetriever): 适配底层 Milvus + BM25 + RRF 召回
3. CMedTEBLlamaReranker(BaseNodePostprocessor): 适配 BGE Cross-Encoder 重排与截断
4. CMedTEBResponseSynthesizer: 基于 OpenAILike 的医疗精准引用与证据链追溯生成器
5. CMedTEBQueryEngine(CustomQueryEngine): 统一单轮基准查询引擎，兼容评测与 UI 输出
"""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from time import perf_counter
from typing import Any, AsyncIterator, Dict, List, Mapping, Optional, Sequence

from llama_index.core import Response
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.llms import LLM
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.query_engine import CustomQueryEngine
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.llms.openai_like import OpenAILike
from pydantic import Field, PrivateAttr

from config import settings
from rag_modules.cmedteb_retriever import CMedTEBRetriever, TOP_K
from rag_modules.llm import read_model_json
from rag_modules.reranker import format_rerank_text
from rag_modules.qa_pipeline import (
    BRACKETS,
    CITATION_PATTERN,
    EVIDENCE_TOP_K,
    SYSTEM_PROMPT,
    ranking_refs,
)


def run_workflow_sync(coro):
    """在同步上下文（CLI / Streamlit / pytest）中安全运行异步协程。"""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def create_llama_llm(
    *,
    model: Optional[str] = None,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: Optional[float] = None,
    timeout: float = 30.0,
    max_retries: int = 1,
) -> OpenAILike:
    """构造 OpenAI 兼容协议的 LlamaIndex OpenAILike 客户端。"""
    return OpenAILike(
        model=model or settings.llm_model_id,
        api_base=api_base or settings.llm_base_url,
        api_key=api_key if api_key is not None else (settings.llm_api_key or "missing-key"),
        temperature=settings.llm_temperature if temperature is None else temperature,
        is_chat_model=True,
        is_function_calling_model=False,
        timeout=timeout,
        max_retries=max_retries,
        context_window=32768,
    )


def _chat_messages(system_prompt: str, payload: Any) -> List[ChatMessage]:
    user_content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return [
        ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
        ChatMessage(role=MessageRole.USER, content=user_content),
    ]


def chat_json(llm: LLM, system_prompt: str, payload: Any) -> Dict[str, Any]:
    """通过 LlamaIndex LLM 同步请求并解析 JSON 对象。"""
    response = llm.chat(_chat_messages(system_prompt, payload))
    raw = response.message.content if response and response.message else ""
    if not raw:
        raise ValueError("模型未返回内容")
    return read_model_json(raw)


async def achat_json(llm: LLM, system_prompt: str, payload: Any) -> Dict[str, Any]:
    """通过 LlamaIndex LLM 异步请求并解析 JSON 对象。"""
    response = await llm.achat(_chat_messages(system_prompt, payload))
    raw = response.message.content if response and response.message else ""
    if not raw:
        raise ValueError("模型未返回内容")
    return read_model_json(raw)


def hit_to_node(hit: Dict[str, Any], rank: int = 1) -> NodeWithScore:
    """将底层检索命中字典转换为 LlamaIndex NodeWithScore。"""
    doc_id = hit["doc_id"]
    chunk_id = hit["chunk_id"]
    text = hit["text"]
    start_index = hit["start_index"]
    end_index = hit["end_index"]

    if "rerank_score" in hit:
        score = float(hit["rerank_score"])
    elif "rrf_score" in hit:
        score = float(hit["rrf_score"])
    elif "score" in hit:
        score = float(hit["score"])
    elif "bm25_score" in hit:
        score = float(hit["bm25_score"])
    else:
        score = 1.0 / max(rank, 1)

    metadata = {
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "start_index": start_index,
        "end_index": end_index,
        "rank": rank,
        "raw_hit": dict(hit),
    }
    for optional_key in ("title", "retrieval_text", "dense_chunk_id", "bm25_chunk_id", "rrf_score", "rerank_score", "score", "bm25_score"):
        if optional_key in hit:
            metadata[optional_key] = hit[optional_key]

    node = TextNode(
        id_=chunk_id,
        text=text,
        metadata=metadata,
        excluded_embed_metadata_keys=list(metadata.keys()),
        excluded_llm_metadata_keys=["rank", "raw_hit", "title", "retrieval_text", "dense_chunk_id", "bm25_chunk_id", "rrf_score", "rerank_score", "score", "bm25_score"],
    )
    return NodeWithScore(node=node, score=score)


def hits_to_nodes(hits: Sequence[Dict[str, Any]]) -> List[NodeWithScore]:
    return [hit_to_node(hit, rank=idx) for idx, hit in enumerate(hits, start=1)]


def node_to_hit(item: NodeWithScore) -> Dict[str, Any]:
    """将 NodeWithScore 还原为检索/评测兼容的命中字典，保留重排分数。"""
    meta = item.node.metadata or {}
    raw = dict(meta.get("raw_hit") or {})
    hit = {
        **raw,
        "doc_id": meta.get("doc_id", raw.get("doc_id", "")),
        "chunk_id": meta.get("chunk_id", item.node.id_),
        "start_index": meta.get("start_index", raw.get("start_index", 0)),
        "end_index": meta.get("end_index", raw.get("end_index", len(item.node.get_content()))),
        "text": item.node.get_content(),
    }
    if "rerank_score" in meta:
        hit["rerank_score"] = float(meta["rerank_score"])
    elif item.score is not None and "rerank_score" in raw:
        hit["rerank_score"] = float(item.score)
    return hit


def nodes_to_hits(nodes: Sequence[NodeWithScore]) -> List[Dict[str, Any]]:
    return [node_to_hit(item) for item in nodes]


class CMedTEBLlamaRetriever(BaseRetriever):
    """封装 CMedTEB 混合召回器的 LlamaIndex BaseRetriever。

    当外部策略为 hybrid-rerank 时，Retriever 仅负责执行 hybrid 初筛召回，
    把 BGE Cross-Encoder 重排严格留给下游 CMedTEBLlamaReranker（BaseNodePostprocessor）执行，
    以确保 Retriever 与 Postprocessor 职责及耗时统计完全解耦。
    """

    _retriever: CMedTEBRetriever = PrivateAttr()
    _strategy: str = PrivateAttr()
    _recall_strategy: str = PrivateAttr()

    def __init__(
        self,
        retriever: CMedTEBRetriever,
        strategy: str = "hybrid-rerank",
        *,
        defer_rerank: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._retriever = retriever
        self._strategy = strategy
        self._recall_strategy = (
            "hybrid" if (defer_rerank and strategy == "hybrid-rerank") else strategy
        )

    @property
    def strategy(self) -> str:
        return self._strategy

    @property
    def recall_strategy(self) -> str:
        return self._recall_strategy

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        if (
            self._strategy == "hybrid-rerank"
            and self._recall_strategy == "hybrid"
            and isinstance(self._retriever, CMedTEBRetriever)
        ):
            raw_hits = self._retriever.search(
                query_bundle.query_str,
                self._recall_strategy,
                top_k=self._retriever.rerank_pool_k,
                recall_depth=self._retriever.recall_depth,
            )
        else:
            raw_hits = self._retriever.search(query_bundle.query_str, self._recall_strategy)
        return hits_to_nodes(raw_hits)


class CMedTEBLlamaReranker(BaseNodePostprocessor):
    """封装 BGE 交叉编码重排与截断的 LlamaIndex 节点后处理器。"""

    top_n: int = Field(default=TOP_K, description="重排后保留的节点数")
    _reranker: Optional[Any] = PrivateAttr(default=None)
    _title_map: Optional[Mapping[str, str]] = PrivateAttr(default=None)
    _predict_lock: Optional[Any] = PrivateAttr(default=None)

    def __init__(
        self,
        reranker: Optional[Any] = None,
        top_n: int = TOP_K,
        title_map: Optional[Mapping[str, str]] = None,
        predict_lock: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(top_n=top_n, **kwargs)
        self._reranker = reranker
        self._title_map = title_map
        self._predict_lock = predict_lock

    def _postprocess_nodes(
        self, nodes: List[NodeWithScore], query_bundle: Optional[QueryBundle] = None
    ) -> List[NodeWithScore]:
        if not nodes:
            return []

        if self._reranker is not None and query_bundle is not None:
            question = query_bundle.query_str
            pairs = [
                (
                    question,
                    format_rerank_text(
                        {
                            "doc_id": (n.node.metadata or {}).get("doc_id", ""),
                            "start_index": (n.node.metadata or {}).get("start_index", 0),
                            "title": (n.node.metadata or {}).get("title", ""),
                            "retrieval_text": (n.node.metadata or {}).get("retrieval_text", ""),
                            "text": n.node.get_content(),
                        },
                        self._title_map,
                    ),
                )
                for n in nodes
            ]
            lock = (
                self._predict_lock
                if hasattr(self._predict_lock, "__enter__") and hasattr(self._predict_lock, "__exit__")
                else nullcontext()
            )
            with lock:
                scores = self._reranker.predict(pairs, batch_size=8, show_progress_bar=False)
            rescored_nodes: List[NodeWithScore] = []
            for n, score in zip(nodes, scores):
                float_score = float(score)
                n.score = float_score
                n.node.metadata["rerank_score"] = float_score
                if isinstance(n.node.metadata.get("raw_hit"), dict):
                    n.node.metadata["raw_hit"]["rerank_score"] = float_score
                rescored_nodes.append(n)
            rescored_nodes.sort(
                key=lambda item: item.score if item.score is not None else -1e9,
                reverse=True,
            )
            return rescored_nodes[: self.top_n]

        return nodes[: self.top_n]


class CMedTEBResponseSynthesizer:
    """基于 LlamaIndex OpenAILike 的医学问答与引用对齐合成器。"""

    def __init__(
        self,
        llm: Optional[LLM] = None,
        system_prompt: str = SYSTEM_PROMPT,
        evidence_top_k: int = EVIDENCE_TOP_K,
    ) -> None:
        self._llm = llm
        self.system_prompt = system_prompt
        self.evidence_top_k = evidence_top_k

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = create_llama_llm()
        return self._llm

    def _prepare_evidence(self, nodes: Sequence[NodeWithScore]) -> List[Dict[str, Any]]:
        evidence_list: List[Dict[str, Any]] = []
        seen_docs = set()
        for item in nodes:
            node = item.node
            meta = node.metadata or {}
            doc_id = meta.get("doc_id", "")
            if doc_id and doc_id in seen_docs:
                continue
            if doc_id:
                seen_docs.add(doc_id)
            number = len(evidence_list) + 1
            text = node.get_content()
            start_index = meta.get("start_index", 0)
            end_index = meta.get("end_index", len(text))
            evidence_list.append({
                "number": number,
                "rank": number,
                "doc_id": doc_id,
                "chunk_id": meta.get("chunk_id", node.id_),
                "start_index": start_index,
                "end_index": end_index,
                "text": text,
                "score": item.score,
            })
            if len(evidence_list) >= self.evidence_top_k:
                break
        return evidence_list

    def _build_prompt_and_payload(
        self,
        question: str,
        evidence_list: List[Dict[str, Any]],
        missing_aspects: Sequence[str] = (),
    ) -> tuple[str, Dict[str, Any]]:
        prompt = self.system_prompt
        payload: Dict[str, Any] = {
            "question": question,
            "evidence": [{"number": e["number"], "text": e["text"]} for e in evidence_list],
        }
        if missing_aspects:
            payload["missing_aspects"] = list(missing_aspects)
            prompt += "\n有 missing_aspects 时回答证据支持的部分，明确列出缺口，状态为 insufficient_evidence。"
        return prompt, payload

    def _finalize_output(
        self,
        raw_output: str,
        evidence_list: List[Dict[str, Any]],
        missing_aspects: Sequence[str] = (),
    ) -> Dict[str, Any]:
        try:
            content = read_model_json(raw_output)
            status = content.get("status")
            answer = content.get("answer")
            if status not in ("ok", "insufficient_evidence"):
                raise ValueError("模型输出缺少有效的 status")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("模型输出缺少有效的 answer")
            answer = answer.strip()
        except (TypeError, ValueError) as exc:
            return {
                "status": "generation_error",
                "answer": "",
                "citations": [],
                "invalid_citation_numbers": [],
                "evidence": evidence_list,
                "error": {"stage": "generation_parse", "message": str(exc)},
            }

        by_number = {e["number"]: e for e in evidence_list}
        cited_numbers = dict.fromkeys(map(int, CITATION_PATTERN.findall(answer.translate(BRACKETS))))
        citations = [by_number[num] for num in cited_numbers if num in by_number]
        invalid_numbers = [num for num in cited_numbers if num not in by_number]

        if missing_aspects:
            status = "insufficient_evidence"
            gaps = [CITATION_PATTERN.sub("", item.translate(BRACKETS)).strip() for item in missing_aspects]
            unmentioned = [item for item in gaps if item and item not in answer]
            if unmentioned:
                answer += "\n\n证据缺口：" + "；".join(unmentioned)

        error = None
        if invalid_numbers or (status == "ok" and not citations):
            status = "citation_error"
            message = "回答含有越界引用编号" if invalid_numbers else "回答未给出可定位的引用"
            error = {"stage": "citation_validation", "message": message}

        output: Dict[str, Any] = {
            "status": status,
            "answer": answer,
            "citations": citations,
            "invalid_citation_numbers": invalid_numbers,
            "evidence": evidence_list,
        }
        if error is not None:
            output["error"] = error
        return output

    def _empty_evidence_result(self) -> Dict[str, Any]:
        return {
            "status": "insufficient_evidence",
            "answer": "当前知识库未找到可用证据，无法基于原文回答。",
            "citations": [],
            "invalid_citation_numbers": [],
            "evidence": [],
        }

    def _missing_key_result(self, evidence_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "status": "generation_error",
            "answer": "",
            "citations": [],
            "invalid_citation_numbers": [],
            "evidence": evidence_list,
            "error": {"stage": "generation", "message": "项目 .env 缺少 LLM_API_KEY"},
        }

    def synthesize(
        self,
        question: str,
        nodes: Sequence[NodeWithScore],
        *,
        missing_aspects: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """同步生成带 [1][2] 引用的结构化医学回答并完成引文校验。"""
        evidence_list = self._prepare_evidence(nodes)
        if not evidence_list:
            return self._empty_evidence_result()
        if self._llm is None and not settings.llm_api_key:
            return self._missing_key_result(evidence_list)

        prompt, payload = self._build_prompt_and_payload(question, evidence_list, missing_aspects)
        try:
            response = self.llm.chat(_chat_messages(prompt, payload))
            raw_output = response.message.content or "" if response and response.message else ""
        except Exception as exc:
            error: Dict[str, Any] = {"stage": "generation", "message": f"模型请求失败（{type(exc).__name__}）"}
            if isinstance(getattr(exc, "status_code", None), int):
                error["http_status"] = exc.status_code
            return {
                "status": "generation_error",
                "answer": "",
                "citations": [],
                "invalid_citation_numbers": [],
                "evidence": evidence_list,
                "error": error,
            }
        return self._finalize_output(raw_output, evidence_list, missing_aspects)

    def _validate_plain_answer(
        self,
        answer_text: str,
        evidence_list: List[Dict[str, Any]],
        missing_aspects: Sequence[str] = (),
    ) -> Dict[str, Any]:
        answer = answer_text.strip()
        if not answer:
            return {
                "status": "generation_error",
                "answer": "",
                "citations": [],
                "invalid_citation_numbers": [],
                "evidence": evidence_list,
                "error": {"stage": "generation_stream", "message": "模型流式输出为空"},
            }
        status = "insufficient_evidence" if missing_aspects else "ok"
        by_number = {e["number"]: e for e in evidence_list}
        cited_numbers = dict.fromkeys(map(int, CITATION_PATTERN.findall(answer.translate(BRACKETS))))
        citations = [by_number[num] for num in cited_numbers if num in by_number]
        invalid_numbers = [num for num in cited_numbers if num not in by_number]

        if missing_aspects:
            gaps = [CITATION_PATTERN.sub("", item.translate(BRACKETS)).strip() for item in missing_aspects]
            unmentioned = [item for item in gaps if item and item not in answer]
            if unmentioned:
                answer += "\n\n证据缺口：" + "；".join(unmentioned)

        error = None
        if invalid_numbers or (status == "ok" and not citations):
            status = "citation_error"
            message = "回答含有越界引用编号" if invalid_numbers else "回答未给出可定位的引用"
            error = {"stage": "citation_validation", "message": message}

        output: Dict[str, Any] = {
            "status": status,
            "answer": answer,
            "citations": citations,
            "invalid_citation_numbers": invalid_numbers,
            "evidence": evidence_list,
        }
        if error is not None:
            output["error"] = error
        return output

    async def astream_synthesize(
        self,
        question: str,
        nodes: Sequence[NodeWithScore],
        *,
        missing_aspects: Sequence[str] = (),
    ) -> AsyncIterator[Dict[str, Any]]:
        """异步流式生成带 [1][2] 引用的医学回答，结束后执行引文强校验。"""
        evidence_list = self._prepare_evidence(nodes)
        if not evidence_list:
            yield {"type": "result", "data": self._empty_evidence_result()}
            return
        if self._llm is None and not settings.llm_api_key:
            yield {"type": "result", "data": self._missing_key_result(evidence_list)}
            return

        stream_prompt = (
            "你是严谨的中文医学知识库问答助手。请严格只依据提供的 evidence 回答 question，"
            "并在每个核心事实后直接用 [1]、[2] 等编号标注来源，不要输出 JSON 或代码块，不要编造未在资料中出现的结论。"
        )
        payload: Dict[str, Any] = {
            "question": question,
            "evidence": [{"number": e["number"], "text": e["text"]} for e in evidence_list],
        }
        if missing_aspects:
            payload["missing_aspects"] = list(missing_aspects)
            stream_prompt += " 若存在 missing_aspects，先依据现有证据作答并在文末说明证据缺口。"

        chunks: List[str] = []
        try:
            stream_gen = await self.llm.astream_chat(_chat_messages(stream_prompt, payload))
            async for chunk in stream_gen:
                delta = getattr(chunk, "delta", None)
                if delta is None and getattr(chunk, "message", None) is not None:
                    delta = chunk.message.content
                if delta:
                    chunks.append(delta)
                    yield {"type": "token", "delta": delta}
        except Exception as exc:
            error: Dict[str, Any] = {"stage": "generation_stream", "message": f"模型流式请求失败（{type(exc).__name__}）"}
            if isinstance(getattr(exc, "status_code", None), int):
                error["http_status"] = exc.status_code
            yield {
                "type": "result",
                "data": {
                    "status": "generation_error",
                    "answer": "".join(chunks).strip(),
                    "citations": [],
                    "invalid_citation_numbers": [],
                    "evidence": evidence_list,
                    "error": error,
                },
            }
            return

        yield {
            "type": "result",
            "data": self._validate_plain_answer("".join(chunks), evidence_list, missing_aspects),
        }

    async def asynthesize(
        self,
        question: str,
        nodes: Sequence[NodeWithScore],
        *,
        missing_aspects: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """异步生成带 [1][2] 引用的结构化医学回答并完成引文校验。"""
        evidence_list = self._prepare_evidence(nodes)
        if not evidence_list:
            return self._empty_evidence_result()
        if self._llm is None and not settings.llm_api_key:
            return self._missing_key_result(evidence_list)

        prompt, payload = self._build_prompt_and_payload(question, evidence_list, missing_aspects)
        try:
            response = await self.llm.achat(_chat_messages(prompt, payload))
            raw_output = response.message.content or "" if response and response.message else ""
        except Exception as exc:
            error: Dict[str, Any] = {"stage": "generation", "message": f"模型请求失败（{type(exc).__name__}）"}
            if isinstance(getattr(exc, "status_code", None), int):
                error["http_status"] = exc.status_code
            return {
                "status": "generation_error",
                "answer": "",
                "citations": [],
                "invalid_citation_numbers": [],
                "evidence": evidence_list,
                "error": error,
            }
        return self._finalize_output(raw_output, evidence_list, missing_aspects)

    def _validate_plain_answer(
        self,
        answer_text: str,
        evidence_list: List[Dict[str, Any]],
        missing_aspects: Sequence[str] = (),
    ) -> Dict[str, Any]:
        answer = answer_text.strip()
        if not answer:
            return {
                "status": "generation_error",
                "answer": "",
                "citations": [],
                "invalid_citation_numbers": [],
                "evidence": evidence_list,
                "error": {"stage": "generation_stream", "message": "模型流式输出为空"},
            }
        status = "insufficient_evidence" if missing_aspects else "ok"
        by_number = {e["number"]: e for e in evidence_list}
        cited_numbers = dict.fromkeys(map(int, CITATION_PATTERN.findall(answer.translate(BRACKETS))))
        citations = [by_number[num] for num in cited_numbers if num in by_number]
        invalid_numbers = [num for num in cited_numbers if num not in by_number]

        if missing_aspects:
            gaps = [CITATION_PATTERN.sub("", item.translate(BRACKETS)).strip() for item in missing_aspects]
            unmentioned = [item for item in gaps if item and item not in answer]
            if unmentioned:
                answer += "\n\n证据缺口：" + "；".join(unmentioned)

        error = None
        if invalid_numbers or (status == "ok" and not citations):
            status = "citation_error"
            message = "回答含有越界引用编号" if invalid_numbers else "回答未给出可定位的引用"
            error = {"stage": "citation_validation", "message": message}

        output: Dict[str, Any] = {
            "status": status,
            "answer": answer,
            "citations": citations,
            "invalid_citation_numbers": invalid_numbers,
            "evidence": evidence_list,
        }
        if error is not None:
            output["error"] = error
        return output

    async def astream_synthesize(
        self,
        question: str,
        nodes: Sequence[NodeWithScore],
        *,
        missing_aspects: Sequence[str] = (),
    ) -> AsyncIterator[Dict[str, Any]]:
        """异步流式生成带 [1][2] 引用的医学回答，结束后执行引文强校验。"""
        evidence_list = self._prepare_evidence(nodes)
        if not evidence_list:
            yield {"type": "result", "data": self._empty_evidence_result()}
            return
        if self._llm is None and not settings.llm_api_key:
            yield {"type": "result", "data": self._missing_key_result(evidence_list)}
            return

        stream_prompt = (
            "你是严谨的中文医学知识库问答助手。请严格只依据提供的 evidence 回答 question，"
            "并在每个核心事实后直接用 [1]、[2] 等编号标注来源，不要输出 JSON 或代码块，不要编造未在资料中出现的结论。"
        )
        payload: Dict[str, Any] = {
            "question": question,
            "evidence": [{"number": e["number"], "text": e["text"]} for e in evidence_list],
        }
        if missing_aspects:
            payload["missing_aspects"] = list(missing_aspects)
            stream_prompt += " 若存在 missing_aspects，先依据现有证据作答并在文末说明证据缺口。"

        chunks: List[str] = []
        try:
            stream_gen = await self.llm.astream_chat(_chat_messages(stream_prompt, payload))
            async for chunk in stream_gen:
                delta = getattr(chunk, "delta", None)
                if delta is None and getattr(chunk, "message", None) is not None:
                    delta = chunk.message.content
                if delta:
                    chunks.append(delta)
                    yield {"type": "token", "delta": delta}
        except Exception as exc:
            error: Dict[str, Any] = {"stage": "generation_stream", "message": f"模型流式请求失败（{type(exc).__name__}）"}
            if isinstance(getattr(exc, "status_code", None), int):
                error["http_status"] = exc.status_code
            yield {
                "type": "result",
                "data": {
                    "status": "generation_error",
                    "answer": "".join(chunks).strip(),
                    "citations": [],
                    "invalid_citation_numbers": [],
                    "evidence": evidence_list,
                    "error": error,
                },
            }
            return

        yield {
            "type": "result",
            "data": self._validate_plain_answer("".join(chunks), evidence_list, missing_aspects),
        }


class CMedTEBQueryEngine(CustomQueryEngine):
    """CMedTEB 统一 LlamaIndex 单轮基准查询引擎。

    组合 BaseRetriever -> BaseNodePostprocessor -> CMedTEBResponseSynthesizer。
    """

    retriever: BaseRetriever
    node_postprocessors: List[BaseNodePostprocessor] = Field(default_factory=list)
    _synthesizer: CMedTEBResponseSynthesizer = PrivateAttr(default_factory=CMedTEBResponseSynthesizer)

    def __init__(
        self,
        retriever: BaseRetriever,
        node_postprocessors: Optional[List[BaseNodePostprocessor]] = None,
        synthesizer: Optional[CMedTEBResponseSynthesizer] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            retriever=retriever,
            node_postprocessors=node_postprocessors or [],
            **kwargs,
        )
        self._synthesizer = synthesizer or CMedTEBResponseSynthesizer()

    def custom_query(self, query_str: str) -> Response:
        started = perf_counter()
        query_bundle = QueryBundle(query_str=query_str)

        t0 = perf_counter()
        nodes = self.retriever.retrieve(query_bundle)
        retrieval_ms = (perf_counter() - t0) * 1000

        t1 = perf_counter()
        for postprocessor in self.node_postprocessors:
            nodes = postprocessor.postprocess_nodes(nodes, query_bundle=query_bundle)
        rerank_ms = (perf_counter() - t1) * 1000

        t2 = perf_counter()
        synth_result = self._synthesizer.synthesize(query_str, nodes)
        generation_ms = (perf_counter() - t2) * 1000
        total_ms = (perf_counter() - started) * 1000

        metadata: Dict[str, Any] = {
            "status": synth_result["status"],
            "citations": synth_result["citations"],
            "invalid_citation_numbers": synth_result["invalid_citation_numbers"],
            "evidence": synth_result["evidence"],
            "elapsed_ms": round(total_ms, 2),
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "generation_ms": round(generation_ms, 2),
        }
        if "error" in synth_result:
            metadata["error"] = synth_result["error"]

        return Response(
            response=synth_result["answer"],
            source_nodes=nodes,
            metadata=metadata,
        )

    def query_dict(self, query_str: str) -> Dict[str, Any]:
        """提供与 QA 流水线一致的字典结构，供 CLI、评测和 UI 直接消费。"""
        question = query_str.strip()
        if not question:
            return {
                "question": question,
                "answer": "",
                "status": "invalid_input",
                "citations": [],
                "elapsed_ms": 0.0,
                "trace": {
                    "framework": "llamaindex",
                    "mode": "llamaindex",
                    "strategy": getattr(self.retriever, "strategy", "unknown"),
                    "source": "live",
                    "queries": [],
                    "retrieval_calls": 0,
                    "model_calls": 0,
                    "ranking": [],
                    "evidence": [],
                    "invalid_citation_numbers": [],
                    "error": {"stage": "input", "message": "请输入非空问题"},
                    "timings": {},
                },
            }

        resp = self.custom_query(question)
        meta = resp.metadata or {}
        strategy = getattr(self.retriever, "strategy", "unknown")
        evidence = meta.get("evidence", [])
        ranking = [
            {
                "rank": idx,
                "doc_id": n.node.metadata.get("doc_id"),
                "chunk_id": n.node.metadata.get("chunk_id", n.node.id_),
                "score": n.score,
            }
            for idx, n in enumerate(resp.source_nodes, start=1)
        ]

        trace: Dict[str, Any] = {
            "framework": "llamaindex",
            "mode": "llamaindex",
            "strategy": strategy,
            "source": "live",
            "queries": [question],
            "retrieval_calls": 1,
            "model_calls": 1 if evidence else 0,
            "model": settings.llm_model_id,
            "temperature": settings.llm_temperature,
            "ranking": ranking,
            "final_ranking": ranking,
            "evidence": evidence,
            "invalid_citation_numbers": meta.get("invalid_citation_numbers", []),
            "timings": {
                "retrieval_ms": meta.get("retrieval_ms", 0.0),
                "rerank_ms": meta.get("rerank_ms", 0.0),
                "generation_ms": meta.get("generation_ms", 0.0),
                "total_ms": meta.get("elapsed_ms", 0.0),
            },
        }
        if "error" in meta:
            trace["error"] = meta["error"]

        return {
            "question": question,
            "answer": resp.response,
            "status": meta.get("status", "ok"),
            "citations": meta.get("citations", []),
            "elapsed_ms": meta.get("elapsed_ms", 0.0),
            "trace": trace,
        }


def build_cmedteb_query_engine(
    retriever: CMedTEBRetriever,
    strategy: str = "hybrid-rerank",
    top_n: int = TOP_K,
    evidence_top_n: int = EVIDENCE_TOP_K,
    llm: Optional[LLM] = None,
) -> CMedTEBQueryEngine:
    """构建解耦的 LlamaIndex 单轮基准查询引擎。

    BaseRetriever 只做召回（hybrid-rerank 时执行 hybrid 召回），
    BaseNodePostprocessor 独立执行 BGE Cross-Encoder 重排，
    CMedTEBResponseSynthesizer 使用 Top-3 证据通过 OpenAILike 生成并校验引文。
    """
    llama_retriever = CMedTEBLlamaRetriever(retriever, strategy=strategy, defer_rerank=True)
    reranker_model = retriever.reranker if strategy == "hybrid-rerank" else None
    title_map = getattr(retriever, "title_map", None) if strategy == "hybrid-rerank" else None
    predict_lock = getattr(retriever, "_rerank_lock", None) if strategy == "hybrid-rerank" else None
    postprocessor = CMedTEBLlamaReranker(
        reranker=reranker_model, top_n=top_n, title_map=title_map, predict_lock=predict_lock
    )
    synthesizer = CMedTEBResponseSynthesizer(llm=llm, evidence_top_k=evidence_top_n)

    return CMedTEBQueryEngine(
        retriever=llama_retriever,
        node_postprocessors=[postprocessor],
        synthesizer=synthesizer,
    )
