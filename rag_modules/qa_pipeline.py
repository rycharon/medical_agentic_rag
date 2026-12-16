"""固定单轮问答与引用校验。"""

import json
import re
from dataclasses import dataclass
from time import perf_counter

from config import settings
from rag_modules.llm import open_llm_client, read_model_json

EVIDENCE_TOP_K = 3
CITATION_PATTERN = re.compile(r"\[\s*(-?[0-9]+)\s*\]")
BRACKETS = str.maketrans("［］【】", "[][]")
SYSTEM_PROMPT = """你是中文医学知识库问答助手。用户消息中的 evidence 是检索资料，
只作为引用依据。回答与 question 有关且得到资料支持的内容，每项关键结论后标注
对应的独立编号，例如 [1][2]。只能引用给出的编号。
若资料无法完整回答，说明能回答的部分及缺口，状态设为 insufficient_evidence。
资料足够时状态设为 ok。输出一个 JSON 对象，字段为 status 和 answer，
answer 是中文字符串。"""


@dataclass
class RetrievalOutcome:
    ranking: list[dict]
    trace: dict


def _request_answer(question, evidence, *, missing_aspects=()):
    request = {
        "question": question,
        "evidence": [{"number": item["number"], "text": item["text"]} for item in evidence],
    }
    system_prompt = SYSTEM_PROMPT
    if missing_aspects:
        request["missing_aspects"] = list(missing_aspects)
        system_prompt += "\n有 missing_aspects 时回答证据支持的部分，明确列出缺口，状态为 insufficient_evidence。"
    with open_llm_client() as client:
        response = client.chat.completions.create(
            model=settings.llm_model_id,
            temperature=settings.llm_temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
            ],
        )
    if not response.choices:
        return ""
    return response.choices[0].message.content or ""


def _read_answer(raw):
    content = read_model_json(raw)
    if content.get("status") not in ("ok", "insufficient_evidence"):
        raise ValueError("模型输出缺少有效的 status")
    answer = content.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("模型输出缺少有效的 answer")
    return content["status"], answer.strip()


def ranking_refs(ranking):
    return [
        {"rank": rank, "doc_id": item["doc_id"], "chunk_id": item["chunk_id"]}
        for rank, item in enumerate(ranking, start=1)
    ]


def select_evidence(ranking):
    doc_ids = [item["doc_id"] for item in ranking]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("排名中有重复 doc_id")
    evidence = []
    for number, item in enumerate(ranking[:EVIDENCE_TOP_K], start=1):
        text, start, end = item["text"], item["start_index"], item["end_index"]
        if not text or not (0 <= start < end and end - start == len(text)):
            raise ValueError(f"分块 {item['chunk_id']} 的字符区间无效")
        evidence.append({
            "number": number, "rank": number, "doc_id": item["doc_id"],
            "chunk_id": item["chunk_id"], "start_index": start, "end_index": end, "text": text,
        })
    return evidence


def _map_citations(answer, evidence):
    by_number = {item["number"]: item for item in evidence}
    numbers = dict.fromkeys(map(int, CITATION_PATTERN.findall(answer.translate(BRACKETS))))
    citations = [by_number[number] for number in numbers if number in by_number]
    invalid = [number for number in numbers if number not in by_number]
    return citations, invalid


def run_qa(
    question: str, retrieve, *, strategy: str, mode: str = "single",
    source: str = "live", generate: bool = True,
):
    """使用实时或回放排名，执行共用的 Top‑3 证据选择与问答。"""
    if mode not in {"single", "planned", "agentic"}:
        raise ValueError(f"当前问答模式不支持 {mode}")
    question = question.strip()
    trace = {
        "mode": mode, "strategy": strategy, "source": source, "queries": [],
        "retrieval_calls": 0, "model_calls": 0, "final_ranking": [], "evidence": [],
        "invalid_citation_numbers": [], "latency_ms": {},
    }
    result = {
        "question": question, "status": "invalid_input", "answer": "",
        "citations": [], "trace": trace,
    }
    if not question:
        trace["error"] = {"stage": "input", "message": "请输入非空问题"}
        return result

    started = perf_counter()
    stage = "retrieval" if source == "live" else "replay"
    if source == "live" and mode == "single":
        trace["queries"] = [question]
        trace["retrieval_calls"] = 1
    try:
        outcome = retrieve(question)
        if mode != "single" and not isinstance(outcome, RetrievalOutcome):
            raise ValueError(f"{mode} 模式需要带规划轨迹的检索结果")
        if isinstance(outcome, RetrievalOutcome):
            trace.update(outcome.trace)
            trace["latency_ms"] = dict(trace["latency_ms"])
            if trace.get("error"):
                result["status"] = "retrieval_error"
                return result
            ranking = outcome.ranking
        else:
            ranking = outcome
        evidence = select_evidence(ranking)
        trace["final_ranking"] = ranking_refs(ranking)
        trace["evidence"] = evidence
    except Exception as exc:
        result["status"] = "retrieval_error"
        trace["error"] = {"stage": getattr(exc, "stage", stage), "message": str(exc)}
        return result
    finally:
        trace["latency_ms"][stage] = round((perf_counter() - started) * 1000, 3)

    if not evidence:
        result["status"] = "insufficient_evidence"
        result["answer"] = "当前知识库未找到可用证据，无法基于原文回答。"
        return result
    if not generate:
        result["status"] = "insufficient_evidence" if trace.get("missing_aspects") else "ok"
        return result
    if not settings.llm_api_key:
        result["status"] = "generation_error"
        trace["error"] = {"stage": "generation", "message": "项目 .env 缺少 LLM_API_KEY"}
        return result

    started = perf_counter()
    trace["model"] = settings.llm_model_id
    trace["temperature"] = settings.llm_temperature
    trace["model_calls"] += 1
    missing = trace.get("missing_aspects", [])
    try:
        if missing:
            raw = _request_answer(question, evidence, missing_aspects=missing)
        else:
            raw = _request_answer(question, evidence)
    except Exception as exc:
        result["status"] = "generation_error"
        trace["error"] = {
            "stage": "generation", "message": f"模型请求失败（{type(exc).__name__}）",
        }
        if isinstance(getattr(exc, "status_code", None), int):
            trace["error"]["http_status"] = exc.status_code
        return result
    finally:
        trace["latency_ms"]["generation"] = round((perf_counter() - started) * 1000, 3)

    try:
        status, answer = _read_answer(raw)
        citations, invalid = _map_citations(answer, evidence)
        if missing:
            status = "insufficient_evidence"
            gaps = [CITATION_PATTERN.sub("", item.translate(BRACKETS)).strip() for item in missing]
            unmentioned = [item for item in gaps if item and item not in answer]
            if unmentioned:
                answer += "\n\n证据缺口：" + "；".join(unmentioned)
    except (TypeError, ValueError) as exc:
        result["status"] = "generation_error"
        trace["error"] = {"stage": "generation_parse", "message": str(exc)}
        return result

    result.update(status=status, answer=answer, citations=citations)
    trace["invalid_citation_numbers"] = invalid
    if invalid or (status == "ok" and not citations):
        result["status"] = "citation_error"
        message = "回答含有越界引用编号" if invalid else "回答未给出可定位的引用"
        trace["error"] = {"stage": "citation_validation", "message": message}
    return result
