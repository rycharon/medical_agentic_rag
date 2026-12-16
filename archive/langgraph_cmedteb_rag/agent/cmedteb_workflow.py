"""用 LangGraph 规划查询、执行有界检索并合并 CMedTEB 候选。"""

import json
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from config import settings
from rag_modules.cmedteb_retriever import TOP_K
from rag_modules.hybrid_retriever import RRF_K
from rag_modules.llm import open_llm_client, read_model_json
from rag_modules.qa_pipeline import RetrievalOutcome, ranking_refs

MAX_SUBQUERIES = 3
PLANNER_PROMPT = """你是中文医学知识库检索规划器。读取 question，只规划如何检索。
单一概念或一个明确的知识点用 direct。只有需要分别找证据的多要点或比较问题才用 decompose，
给出 2 至 3 条不同、互补且能独立检索的查询。保留原题的对象、限定条件和意图，不补造事实。
返回一个 JSON 对象，含 action（direct 或 decompose）、queries（字符串列表）和 reason（简要原因）。
direct 时 queries 可留空，系统会用原问题。"""


class PlanningState(TypedDict, total=False):
    original_question: str
    plan: dict
    planner_calls: int
    planning_ms: float
    branches: list[dict]
    branches_ms: float
    ranking: list[dict]
    merge_ms: float
    error: dict


def _elapsed_ms(started):
    return round((perf_counter() - started) * 1000, 3)


def _request_plan(question):
    with open_llm_client() as client:
        response = client.chat.completions.create(
            model=settings.llm_model_id,
            temperature=settings.llm_temperature,
            messages=[
                {"role": "system", "content": PLANNER_PROMPT},
                {"role": "user", "content": json.dumps({"question": question}, ensure_ascii=False)},
            ],
        )
    if not response.choices:
        return ""
    return response.choices[0].message.content or ""


def query_key(text):
    normalized = unicodedata.normalize("NFKC", text).casefold().strip().rstrip("。.!?;").strip()
    return " ".join(normalized.split())


def normalize_plan(question, raw):
    planned = read_model_json(raw)
    action, queries, reason = (planned.get(key) for key in ("action", "queries", "reason"))
    if (
        action not in ("direct", "decompose")
        or not isinstance(reason, str) or not reason.strip()
        or not isinstance(queries, list) or any(not isinstance(query, str) for query in queries)
    ):
        raise ValueError("查询计划字段无效")
    if action == "direct":
        return {"action": "direct", "queries": [question], "reason": reason.strip()[:256]}

    seen = {query_key(question)}
    cleaned = []
    for query in queries:
        key = query_key(query)
        if key and key not in seen:
            seen.add(key)
            cleaned.append(query.strip())
            if len(cleaned) == MAX_SUBQUERIES:
                break
    if len(cleaned) < 2:
        raise ValueError("没有至少两条有效的不同子查询")
    return {"action": "decompose", "queries": cleaned, "reason": reason.strip()[:256]}


def merge_query_rankings(rankings):
    """按 doc_id 做跨查询 RRF，证据取各路最高名次的命中块。"""
    by_doc, best_ranks, scores = {}, {}, {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, start=1):
            doc_id = hit["doc_id"]
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (RRF_K + rank)
            if doc_id not in best_ranks or rank < best_ranks[doc_id]:
                by_doc[doc_id], best_ranks[doc_id] = hit, rank
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)[:TOP_K]
    return [{**by_doc[doc_id], "query_rrf_score": scores[doc_id]} for doc_id in ranked]


def build_planned_workflow(retriever, strategy, *, workers=MAX_SUBQUERIES, preserve_original=False):
    """编译一次，供 CLI 或同一轮批量评测复用。"""
    if not 1 <= workers <= MAX_SUBQUERIES:
        raise ValueError(f"检索并发须为 1 到 {MAX_SUBQUERIES}")

    def plan_query(state):
        question = state["original_question"]
        started = perf_counter()
        calls = 0
        try:
            if not settings.llm_api_key:
                raise ValueError("项目 .env 缺少 LLM_API_KEY")
            calls = 1
            plan = normalize_plan(question, _request_plan(question))
            if preserve_original and plan["action"] == "decompose":
                plan["queries"] = [question, *plan["queries"][:MAX_SUBQUERIES - 1]]
        except Exception as exc:
            detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            plan = {
                "action": "direct", "queries": [question],
                "reason": "查询规划未通过，回退为原问题",
                "fallback_reason": detail,
            }
        return {"plan": plan, "planner_calls": calls, "planning_ms": _elapsed_ms(started)}

    def retrieve_queries(state):
        started = perf_counter()
        queries = state["plan"]["queries"]
        branch_strategy = strategy
        if len(queries) > 1 and strategy == "hybrid-rerank":
            branch_strategy = "hybrid"

        def search(query):
            branch_started = perf_counter()
            branch = {"query": query, "strategy": branch_strategy}
            try:
                branch.update(status="ok", ranking=retriever.search(query, branch_strategy))
            except Exception as exc:
                branch.update(status="error", ranking=[], error={
                    "stage": getattr(exc, "stage", "retrieval"), "message": str(exc),
                })
            return {**branch, "latency_ms": _elapsed_ms(branch_started)}

        if workers == 1 or len(queries) == 1:
            branches = [search(query) for query in queries]
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(queries))) as pool:
                branches = list(pool.map(search, queries))
        return {"branches": branches, "branches_ms": _elapsed_ms(started)}

    def merge_candidates(state):
        started = perf_counter()
        branches = state["branches"]
        successes = [branch["ranking"] for branch in branches if branch["status"] == "ok"]
        if not successes:
            return {"ranking": [], "merge_ms": _elapsed_ms(started), "error": {
                "stage": "retrieve_queries", "message": "所有检索分支均失败",
            }}
        try:
            if len(branches) == 1:
                ranking = successes[0]
            else:
                ranking = merge_query_rankings(successes)
                if strategy == "hybrid-rerank":
                    ranking = retriever.rerank(state["original_question"], ranking)
            return {"ranking": ranking, "merge_ms": _elapsed_ms(started)}
        except Exception as exc:
            return {"ranking": [], "merge_ms": _elapsed_ms(started), "error": {
                "stage": "merge_candidates", "message": str(exc),
            }}

    graph = StateGraph(PlanningState)
    graph.add_node("plan_query", plan_query)
    graph.add_node("retrieve_queries", retrieve_queries)
    graph.add_node("merge_candidates", merge_candidates)
    graph.add_edge(START, "plan_query")
    graph.add_edge("plan_query", "retrieve_queries")
    graph.add_edge("retrieve_queries", "merge_candidates")
    graph.add_edge("merge_candidates", END)
    return graph.compile()


def run_planned_retrieval(workflow, question):
    state = workflow.invoke({"original_question": question})
    branches = [
        {
            **branch,
            "ranking": ranking_refs(branch["ranking"]),
        }
        for branch in state["branches"]
    ]
    trace = {
        "plan": state["plan"], "queries": state["plan"]["queries"],
        "branches": branches, "retrieval_calls": len(branches), "model_calls": state["planner_calls"],
        "latency_ms": {
            "planning": state["planning_ms"], "branches": state["branches_ms"],
            "merge": state["merge_ms"],
        },
    }
    if "error" in state:
        trace["error"] = state["error"]
    return RetrievalOutcome(state["ranking"], trace)
