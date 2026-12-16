"""CMedTEB 医学知识库的本地 Streamlit 问答页。"""

import argparse
from contextlib import ExitStack
from threading import Lock
from time import perf_counter
from weakref import finalize

import streamlit as st

from config import settings
from rag_modules.cmedteb_retriever import PREPARED_DIR, open_cmedteb_retriever
from rag_modules.qa_pipeline import run_qa

STRATEGY = "hybrid-rerank"
MODE_LABELS = {
    "agentic": "LlamaIndex Workflows Agentic（推荐）",
    "llamaindex": "LlamaIndex 单轮引擎",
    "single": "原生单轮基线（对照）",
}
STAGE_LABELS = {
    "planning": "查询规划", "branches": "首轮检索", "merge": "合并与重排",
    "retrieval": "检索流程合计", "generation": "回答生成",
    "planning_ms": "路由规划", "retrieval_ms": "LlamaIndex 召回", "rerank_ms": "BGE 重排",
    "evidence_check_ms": "证据自检", "rewrite_ms": "缺口改写",
    "retry_retrieval_ms": "增量补搜与重排", "generation_ms": "大模型生成", "total_ms": "端到端总耗时",
}
STOP_LABELS = {
    "single_pass": "单轮直出",
    "evidence_sufficient": "首轮证据充分",
    "gap_not_searchable": "缺失信息无法从知识库补查",
    "evidence_unchanged": "前三段原文及顺序相同，复用首轮判断",
    "retry_budget_used": "已用完一次补搜预算",
    "no_evidence": "首轮无可检查的证据",
    "error": "证据检查失败",
    "first_round_error": "首轮检索失败",
    "empty_query": "模型未找到有用的补充查询",
    "duplicate_query": "补充查询与已查问题重复",
    "rewrite_error": "补充查询生成失败",
    "retrieve_retry_error": "补搜失败，保留首轮结果",
    "merge_retry_error": "合并失败，保留首轮结果",
    "empty_results": "补搜无结果，保留首轮结果",
}

PAGE_STYLE = """
<style>
  .stApp {
    background: #F2F6F8;
    color: #162E43;
    font-family: "Microsoft YaHei UI", "PingFang SC", system-ui, sans-serif;
  }
  [data-testid="stHeader"] { background: #F2F6F8; }
  [data-testid="stSidebar"] { background: #E6F0EF; border-right: 1px solid #CEDDDC; }
  [data-testid="stMainBlockContainer"], [data-testid="stAppViewBlockContainer"] {
    max-width: 56rem;
    padding-top: 3.75rem;
  }
  .cmedteb-header {
    border-inline-start: 5px solid #3A9A84;
    border-radius: .45rem;
    background: #162E43;
    padding: clamp(1.15rem, 3vw, 2rem);
    color: #FFFFFF;
  }
  .cmedteb-header h1 {
    color: #FFFFFF;
    font-family: "STZhongsong", "Songti SC", SimSun, serif;
    font-size: clamp(1.9rem, 4vw, 2.85rem);
    line-height: 1.25;
    margin: 0 0 .45rem;
    padding: 0;
  }
  .cmedteb-header p { color: #DCE8EF; margin: 0; line-height: 1.6; }
  [data-testid="stForm"], [data-testid="stExpander"] details { background: #FFFFFF; }
  [data-testid="stExpander"] summary { border-inline-start: 3px solid #267664; }
  [data-testid="stText"], [data-testid="stText"] p, [data-testid="stText"] pre {
    color: #162E43;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    line-height: 1.7;
    font-family: "Microsoft YaHei UI", "PingFang SC", system-ui, sans-serif;
  }
  button:focus-visible, summary:focus-visible { outline: 2px solid #216C5F; outline-offset: 2px; }
  @media (max-width: 640px) {
    [data-testid="stMainBlockContainer"], [data-testid="stAppViewBlockContainer"] {
      padding-inline: 1rem;
    }
  }
</style>
"""


class RetrievalResources:
    """一次加载检索资源，串行使用共享的本地推理模型。"""

    def __init__(self, retriever):
        self.retriever = retriever
        self.lock = Lock()
        self.llama_workflow = None
        self.llama_engine = None

    def query_llamaindex(self, question):
        with self.lock:
            if self.llama_engine is None:
                from rag_modules.cmedteb_llama_engine import build_cmedteb_query_engine

                self.llama_engine = build_cmedteb_query_engine(self.retriever, strategy=STRATEGY)
            return self.llama_engine.query_dict(question)

    def query_agentic_workflow(self, question):
        with self.lock:
            if self.llama_workflow is None:
                from agent.cmedteb_llama_workflow import build_agentic_workflow

                self.llama_workflow = build_agentic_workflow(
                    self.retriever, STRATEGY, preserve_original=True
                )
            from agent.cmedteb_llama_workflow import run_agentic_workflow

            return run_agentic_workflow(self.llama_workflow, question)

    def retrieve(self, question, mode):
        with self.lock:
            if mode == "single":
                return self.retriever.search(question, STRATEGY)
            raise ValueError(f"不支持的 retrieve 模式：{mode}")


@st.cache_resource(show_spinner=False, max_entries=1)
def load_resources(device, dataset_stamp):
    """按设备和准备产物版本缓存检索资源。"""
    with ExitStack() as stack:
        retriever, _ = stack.enter_context(open_cmedteb_retriever((STRATEGY,), device=device))
        resources = RetrievalResources(retriever)
        finalize(resources, stack.pop_all().close)
    return resources


def dataset_stamp():
    stats = ((PREPARED_DIR / name).stat() for name in ("manifest.json", "retrieval_units.jsonl"))
    return tuple((stat.st_mtime_ns, stat.st_size) for stat in stats)


def duration(milliseconds):
    return f"{milliseconds:,.0f} ms" if milliseconds < 1000 else f"{milliseconds / 1000:.1f} 秒"


def show_source(item):
    st.caption(
        f"文档 {item['doc_id']} · 分块 {item['chunk_id']} · "
        f"字符 [{item['start_index']}, {item['end_index']})"
    )
    st.text(item["text"])


def show_result(result):
    trace = result["trace"]
    st.subheader("回答")
    st.caption(f"{MODE_LABELS.get(trace['mode'], trace['mode'])} · 本轮 {duration(result['elapsed_ms'])}")
    st.text(result["question"])

    status = result["status"]
    if status == "insufficient_evidence":
        st.info("现有证据不足以完整回答。")
    elif status == "citation_error":
        st.warning("回答的引用未通过校验。")
    elif status != "ok":
        st.error("本次问答未完成。")
    if error := trace.get("error"):
        code = f" · HTTP {error['http_status']}" if "http_status" in error else ""
        st.text(f"{error['stage']} · {error['message']}{code}")
    if result["answer"]:
        st.text(result["answer"])
    if invalid := trace.get("invalid_citation_numbers"):
        st.text(f"无法定位的引用编号 {'、'.join(map(str, invalid))}")

    if result["citations"]:
        st.subheader("引用原文")
        for item in result["citations"]:
            with st.expander(f"[{item['number']}] 文档 {item['doc_id']}"):
                show_source(item)


def show_retry(trace):
    retry = trace["retry"]
    st.markdown("**证据检查**")
    for check in trace["evidence_checks"]:
        label = "首轮" if check["round"] == "initial" else "补搜后"
        decision = {
            "error": "检查失败",
            "no_evidence": "无候选可检查",
            "skipped_low_rerank_score": "重排低分直跳补搜",
        }.get(check["status"])
        if decision is None:
            decision = "充分" if check.get("sufficient") else "不足"
        st.text(f"{label} · {decision} · {duration(check['latency_ms'])}")
        if check.get("error"):
            st.text(check["error"])
        for gap in check.get("missing_aspects", []):
            st.text(f"• {gap}")

    st.markdown("**补搜**")
    st.text("执行 1 次" if retry["attempted"] else "未执行")
    st.text(STOP_LABELS.get(trace["stop_reason"], trace["stop_reason"]))
    if error := retry.get("error"):
        st.text(f"{error['stage']} · {error['message']}" if isinstance(error, dict) else error)
    if not retry["attempted"]:
        return
    st.text(retry["query"])
    if "rewrite_ms" in retry and "latency_ms" in retry:
        st.caption(f"改写 {duration(retry['rewrite_ms'])} · 检索与合并 {duration(retry['latency_ms'])}")
    first = {item["chunk_id"] for item in trace["first_round_ranking"][:3]}
    added = [item for item in trace["evidence"] if item["chunk_id"] not in first]
    if not added and retry["status"] == "ok":
        st.caption("前三段沿用首轮分块。")
    for item in added:
        with st.expander(f"补搜后新入前三 · 文档 {item['doc_id']}"):
            show_source(item)


def show_trace(trace):
    first, second = st.columns(2)
    first.metric("检索次数", trace.get("retrieval_calls", 1))
    second.metric("模型调用", trace.get("model_calls", 1))

    framework = trace.get("framework")
    if framework in ("llamaindex", "llamaindex-workflows"):
        if framework == "llamaindex-workflows":
            st.markdown("**LlamaIndex Workflows 事件流**")
            st.caption("架构：Workflow (@step) ➔ BaseRetriever ➔ BaseNodePostprocessor ➔ OpenAILike")
            if plan := trace.get("plan"):
                st.markdown("**首轮路由规划**")
                st.caption("拆解查询（保留原题）" if plan["action"] == "decompose" else "原题直查")
                st.text(plan["reason"])
                if fallback := plan.get("fallback_reason"):
                    st.text(f"规划回退　{fallback}")
            if branches := trace.get("branches"):
                for branch in branches:
                    st.text(branch["query"])
                    state = "完成" if branch["status"] == "ok" else "失败"
                    st.caption(f"{state} · {duration(branch['latency_ms'])}")
                    if error := branch.get("error"):
                        st.text(f"{error['stage']} · {error['message']}")
            if "retry" in trace and trace.get("evidence_checks"):
                show_retry(trace)
        else:
            st.markdown("**LlamaIndex 流水线明细**")
            st.caption("引擎架构：BaseRetriever ➔ NodePostprocessor ➔ OpenAILike Synthesizer")

        if ranking := trace.get("ranking"):
            st.markdown("**Top 命中候选**")
            for r in ranking[:3]:
                score_str = f"分数 {r['score']:.4f}" if isinstance(r.get("score"), (int, float)) else ""
                st.caption(f"Rank {r['rank']} · 文档 {r['doc_id']} · 块 {r['chunk_id']} · {score_str}")
        if timings := trace.get("timings"):
            with st.expander("各阶段耗时拆解", expanded=True):
                for stage, elapsed in timings.items():
                    st.text(f"{STAGE_LABELS.get(stage, stage)} · {duration(elapsed)}")
        return

    st.markdown("**首轮查询**")
    if plan := trace.get("plan"):
        st.caption("拆解查询" if plan["action"] == "decompose" else "原题直查")
        st.text(plan["reason"])
        if fallback := plan.get("fallback_reason"):
            st.text(f"规划回退　{fallback}")
    if branches := trace.get("branches"):
        for branch in branches:
            st.text(branch["query"])
            state = "完成" if branch["status"] == "ok" else "失败"
            st.caption(f"{state} · {duration(branch['latency_ms'])}")
            if error := branch.get("error"):
                st.text(f"{error['stage']} · {error['message']}")
    else:
        for query in trace.get("queries", []):
            st.text(query)

    if "retry" in trace:
        show_retry(trace)
    with st.expander("阶段耗时"):
        for stage, elapsed in trace.get("latency_ms", {}).items():
            st.text(f"{STAGE_LABELS.get(stage, stage)} · {duration(elapsed)}")


def submit_question(question, mode, device):
    if not question.strip():
        st.warning("请输入要查的问题。")
        return
    st.session_state.pop("last_result", None)
    if not settings.llm_api_key:
        st.error("项目 .env 中缺少 LLM_API_KEY。")
        return
    try:
        with st.spinner("正在加载检索资源，首次构建 BM25 索引时需要等待…"):
            resources = load_resources(device, dataset_stamp())
    except Exception as exc:
        st.error("检索资源初始化失败，请检查 Milvus、分块文件与模型缓存。")
        st.text(f"{type(exc).__name__} · {exc}")
        return

    started = perf_counter()
    with st.spinner("正在查找证据并生成回答…"):
        if mode == "agentic":
            result = resources.query_agentic_workflow(question)
        elif mode == "llamaindex":
            result = resources.query_llamaindex(question)
        else:
            result = run_qa(
                question, lambda query: resources.retrieve(query, mode), strategy=STRATEGY, mode=mode
            )
            result["elapsed_ms"] = (perf_counter() - started) * 1000
    st.session_state["last_result"] = result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=settings.device, help="BGE 推理设备，例如 cuda 或 cpu")
    args = parser.parse_args()

    st.set_page_config(page_title="CMedTEB 医学知识库", layout="wide", initial_sidebar_state="auto")
    st.markdown(PAGE_STYLE, unsafe_allow_html=True)
    st.markdown(
        '<header class="cmedteb-header">'
        "<h1>CMedTEB 医学知识库</h1>"
        "<p>查阅中文医学资料，展开回答引用的原文。语料含在线医学咨询文本。</p>"
        "</header>",
        unsafe_allow_html=True,
    )

    with st.form("cmedteb_question"):
        question = st.text_area("问题", placeholder="例如：气虚体质的定义是什么？", height=112)
        mode = st.radio("检索模式", tuple(MODE_LABELS), format_func=MODE_LABELS.__getitem__, horizontal=True)
        st.caption("提交后，问题和入模证据会由项目配置的模型接口处理。")
        submitted = st.form_submit_button("检索并回答", type="primary")
    if submitted:
        submit_question(question, mode, args.device)

    result = st.session_state.get("last_result")
    if result:
        show_result(result)
    with st.sidebar:
        st.subheader("检索记录")
        if result:
            show_trace(result["trace"])
        else:
            st.caption("提交问题后可查看查询、证据检查和耗时。")


if __name__ == "__main__":
    main()
