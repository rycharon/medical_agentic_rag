# CMedTEB 医疗 Agentic RAG 架构重构：归档 LangGraph 并全面迁移至 LlamaIndex Workflows

> **版本**：v2.0（方案 B：Adaptive Agentic RAG）  
> **日期**：2026-12-08  
> **核心资产状态**：保留 CMedTEB Milvus 向量索引、SQLite BM25 倒排索引、本地 BGE-Reranker 模型；旧版 LangGraph 代码及对比评测脚本已完整归档至 [archive/langgraph_cmedteb_rag/README.md](../../archive/langgraph_cmedteb_rag/README.md)。

---

## 一、 架构迁移背景与问题纠偏

在 CMedTEB 医疗知识库检索实践中，初版基于 **LangGraph** 构建了 `plan_query -> retrieve_queries -> check_evidence -> rewrite_query` 状态机。结合 100 题检索消融与 50 题 Holdout 生成评测（日志：`20261122T110758238234Z_holdout_generation`），我们定位了原版 Agentic 流水线的三处核心问题：

1. **盲目拆解诱发语义漂移**：医疗复合问题拆成独立子词后丢失交叉限定，Holdout 50 题完整回答率从单轮 `22/50` 降至 `19/50`（`planned`）。
2. **证据自检过度保守与无效循环**：`check_evidence` 容易误判并触发重写，最终 `agentic` 完整回答率进一步降至 `17/50`，且产生 `4/50` 执行异常。
3. **前期 LlamaIndex 雏形尚不完整**：2026-11-23 建立的初版 [cmedteb_llama_engine.py](../../rag_modules/cmedteb_llama_engine.py) 虽提供了 `CustomQueryEngine` 单轮引擎，但 LLM 仍直连 OpenAI SDK、重排逻辑耦合在 Retriever 内、`CMedTEBLlamaWorkflow` 仅两步线性运行且未接入主入口。

本次重构按 **方案 B（基于 `llama-index-workflows` 的自适应 Agentic RAG）** 完成落地：既保留自主规划与闭环补搜能力，又针对上述痛点做了架构级纠偏。

---

## 二、 归档与新架构设计

### 1. LangGraph 版本归档

旧版实现已迁移至 `archive/langgraph_cmedteb_rag/`（保留独立可复现包路径与单元测试）：
- `agent/cmedteb_workflow.py`、`agent/cmedteb_evidence.py`（CMedTEB LangGraph 状态图）
- `agent/{nodes,prompts,state,tools,workflow}.py`、`app.py`（早期 3C 骨架）
- `eval/evaluate_cmedteb_agent.py`、`tests/test_cmedteb_evidence.py`

### 2. LlamaIndex Workflows 核心链路

```mermaid
flowchart TD
    Q(["StartEvent(question)"]) --> Router["@step route_and_plan<br/>门控路由：单概念直查 / 多要点拆解(强制保留原题)"]
    Router -->|"PlannedEvent(queries)"| Retrieve["@step retrieve_and_rerank<br/>CMedTEBLlamaRetriever(hybrid) + RRF + CMedTEBLlamaReranker(原题精排)"]
    Retrieve -->|"CandidatesReadyEvent"| Check["@step check_evidence<br/>校准版证据充分性审计 (Top-3)"]
    Check -->|"sufficient 或不可补查"| Synth["@step synthesize_answer<br/>CMedTEBResponseSynthesizer (OpenAILike + 引文校验)"]
    Check -->|"NeedRewriteEvent (max_retries=1)"| Rewrite["@step rewrite_query<br/>针对 missing_aspects 生成补充查询"]
    Rewrite -->|"RewriteReadyEvent"| Retry["@step retrieve_retry<br/>增量检索 + 与首轮合并重排 + Top-3 变化门控"]
    Retry -->|"Top-3 变化"| Check
    Retry -->|"Top-3 未变化或失败"| Synth
    Synth --> Out(["StopEvent(result + trace)"])
```

### 3. 核心模块职责与纠偏点

| 模块 | 实现位置 | 关键职责与优化 |
| :--- | :--- | :--- |
| **LLM 适配器** | [cmedteb_llama_engine.py](../../rag_modules/cmedteb_llama_engine.py) (`create_llama_llm`) | 使用 `llama-index-llms-openai-like` (`OpenAILike(is_chat_model=True)`) 统一同步/异步对话与 JSON 解析 |
| **召回器** | [cmedteb_llama_engine.py](../../rag_modules/cmedteb_llama_engine.py) (`CMedTEBLlamaRetriever`) | 继承 `BaseRetriever`，`hybrid-rerank` 下仅执行 `hybrid` 召回，将重排严格交给下游 Postprocessor |
| **精排器** | [cmedteb_llama_engine.py](../../rag_modules/cmedteb_llama_engine.py) (`CMedTEBLlamaReranker`) | 继承 `BaseNodePostprocessor`，独立执行 BGE Cross-Encoder 重排、写入 `rerank_score` 并统计真实重排耗时 |
| **合成与校验** | [cmedteb_llama_engine.py](../../rag_modules/cmedteb_llama_engine.py) (`CMedTEBResponseSynthesizer`) | 使用 `OpenAILike` 驱动作答，支持 `missing_aspects` 缺口披露及 `[1][2]` 原文区间校验 |
| **单轮引擎** | [cmedteb_llama_engine.py](../../rag_modules/cmedteb_llama_engine.py) (`CMedTEBQueryEngine`) | 继承 `CustomQueryEngine`，提供标准单轮基准对比 |
| **Agentic 工作流** | [cmedteb_llama_workflow.py](../../agent/cmedteb_llama_workflow.py) (`CMedTEBAgenticWorkflow`) | 基于 `llama-index-workflows` + Pydantic `AgenticState`；拆解强制保留原题、增量合并重排、Top-3 未变短路跳过二次 LLM 审查 |

---

## 三、 双轨触发升级与全量验收结果（2026-12-09 更新）

1. **低分直跳补搜 + 审计兜底机制**：
   - 在 [cmedteb_llama_workflow.py](../../agent/cmedteb_llama_workflow.py) 中新增 `DEFAULT_LOW_RERANK_SCORE_THRESHOLD = 0.55`：当 `hybrid-rerank` 首轮 `top1 < 0.55` 时跳过首轮确认性 LLM 审计并直接进入 `rewrite_query` 补搜，补搜合并后无论 Top-3 是否变动均回到 `check_evidence` 完成一次完整 LLM 审计兜底；当 `top1 >= 0.55` 时保留首轮完整审计防高分硬负例，若补搜后 Top-3 未变则按 `evidence_unchanged` 短路。
2. **50 题端到端生成、引用校验与 RAGAS 忠实度对照（`holdout` 抽样）**：

| 对比组 | 完整回答（`ok`） | 拒答/缺口 | 系统报错 | 引用有效率 | 带引用覆盖率 | RAGAS `Faithfulness`（配对题数） | 端到端 P50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 旧版 `single`（v1） | 22/50 (44%) | 28/50 | 0 | 100% (131/131) | 100% | 0.9556 (39/46) | 生成 11.74 s |
| 旧版 LangGraph `agentic` | 17/50 (34%) | 29/50 | 4 | 100% (126/126) | 92% | 0.9446 (39/46) | 生成 13.50 s |
| **新版 `llamaindex` 单轮** | **24/50 (48%)** | 26/50 | **0** | **100% (133/133)** | **100%** | **0.9808 (43/50)** | **9.65 s** |
| **新版 `agentic` Workflows** | **27/50 (54%)** | **23/50** | **0** | **100% (137/137)** | **100%** | **0.9625 (43/50)** | **23.21 s** |

- 结果日志：[新版单轮生成](../../eval/results/cmedteb/20261209T063930Z_llamaindex_llamaindex_hybrid-rerank/summary.json) · [新版 Agentic 生成](../../eval/results/cmedteb/20261209T065743Z_llamaindex_agentic_hybrid-rerank/summary.json) · [新版 RAGAS 忠实度](../../eval/results/cmedteb/20261209T080004729665Z_holdout_llamaindex_faithfulness/summary.json)
- 完整回答率较旧版 LangGraph `agentic` 从 `34%` 提升至 `54%`（系统报错清零，有效引用 100%），同时 RAGAS 忠实度稳定在 `96.25% ~ 98.08%`。

3. **复现命令**：
```powershell
# 1) 100 题检索阶段对比（planned vs agentic vs single）
.\.venv\Scripts\python.exe -X utf8 eval\evaluate_cmedteb_agentic_retrieval.py --split dev --device cuda

# 2) 50 题端到端生成 + 引用校验对比
.\.venv\Scripts\python.exe -X utf8 eval\evaluate_cmedteb_llamaindex.py --mode llamaindex --strategy hybrid-rerank --limit 50 --device cuda
.\.venv\Scripts\python.exe -X utf8 eval\evaluate_cmedteb_llamaindex.py --mode agentic --strategy hybrid-rerank --limit 50 --device cuda

# 3) 50 题 RAGAS 忠实度配对评分
.\.venv\Scripts\python.exe -X utf8 eval\evaluate_cmedteb_faithfulness.py --llamaindex-dir eval\results\cmedteb\20261209T063930Z_llamaindex_llamaindex_hybrid-rerank --llamaindex-dir eval\results\cmedteb\20261209T065743Z_llamaindex_agentic_hybrid-rerank
```
