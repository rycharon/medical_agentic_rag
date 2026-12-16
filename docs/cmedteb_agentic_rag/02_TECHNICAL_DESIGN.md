# CMedTEB 中文医学知识库 Agent 技术栈、架构与实现方案

系统以 CMedTEB 做数据和评测底座，以固定的混合检索作为基线。Agent 的主要职责是**在检索前规划查哪些内容**，然后**在证据有缺口时决定是否补搜一次**。CLI、评测和 Web 界面使用同一个数据与问答接口。

## 1. 技术栈

| 层次 | 第一版选型 | 职责 |
|---|---|---|
| 数据与配置 | Python、JSONL、Pydantic | 导入 CMedTEB，统一标识、配置和模型输出格式。 |
| 向量召回 | Sentence Transformers、`BAAI/bge-small-zh-v1.5`、Milvus、Docker Compose | 以同一模型编码语料和查询，使用 512 维向量和 COSINE 检索。 |
| 关键词召回 | Jieba、`rank-bm25` | 复用中文分词和 BM25，从同一语料版本找字面匹配的资料。 |
| 融合与重排 | RRF、`BAAI/bge-reranker-base` | 对齐文档 ID、融合排名，按配置对融合候选做重排。 |
| 模型调用 | Qwen、现有 OpenAI 兼容客户端 | 生成检索计划、判断证据、改写查询及生成回答。 |
| 编排与展示 | LangGraph、Streamlit | 管理条件分支、补搜预算和阶段记录，展示答案、引用与轨迹。 |
| 评测 | Python 检索评测脚本、RAGAS | 根据官方相关性标签计算检索指标，从入模文档与回答估算忠实度。 |

共用检索模块接受调用方指定的 Milvus 集合、返回字段和 BM25 分块文件。CMedTEB 接入时使用独立集合和数据适配层，复用分词、RRF、BGE 重排和模型调用。`app.py` 当前属于早期入口，因此第一版以 `app_cmedteb.py` 作为独立演示入口。[现有向量检索](../../rag_modules/dense_retriever.py) · [BM25](../../rag_modules/sparse_retriever.py) · [RRF](../../rag_modules/hybrid_retriever.py) · [BGE 重排](../../rag_modules/reranker.py)

## 2. 总体架构

```mermaid
flowchart LR
    D["CMedTEB 语料"] --> P["数据准备与 ID 校验"]
    P --> V["BGE 向量和 Milvus"]
    P --> B["Jieba 和 BM25"]
    V --> K["search_kb"]
    B --> K
    Q["CLI 或 Streamlit"] --> G["LangGraph 检索规划"]
    G --> K
    K --> M["文档归并、融合、按需重排"]
    M --> E["证据判断"]
    E -->|"可补查且有预算"| R["根据缺口改写一次"]
    R --> K
    E -->|"足够或预算结束"| A["回答或说明缺口"]
    A --> U["回答、引用和文档原文"]
    M --> T["排名与逐题轨迹"]
    U --> T
    F["CMedTEB 查询和 qrels"] --> S["离线评测"]
    T --> S
```

完整 `agentic` 模式使用图中的全部路径。`single` 从原问题进入检索，`planned` 增加规划。两种对照模式完成候选选择后直接进入共用生成步骤。

## 3. 数据契约

数据集卡公开了 734 条**检索测试查询**。`retrieval/corpus.jsonl` 是知识库，`retrieval/test_queries.jsonl` 是查询输入，`retrieval/test_qrels.jsonl` 含 `qid/docid/relevance`。下载时记录仓库 revision，准备脚本把三份文件的 ID 统一为字符串，核对标注里的查询和文档都能回查。评测以已发布的相关性标注为准。[CMedTEB 文件与字段](https://huggingface.co/datasets/PhilipGAQ/CMedTEB#layout)

| 对象 | 最少字段 | 约定 |
|---|---|---|
| 文档 | `doc_id`、`text` | `doc_id` 沿用数据集。正文用于原文展示。额外来源字段按原数据保留。 |
| 检索单元 | `doc_id`、`chunk_id`、`text` | 先统计 BGE 分词后的长度。短文档可直接是一条检索单元。长文档若切分，用独立 `chunk_id` 关联父 `doc_id`，保留原文区间。 |
| 检索结果 | `doc_id`、`chunk_id`、`text`、`rank`、各路分数 | 各路先按 `doc_id` 归并，保留该路排名最高的块及其命中文本，再对文档做融合和评分。 |
| 评测数据 | `query_id`、`question`、`doc_id`、`relevance` | 检索和生成读取问题文本。评测程序持有关联标注，模型的规划、检查和提示词使用运行时检索结果。 |

## 4. 检索策略

1. 建库时把同一批检索单元交给 Milvus 和 BM25。首次验收比对文档总数、唯一 ID 和向量维度，确保同版本重复执行可复用集合。
2. 单条查询的混合检索按**向量 Top‑20 + BM25 Top‑20 → RRF 取 Top‑20**完成。复用现有 RRF 的 `k=60` 作为初始参数。`bm25`、`dense`、`hybrid`、`hybrid-rerank` 是四组可切换的检索实验。
3. 多查询时，每条子查询先走同一检索策略的召回部分。按每条查询的文档排名再做一次 RRF，按 `doc_id` 去重，输出最多 20 个最终候选。单查询直接保留原序。`hybrid-rerank` 在最终合并后，统一用**原始问题**对最多 20 条候选重排。
4. 普通问答、检索规划和完整 Agent 实验选择同一套固定检索策略。评测保留完整 Top‑20 排名。生成使用最多 Top‑3。这样能分别检查宽召回与模型真正使用的证据。

## 5. LangGraph 状态和动作

| 节点 | 输入与输出 | 跳转规则 |
|---|---|---|
| `plan_query` | 原问题 → `action=direct/decompose`、`queries`、简短说明 | 单一问题走原查询。比较或多要点问题最多生成 3 条检索查询，其中每条都应指向明确要点。空项、重复项和格式错误经过程序清理。无有效拆解时查原问题。 |
| `retrieve_queries` | 每条查询 → 有序候选和耗时 | 多查询在同一节点内限并发检索，按规划顺序收集结果。首轮调试可串行验证数据一致性。 |
| `merge_candidates` | 各条查询候选 → 最终候选及入模前三 | 合并时按 `doc_id` 去重，按配置统一重排。保留每条分支的原始候选供评测回放。 |
| `check_evidence` | 原问题及当前 Top‑3 → `sufficient`、`supporting_doc_ids`、`missing_aspects` | 通过结构化输出表达证据缺口，由程序校验 ID 和类型。证据足够则答题。仍有可补查缺口且重检预算可用时进入改写。 |
| `rewrite_query` | 原问题和证据缺口 → 一条补充查询 | 保留原问题约束，避免把猜测作为搜索事实。空查询或重复查询直接结束补搜。有效查询最多执行一次，保留首轮候选，与补搜候选合并。 |
| `answer` | 原问题和实际选中的证据 → 答案、引用和状态 | 程序验证引用编号并返回原文。完成补搜仍缺依据时，输出有依据的部分和缺失项。 |

状态至少包含 `original_question`、`planned_queries`、`retry_query`、`round_candidates`、`final_ranking`、`evidence`、`missing_aspects`、`retry_count` 和 `events`。初始最多执行 3 条检索查询，补搜只发出 1 条，全程最多 4 次 `search_kb` 调用。重检次数由代码控制。并行只发生在首轮拆解后的有界检索中。[LangGraph 状态与条件分支](https://docs.langchain.com/oss/python/langgraph/graph-api#conditional-edges)

模型计划解析失败时走原问题。证据评估失败时记录该节点错误，用已检索到的资料和共用提示词完成能够支持的内容。数据库或生成接口完全失败时，返回对应错误状态；全部检索完成但资料不足时返回证据不足状态。

## 6. 共用问答接口和界面

建议在 `rag_modules/qa_pipeline.py` 暴露一个共用入口，输入 `question`、`mode` 和检索配置，输出以下字段。

- `status` 和 `answer`，用来呈现成功回答、证据不足或运行错误。
- `citations`，每条含引用编号、`doc_id`、实际入模原文和可用出处。引用号通过程序映射到本次候选，界面可以展开回查。
- `trace`，包含计划查询、重检原因、首轮及最终文档 ID、检索和模型调用次数、各阶段耗时。轨迹只展示可核对的动作及证据缺口。

Streamlit 展示答案和引用原文，并折叠显示检索轨迹。CLI 和评测调用同一入口，避免页面逻辑和离线实验各做一份。

## 7. 评测设计

| 比较 | 控制条件 | 指标和逐题记录 |
|---|---|---|
| 四组检索基线 | 相同语料与题集，使用文档级排名 | nDCG@10 为主，补 Recall@3、Recall@20、检索延迟。 |
| `single` 对 `planned` | 固定检索策略、排序、生成模型、提示词和入模预算 | 测查询规划对文档排名和前三证据的影响，同时记录额外查找次数。 |
| `planned` 对 `agentic` | 复用相同规划与查询执行方式 | 测证据判断与定向重检这一组改动。报告无命中变有命中、有命中变无命中的题数、重检比例和耗时。 |
| 生成侧同题对照 | 固定评审模型，在同一批查询上评分 | RAGAS Faithfulness、作答覆盖率、引用定位成功率。记录评审失败和缺证回答，支持逐题核对。 |

排名指标使用 `final_ranking`。入模证据命中另按 `evidence` 同 `qrels` 比较，证据不足而停住时如实保留空或部分证据。这样能识别是排序改善了，还是 Agent 有更多题选择结束。对模型调用报告平均次数，对延迟报告 P50/P95。基线和增强的优劣以实测对照结果为准。[CMedTEB 官方指标](https://aclanthology.org/2026.acl-long.916.pdf) · [RAGAS 指标说明](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)

[需求和验收范围](01_REQUIREMENTS.md) · [分阶段实现路径](03_IMPLEMENTATION_PLAN.md)
