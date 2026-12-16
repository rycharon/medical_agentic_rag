# CMedTEB 中文医学知识库 Agentic RAG

基于 **CMedTEB（229,457 篇中文医学文档 / 278,462 个检索分块）** 构建的医学知识库问答系统。采用 **Milvus 稠密向量检索 + Jieba BM25 稀疏检索 + RRF 融合 + BGE Cross-Encoder 精排 + LlamaIndex Workflows 自适应补搜与引文校验**，在保证医疗问答严格基于原文引用、防幻觉兜底的前提下，兼顾高召回与低显存部署（4 GB GPU 可运行）。

## 核心架构

```mermaid
flowchart TD
    U["用户端 (Streamlit / HTTP / SSE)"] --> API["FastAPI 服务层 (api_server.py)\n/health · /api/v1/retrieve · /api/v1/chat · /api/v1/chat/stream"]
    API --> G["医疗安全护栏 & 服务治理\n急危重症提醒 · 超时自动降级 · JSONL 请求日志"]
    G --> WF["LlamaIndex Workflows (CMedTEBAgenticWorkflow)\n路由门控 (强制保留原题分支)"]
    WF --> R1["Milvus 稠密召回\nbge-small-zh-v1.5 + HNSW (M=16, ef=128)\nTop-40"]
    WF --> R2["Jieba BM25 稀疏召回\nSQLite 持久化缓存\nTop-40"]
    R1 --> RRF["RRF 文档融合 (k=60, 40 候选池)"]
    R2 --> RRF
    RRF --> RR["本地 BGE 精排\nbge-reranker-v2-m3 CUDA FP16 + _rerank_lock\n截断 Top-20 / 取 Top-3 证据"]
    RR --> AUDIT{"双轨证据把关"}
    AUDIT -- "Top-1 < 0.55" --> REWRITE["直跳诊断改写 & 1 次增量补搜\n补搜后必经 LLM 复核"]
    AUDIT -- "Top-1 >= 0.55" --> LLM_CHECK["LLM 证据审计\n不足且可查时触发 1 次补搜 (Top-3 未变短路)"]
    REWRITE --> SYNTH["CMedTEBResponseSynthesizer\nJSON 同步 / SSE 流式吐字"]
    LLM_CHECK --> SYNTH
    SYNTH --> VAL["强引文校验 & 兜底输出\n[1][2] 原文区间校验 · 缺口披露 · 医疗免责声明"]
```

1. **语料切块与索引全链路（v2）**
   - **递归语义切块 + 64 Token 重叠**：按换行与句末标点递归切分，正则保护小数点（如 `3.9-6.1mmol/L`），避免生硬截断；
   - **短标题过滤注入**：仅提取首行 `<= 30` 字符的规范标题注入后续分块（覆盖 `48,086` 个切片）进入向量与 BM25 索引（`retrieval_text`），同时严格保留原文 `text` 与字符区间 `[start_index, end_index)` 用于引文回查校验。
2. **两阶段检索与重排**
   - 粗排：`BAAI/bge-small-zh-v1.5`（Milvus `HNSW (M=16, efConstruction=200, ef=128)` / `COSINE`）与 `Jieba + BM25Okapi` 双路各召回 `40` 篇唯一文档，经 `RRF (k=60)` 融合出 `40` 篇进精排；
   - 精排：本地 `BAAI/bge-reranker-v2-m3` 以 **CUDA FP16** 半精度打分（峰值显存约 1.17 GiB），最终返回 Top-20 并取 Top-3 送入生成器。
3. **LlamaIndex Workflows 自适应工作流**
   - 路由门控（强制保留原题分支）→ 解耦召回精排 → **双轨证据把关**（首轮重排最高分 `< 0.55` 时直跳改写补搜、补搜后必经一次 LLM 审计兜底；`>= 0.55` 走完整 LLM 证据审计，不足且可查时触发 1 次增量补搜，Top-3 未变则短路并如实披露 `missing_aspects`）→ 句级 `[1][2]` 引用编号与原文区间强校验。
   - **架构取舍说明**：CMedTEB 由 229,457 篇独立医学科普与问答文本构成，篇间结构化实体关系稀疏；相比强行抽取三元组构建知识图谱（GraphRAG）带来的高构建与维护成本，本项目聚焦“递归切块 + 双路混合召回 + 交叉精排 + 自适应证据审计”，把工程投入集中在可量化验证的召回与防幻觉瓶颈上。

---

## 核心实验结果

### 1. 检索阶段（100 题 `dev` & 634 题 `holdout` 盲测）

| 评测集 | 方案配置 | `nDCG@10` | `Recall@3` | `Recall@20` | `Hit@3` | `Hit@20` | p50 耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` (100 题) | 旧版基线 v1（固定切块 + `base` + 池 20） | 0.4860 | 0.2501 | 0.4873 | 78/100 | 93/100 | 0.43 s |
| `dev` (100 题) | 递归切块/短标题 v2（`base` + 池 20） | 0.4935 | 0.2547 | 0.4842 | 81/100 | 92/100 | 0.73 s |
| `dev` (100 题) | v2 + 40→40 候选池 + `v2-m3` FP16（单轮，`FLAT`） | 0.5437 | 0.2830 | 0.5542 | 86/100 | 94/100 | 1.25 s |
| `dev` (100 题) | **v2 + LlamaIndex Workflows（Agentic）** | **0.5534** | **0.2880** | **0.5625** | **87/100** | **96/100** | 10.37 s |
| `holdout` (634 题) | 旧版单轮基线 v1（`FLAT`） | 0.4692 | 0.2336 | 0.4791 | 482/634 | 564/634 | 1.82 s |
| `holdout` (634 题) | 旧版 v1 LangGraph `agentic`（`FLAT`） | 0.4781 | 0.2399 | 0.4988 | 489/634 | — | 25.10 s |
| `holdout` (634 题) | 新版单轮全集（v2 + 40→40 + `v2-m3` FP16，`FLAT`） | 0.5301 | 0.2695 | 0.5459 | 520/634 | 583/634 | **1.21 s** |
| `holdout` (634 题) | 新版单轮全集（v2 + 40→40 + `v2-m3` FP16，`HNSW ef=128`） | 0.5290 | 0.2691 | 0.5458 | 519/634 | 582/634 | — |
| `holdout` (634 题) | 新版仅路由 `planned`（`HNSW ef=128`） | 0.5279 | 0.2690 | 0.5439 | 519/634 | 582/634 | 4.40 s |
| `holdout` (634 题) | **新版 v2 + LlamaIndex Workflows（`agentic`，`HNSW ef=128`）** | **0.5353** | **0.2721** | **0.5547** | **523/634** | **592/634** | 11.38 s |

> 补充说明：634 题全集 Workflows 的 `Precision@3` 达 **`0.5358`**（v1 基线 `0.4700`），`Hit@20` 覆盖率达 **`93.4%`**（相比 v2 `HNSW` 单轮多命中 **+10 题**、相比 v1 基线多命中 **+28 题**），平均每题仅 `1.33` 次检索、`2.27` 次模型调用，**0 报错**（`40` 题触发 `< 0.55` 低分直跳，`retry_rate = 24.6%`）。

### 2. Milvus 稠密向量索引选型对照（634 题 `holdout`，278,462 条 512 维向量）

| 索引配置 | Milvus 检索 p50 | Milvus 检索 p95 | Dense Top-20 重合度 | 端到端 `hybrid-rerank` `nDCG@10` | `Hit@20` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FLAT`（精确基线） | 105.0 ms | 154.1 ms | 100.0% | 0.5301 | 583/634 |
| `HNSW (M=16, efConstruction=200, ef=64)` | 23.1 ms | 187.2 ms | 98.6% | 0.5277 | 582/634 |
| **`HNSW (M=16, efConstruction=200, ef=128)`** | **5.5 ms** | **7.7 ms** | **99.3%** | **0.5290** | **582/634** |

> 结论：`HNSW (M=16, efConstruction=200, ef=128)` 将 Milvus 向量检索 p50 耗时从 `105.0 ms` 降至 **`5.5 ms`**（约 19 倍加速），同时端到端 `nDCG@10` 仅波动 `0.0011`，因此设为默认索引配置（见 [config.py](config.py)）。

### 3. 端到端生成、引用校验与忠实度（50 题 `holdout` 抽样）

| 架构与模式 | 完整回答率（`ok`） | 系统报错 | 有效引用率 | 带引用覆盖率 | RAGAS `Faithfulness` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 旧版 `single`（v1） | 44% (22/50) | 0 | 100% | 100% | 0.9556 |
| 旧版 LangGraph `agentic` | 34% (17/50) | 4 | 100% | 92% | 0.9446 |
| **新版 LlamaIndex 单轮** | **48% (24/50)** | **0** | **100%** | **100%** | **0.9808** |
| **新版 LlamaIndex Workflows** | **54% (27/50)** | **0** | **100%** | **100%** | **0.9625** |

### 4. FastAPI 服务并发与 SSE 流式压测（4 GB GPU + HNSW + `v2-m3` FP16）

| 压测接口与场景 | 并发度 | 成功 / 样本 | 错误率 / OOM | 吞吐 QPS | 延迟 p50 | 延迟 p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `POST /api/v1/retrieve`（混合+FP16 精排） | `c = 1` | 12/12 | **0%**（0 OOM） | 1.66 | **585.3 ms** | 674.2 ms |
| `POST /api/v1/retrieve`（混合+FP16 精排） | `c = 2` | 12/12 | **0%**（0 OOM） | **1.90** | 1037.3 ms | 1124.0 ms |
| `POST /api/v1/retrieve`（混合+FP16 精排） | `c = 4` | 12/12 | **0%**（0 OOM） | 1.89 | 2112.0 ms | 2173.3 ms |

- `POST /api/v1/chat/stream`（`llamaindex` 流式对话，3 样本）：**3/3 成功**，0 降级、引文校验全通过；首个 `stage` 事件 p50 **`5.25 ms`**，首字延迟 `TTFT` p50 **`6.12 s`**（min `3.21 s`），端到端总耗时 p50 **`8.51 s`**。

---

## 快速启动

> 以下命令以 Windows PowerShell 为例；Linux / macOS 请将 `.\.venv\Scripts\python.exe` 替换为 `.venv/bin/python`（路径分隔符改为 `/`）。

### 1. 环境准备与启动 Milvus
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env  # 填入 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL_ID
docker compose up -d milvus
```
> 如需使用 GPU，请先按本机 CUDA 版本安装 PyTorch 后再执行 `pip install -r requirements.txt`。

### 2. 数据准备与索引构建
从 [PhilipGAQ/CMedTEB](https://huggingface.co/datasets/PhilipGAQ/CMedTEB) 下载检索评测集原始文件（`corpus.jsonl`、`test_queries.jsonl`、`test_qrels.jsonl`）放入 `data/cmedteb/raw/retrieval/`，然后执行切块预处理与 Milvus 建库：
```powershell
.\.venv\Scripts\python.exe -X utf8 data\prepare_cmedteb.py
.\.venv\Scripts\python.exe -X utf8 data\build_cmedteb_index.py --device cuda
```
> 如需快速冒烟验证，可加 `--limit 1000` 构建小样本索引；首次运行精排或建库时会自动从 HuggingFace（或 `.env` 中的 `HF_ENDPOINT` 镜像）缓存所需 BGE 模型。

### 3. 本地问答页（Streamlit）与 API 服务（FastAPI + SSE）
```powershell
# Streamlit 交互问答页
.\.venv\Scripts\python.exe -X utf8 -m streamlit run .\app_cmedteb.py --server.address 127.0.0.1 --theme.base light --theme.primaryColor '#216C5F' -- --device cuda

# FastAPI 服务（提供 /health、/api/v1/retrieve、/api/v1/chat 与 /api/v1/chat/stream SSE 流式接口）
.\.venv\Scripts\python.exe -X utf8 api_server.py --device cuda --host 127.0.0.1 --port 8000
```
打开 [本地问答页](http://127.0.0.1:8501) 或 [FastAPI 接口文档](http://127.0.0.1:8000/docs)。首次提问会初始化 BM25、向量模型和重排模型，后续提问复用已加载资源；CLI 交互入口为 [main_cmedteb.py](main_cmedteb.py)。

### 4. 常用评测与测试命令
```powershell
# 全量单元测试
.\.venv\Scripts\python.exe -X utf8 -m pytest tests/

# 检索评估（dev / holdout）
.\.venv\Scripts\python.exe -X utf8 -m eval.evaluate_cmedteb_retrieval --strategy hybrid-rerank --split holdout --device cuda

# Agentic 路由与低分直跳补搜评估（支持 --split holdout 与 --resume 断点续跑）
.\.venv\Scripts\python.exe -X utf8 eval\evaluate_cmedteb_agentic_retrieval.py --split dev --device cuda

# 50 题端到端生成与 RAGAS 忠实度评估
.\.venv\Scripts\python.exe -X utf8 eval\evaluate_cmedteb_llamaindex.py --mode agentic --strategy hybrid-rerank --limit 50 --device cuda

# FastAPI 并发检索（1/2/4 并发）与 SSE 流式 TTFT 压测（需先启动 api_server.py）
.\.venv\Scripts\python.exe -X utf8 eval\benchmark_api.py --concurrency 1,2,4 --requests 12 --stream-samples 3
```

---

## 项目资料

- [需求与验收范围](docs/cmedteb_agentic_rag/01_REQUIREMENTS.md)
- [技术设计](docs/cmedteb_agentic_rag/02_TECHNICAL_DESIGN.md)
- [分阶段实施计划](docs/cmedteb_agentic_rag/03_IMPLEMENTATION_PLAN.md)
- [检索优化消融实验记录](docs/cmedteb_agentic_rag/04_RETRIEVAL_OPTIMIZATION_EXPERIMENTS.md)
- [LlamaIndex Workflows 迁移与重构记录](docs/cmedteb_agentic_rag/05_LLAMAINDEX_MIGRATION.md)
- [检索 Miss-Case 逐题归因分析](docs/cmedteb_agentic_rag/06_RETRIEVAL_MISS_CASE_ANALYSIS.md)
- [LangGraph 版本归档与复现命令](archive/langgraph_cmedteb_rag/README.md)
- [MedQA 教材 RAG 归档与复现命令](archive/medqa_textbook_rag/README.md)
