# 3C 数码智能导购与售后合规 Agentic GraphRAG 系统 (ecommerce_agentic_rag)

本项目专为 **AI Agent 开发工程师（实习/校招）** 打造，对标一线大厂工业级知识检索与合规质检标准。基于 **LangGraph 自主反思状态机** + **Neo4j 知识图谱推理** + **Milvus 2.5 密集向量检索** + **BM25 硬件词表分词** + **BGE-Reranker 交叉编码精排** 构建。

---

## 一、 项目背景与解决的核心业务痛点

传统的 Naive RAG 在电商（尤其是 3C 数码硬件与售后合规）场景下存在两大致命缺陷：
1. **跨硬件多跳拓扑推理缺陷（语义检索无法替代图推理）**：例如当用户询问“*我买了 i7-14700KF，选这款华硕 B760 主板，配海韵 850W 电源能带得动 RTX 4080S 吗？需要换机箱吗？*”，传统的向量相似度无法理解 CPU 插槽（LGA1700）、主板供电、显卡功耗（TDP 320W）与机箱显卡限长之间的网状约束关系。
2. **售后政策与条款判责的幻觉与遗漏（违规承诺引发法律风险）**：例如“*显卡拆封通电玩了2天想7天无理由退货*”或“*电源过载导致主板烧毁的保修界定*”，如果模型产生事实幻觉或漏召回细则，会导致售后违规承诺。

本项目通过 **二级检索漏斗（Dual-Level 图KV + Milvus + BM25 -> RRF -> BGE-Reranker -> Top-N 父文档回填）** 配合 **LangGraph 双闭环状态机**，实现结构化图推理与高准确度事实合规审核。

---

## 二、 系统架构与工作流设计

### 1. 3C 数码与售后合规图谱本体设计 (Ontology)

```mermaid
erDiagram
    PRODUCT ||--o{ SPEC_ITEM : "HAS_SPEC (具备参数/接口)"
    PRODUCT }o--|| CATEGORY : "BELONGS_TO_CATEGORY (所属品类)"
    PRODUCT }o--|| BRAND : "MADE_BY (所属品牌)"
    PRODUCT }o--o{ PRODUCT : "COMPATIBLE_WITH (兼容/推荐搭配)"
    PRODUCT }o--o{ PRODUCT : "REQUIRES_POWER (电源功率需求)"
    PRODUCT }o--o{ POLICY_RULE : "GOVERNED_BY (适用售后/质保条款)"
    BRAND ||--o{ POLICY_RULE : "PROVIDES_WARRANTY (品牌专属售后政策)"

    PRODUCT {
        string nodeId PK "唯一ID (如 prod_gpu_4070)"
        string name "商品名称"
        string category "显卡/CPU/主板/电源/散热"
        string brand "品牌"
        int price "参考售价"
        string specs "核心规格字典"
        string warrantySummary "质保摘要"
    }
    SPEC_ITEM {
        string nodeId PK
        string name "LGA1700 / PCIe4.0 / 750W"
        string specType "插槽/供电/功耗"
    }
    POLICY_RULE {
        string nodeId PK
        string name "7天无理由退货 / 个人送保 / 烧毁拒保"
        string policyType "退换货 / 质保 / 价保"
        string condition "触发条件与例外说明"
    }
```

### 2. LangGraph 动态双闭环状态机控制流

```mermaid
flowchart TD
    START(["用户提问 Query"]) --> PLAN["1. analyze_and_route 节点<br/>(单次LLM调用：意图识别、复杂度/风险判定、实体提取、受控GraphQuery)"]
    
    PLAN --> EXEC["2. retrieve_evidence 节点<br/>(根据路由调度双擎)"]
    
    subgraph Engines["检索底座与二级漏斗"]
        direction TB
        E1["混合检索 (Milvus向量+1跳邻居 / BM25 / 图KV)<br/>→ 防同源刷分 RRF 粗排 → BGE-Reranker 精排 → Top-N 父文档回填"]
        E2["图结构深度推理 (Neo4j 多跳遍历 / shortestPath 兼容路径)"]
    end
    
    EXEC --> Engines
    Engines --> CRIT["3. critique_retrieval 节点<br/>(检索质量自省：相关性/充分性评分，诊断缺失维度)"]
    
    CRIT --> COND1{"信息充分 OR<br/>达到最大重试(2次)?"}
    COND1 -- "否 (信息不足)" --> REFINE["4. refine_query 节点<br/>(针对缺失维度改写 Query)"]
    REFINE --> EXEC
    
    COND1 -- "是 (进入生成)" --> GEN["5. generate_answer 节点<br/>(基于证据生成带 [Doc-N] 引用角标的回答)"]
    GEN --> HALLU["6. check_hallucination 节点<br/>(后置忠实度校验：核对100%有据可查、无越界承诺)"]
    HALLU --> COND2{"通过幻觉校验?"}
    COND2 -- "通过" --> END_NODE(["结束并返回完整思考轨迹"])
    COND2 -- "发现幻觉/违规 (重试1次)" --> GEN
```

---

## 三、 本地代码与规范文件目录

```text
ecommerce_agentic_rag/
├── README.md                  # 本文档：架构全景、图谱设计与开发路线图
├── .env.example               # 独立环境变量模板（配置 API Key 与数据库端口）
├── .gitignore                 # Git 忽略规范（排除 .venv、数据卷、私钥等）
├── requirements.txt           # 生产级依赖锁清单
├── docker-compose.yml         # Neo4j 5.18 (+APOC) + Milvus 2.5 容器编排文件
├── config.py                  # 全局配置中心（Pydantic Settings 强类型校验）
├── main.py                    # 终端交互入口（支持多轮对话与思考轨迹打印）
├── app.py                     # Streamlit 可视化演示前端
│
├── data/                      # 数据资产规范目录
│   ├── seed_data_generator.py # 3C电商种子数据生成器（规格书、售后条款）
│   ├── raw/                   # 原始结构化商品/政策 JSON
│   ├── docs/                  # 待切分 Markdown 政策与评测长文本
│   └── cypher/                # Neo4j 约束与 Schema 初始化脚本
│
├── rag_modules/               # 混合检索与重排核心层
│   ├── dense_retriever.py     # Milvus 密集向量检索（支持 Parent-Child 父子分块）
│   ├── sparse_retriever.py    # BM25 稀疏检索（Jieba 3C 专名词典）
│   ├── hybrid_retriever.py    # 双路混合检索与防刷分 RRF 算法
│   ├── reranker.py            # BGE-Reranker 交叉编码器语义精排
│   ├── milvus_index_construction.py # 向量批量入库与标量索引构建
│   ├── graph_indexing.py      # 图数据批量导入与节点关系索引
│   └── graph_rag_retrieval.py # 受控 Cypher 多跳图谱检索
│
├── agent/                     # LangGraph 智能体决策层
│   ├── state.py               # AgentState 显式状态定义（Query、实体、文档、审核结果）
│   ├── prompts.py             # 提示词仓库（意图路由、Query 改写、幻觉审核）
│   ├── nodes.py               # 状态机节点实现函数
│   ├── tools.py               # 封装后的 RAG / Graph 检索工具调用接口
│   └── workflow.py            # LangGraph 状态图编译与双闭环组装
│
├── eval/                      # 自动化评测套件
│   ├── eval_pipeline.py       # LlamaIndex 评估器（Faithfulness, Relevancy）
│   └── eval_dataset.json      # 评测基准题库（含 3C 多跳与反事实 Query）
│
└── tests/                     # 测试工程
    └── test_smoke.py          # 模块级端到端冒烟测试
```

---

## 四、 六步渐进式手把手开发路线图 (Step-by-Step Roadmap)

| 步骤 | 阶段目标 | 涉及文件 | 掌握的核心知识点与面试回答策略 |
| :--- | :--- | :--- | :--- |
| **Step 1** | **项目脚手架与 3C 种子数据构建** | `config.py`, `.env.example`, `docker-compose.yml`, `data/seed_data_generator.py` | 1. 3C 硬件与售后本体（Ontology）的节点/边 ID 编码体系。<br>2. 如何生成结构化 CSV 与非结构化 Markdown。 |
| **Step 2** | **本地基础设施启动与 Cypher 单查询优化** | `data/cypher/init_schema.cypher`, `rag_modules/graph_data_preparation.py` | 1. Docker Compose 编排 Neo4j 与 Milvus。<br>2. 优化原项目循环 4000+ 次的 N+1 查询为单条聚合 Cypher。 |
| **Step 3** | **向量库构建与三路混合检索 + Rerank 漏斗** | `milvus_index_construction.py`, `graph_indexing.py`, `reranker.py`, `hybrid_retriever.py` | 1. Milvus 2.5 HNSW 向量索引与 1 跳邻居扩展。<br>2. 防同源刷分的 RRF 算法 + BGE-Reranker 交叉精排 + Top-N 父文档回填。 |
| **Step 4** | **受控图推理引擎（多跳遍历与最短路径）** | `rag_modules/graph_rag_retrieval.py` | 1. 自然语言转受控 GraphQuery（防止 LLM 裸写 Cypher 报错）。<br>2. 实现 `shortestPath` 跨硬件兼容链路与子图结构序列化。 |
| **Step 5** | **LangGraph 6 节点双闭环状态机** | `agent/state.py`, `agent/prompts.py`, `agent/workflow.py`, `main.py` | 1. **检索闭环**：单次调用完成路由/提词 $\rightarrow$ 检索 $\rightarrow$ 质检 $\rightarrow$ 诊断式改写重试。<br>2. **生成闭环**：严格 `[Doc-N]` 引用生成 $\rightarrow$ 后置幻觉合规校验。 |
| **Step 6** | **量化消融评测（LlamaIndex）与 Streamlit 看板** | `eval/eval_pipeline.py`, `app.py` | 1. 自动化跑出 Naive vs Hybrid vs Agentic GraphRAG 的指标对比表格（可直接写入简历）。<br>2. 可视化呈现思考链与证据溯源。 |
