# 7 个医疗 RAG 开源项目与中文教材 RAG 的对比

整理于 2026-11-20。对照范围为 7 个 GitHub 仓库。数据来源和示例配置来自各项目文档，关键调用路径以公开源码核对。本轮是静态调研，性能数字沿用各自的原始口径。

## 1. 对比基准　当前中文医学教材 RAG

**业务背景**　面向教材学习和知识查询。开放题输出教材支持的解释及可回查原文的引用，MedQA 选择题用于离线对照。

**数据**　以 MedQA 中文汇总教材 `all_books.txt` 为知识库。切块上限为 500 字符，目标重叠为 80 字符，过滤后有 40,641 块。块元数据保留 `chunk_id`、来源文件及原文字符区间 `[start_index, end_index)`。MedQA 开发集 3,375 题、测试集 3,408 题，题库答案用于评分。

**技术栈**　Python、`bge-small-zh-v1.5`、Milvus（512 维，`FLAT + COSINE`）、Jieba、`rank-bm25`、RRF、BGE Reranker、OpenAI 兼容生成接口。已有命令行问答和 Python 评测脚本。Streamlit、共用问答模块和开放题批量评测在实施计划中。

**实现路线与状态**

- 离线建库已跑通。教材清洗 → 切块与原文区间校验 → BGE 向量化 → Milvus。BM25 从同一份过滤后的教材块文件构建，以 `chunk_id` 对齐向量结果。
- 开放题 CLI 当前用纯向量 Top‑3。为入模教材块编号，生成答案，并输出块 ID、来源文件和字符区间。
- 选择题评测支持闭卷、纯向量、向量加 BGE 重排、BM25 + 向量 + RRF、混合加选项。混合模式两路各取 Top‑20，融合后取 Top‑3。选项感知仅改向量查询文本。
- 五组共同完成的 96 道开发题中，闭卷答对 91 道，纯向量和重排各 86 道，原混合 89 道，混合加选项 87 道。已做 9 道错题的人工证据对照。开放题的证据召回、必答点覆盖和引用支持度仍待形成可复跑的基线。

[实施方案](MEDICAL_RAG_IMPLEMENTATION_PLAN.md) · [开放题入口](../main.py) · [选择题评测](../eval/evaluate.py) · [人工证据对照](../eval/medqa_manual_evidence_dev9_20261119.log)

## 2. 七个项目逐项拆解

### 2.1 `yolo-hyl/medical-rag`

**业务背景**　可配置的中文医疗问答工程，覆盖单轮问答、多轮会话、检索工具调用和评测。仓库提供数据标注、入库、检索和服务入口。

**数据**　文档提供 Huatuo‑QA 及其采样示例。对于 QA 记录，入库代码把问题作为摘要字段，并把「问题 + 答案」作为完整检索文本；对于文献记录，摘要和正文分开。RAGAS 示例读取 `data/eval/new_qa_200.jsonl` 中的 `new_question` 与 `answer`。

**技术栈**　Python、LangChain、LangGraph、Milvus、LangSmith、RAGAS、FastAPI。嵌入、生成和检索配置可切换，文档列出 OpenAI 兼容接口、Ollama 等接入选项。

**实现路线**

1. 将原始 QA 或文献转换为统一文档。根据字段生成正文稠密向量、摘要稠密向量和正文稀疏向量，可使用自管词表或 Milvus 原生 BM25。
2. 查询时对配置指定的向量字段发出召回请求，由 Milvus 执行多路检索与 RRF 或加权融合。
3. 基础问答直接把检索结果交给模型。Agent 模式将本地库和网页搜索封装为工具，记录检索结果，生成后检查答案是否与证据一致。
4. 匹配生成结果与参考答案，将问题、回答、检索上下文和参考答案送入 RAGAS，计算回答相关性、忠实度、上下文召回和精度。

**与当前项目的对比**　两者都做稠密与稀疏融合。该项目的多字段检索在 Milvus 内完成，你的 BM25 和 RRF 在 Python 应用层完成。对你最有用的是 `RagEvaluate.py` 的接口设计。可以让开放题评测一次拿到问题、答案、实际送入模型的教材块和引用，再用人工证据标注核对。若测试 Milvus 原生 BM25，应固定教材块和题集，单独衡量迁移收益。

[仓库](https://github.com/yolo-hyl/medical-rag) · [文档入库](https://github.com/yolo-hyl/medical-rag/blob/main/src/MedicalRag/core/IngestionPipeline.py) · [多路检索](https://github.com/yolo-hyl/medical-rag/blob/main/src/MedicalRag/core/KnowledgeBase.py) · [Agent 流程](https://github.com/yolo-hyl/medical-rag/blob/main/src/MedicalRag/agent/SearchGraph.py) · [评测代码](https://github.com/yolo-hyl/medical-rag/blob/main/src/MedicalRag/rag/RagEvaluate.py) · [评测入口](https://github.com/yolo-hyl/medical-rag/blob/main/scripts/05_eval_rag.py)

### 2.2 `honeyandme/RAGQnASystem`

**业务背景**　以疾病知识图谱为事实源的医疗问答应用，适合处理疾病属性、症状关系、检查关系等结构化问题。

**数据**　使用 OpenKG 的疾病数据，入库脚本读取 `data/medical_new_2.json`。README 记录约 4.4 万实体、31 万关系，并给出实体识别数据准备方法。

**技术栈**　Python、Neo4j、py2neo、BERT 系 NER、Ollama、Streamlit。

**实现路线**

1. 从疾病 JSON 抽取实体、属性和关系，写入 Neo4j。
2. NER 从用户问题提取医学实体，Ollama 模型按预定义类别识别意图。README 列出了 16 类意图。
3. `intent_router.py` 将模型输出映射为固定查询动作，`kg_client.py` 按动作执行 Cypher，拿到属性或关联实体。
4. 将图查询结果整理成上下文，交给模型生成文本，Streamlit 展示对话。README 所列 F1 衡量的是 **NER**，端到端问答质量需另行评测。

**与当前项目的对比**　它的检索结果是图中的事实，你的检索结果是可回查的教材段落。这个仓库能指导你实现一条结构化检索支路。采用条件是存在一批明确需要关系或属性查询的题，以及可维护的实体和关系数据。教材解释可以继续沿用正文证据链。

[仓库](https://github.com/honeyandme/RAGQnASystem) · [图谱构建](https://github.com/honeyandme/RAGQnASystem/blob/main/build_up_graph.py) · [意图路由](https://github.com/honeyandme/RAGQnASystem/blob/main/intent_router.py) · [图查询](https://github.com/honeyandme/RAGQnASystem/blob/main/kg_client.py)

### 2.3 `Lin-A1/MediGraphRAG`

**业务背景**　面向医学教育，按主题和知识点生成医学试题。系统构建知识图谱来支持选题、找相关知识和生成题目。

**数据**　仓库公开了从医学考试题抽取的知识点与实体关系，例如 `knowledge.json` 和 `graph.json`，并列出医疗书籍资源。公开文档对考试题的说明以加工流程和样例为主。

**技术栈**　Python、Neo4j、FAISS、BGE 中文嵌入、MetaGPT、Ollama。文档中的本地模型示例包含 Qwen2.5 和 DeepSeek‑R1，部分实现通过 LangChain 的 Ollama 接口调用模型。

**实现路线**

1. 从现成医学试题提取知识点，再抽取实体和关系，写入 Neo4j。
2. 为实体或可检索知识建立 FAISS 索引。输入主题后先匹配语义相近的知识条目，再按匹配到的 ID 回图中查关联知识。
3. 将知识交给 MetaGPT 的工作流，由出题相关角色产生试题和解释。项目脚本还演示生成后继续校验。

**与当前项目的对比**　它生产练习题，你的 MedQA 题是用来测系统的。可以借它的出题流程扩展一个「从教材段落生成自测题」功能，用源教材块作为每道生成题的依据。后续仍可用独立保留题验收检索和作答，分别保留教材来源、生成题和评测题的 ID。

[仓库](https://github.com/Lin-A1/MediGraphRAG) · [构建流程](https://github.com/Lin-A1/MediGraphRAG/blob/main/docx/process.md) · [FAISS 与 Neo4j 检索](https://github.com/Lin-A1/MediGraphRAG/blob/main/utils/generate.py) · [出题角色](https://github.com/Lin-A1/MediGraphRAG/blob/main/agent/questionGenerator.py)

### 2.4 `0010Grent/MedGraphRAG`

**业务背景**　多轮问诊和分诊流程演示。界面展示对话、证据和执行轨迹，后端根据已获得的信息选择追问、检索或回答。

**数据**　数据说明列出 **Chinese-medical-dialogue-data** 与 **Zhongjing（仲景）**，并将 **MedDG** 用于医疗对话生成评测。原始数据与完整向量库需按仓库指引准备，仓库提供处理和入库脚本。

**技术栈**　Python、FastAPI、LangGraph、LangChain、DeepSeek API、Chroma、BCEmbedding 向量与可选 BCE Reranker、SQLite、React 19、TypeScript、Vite。

**实现路线**

1. 清洗并合并医疗对话数据，分块、向量化、写入 Chroma。检索层先召回候选，再按配置决定是否 BCE 重排。
2. LangGraph 首先做输入安全检查，再更新会话槽位，规划本轮是追问、直接结束当前流程还是检索。
3. 检索节点调用应用内的 RAG 接口，回答节点整理结果和证据编号，最后将本轮状态写入 SQLite。
4. 前端展示会话、证据和节点轨迹。公开测试覆盖状态机追踪和接口契约。

**与当前项目的对比**　其主检索链路用 **Chroma 向量召回，按配置可选 BCE 重排**，图用于编排应用节点。最适合借鉴的是节点状态和可观测性。你可以把状态缩减为原问题、当前查询、证据 ID、缺口及重检次数，用来验证一次定向重检能否补齐证据。问诊槽位和多轮分诊属于这个仓库的业务要求。

[仓库](https://github.com/0010Grent/MedGraphRAG) · [数据说明](https://github.com/0010Grent/MedGraphRAG/blob/main/data/README.md) · [RAG 核心](https://github.com/0010Grent/MedGraphRAG/blob/main/app/rag/rag_core.py) · [LangGraph 工作流](https://github.com/0010Grent/MedGraphRAG/blob/main/app/agent/graph.py) · [轨迹测试](https://github.com/0010Grent/MedGraphRAG/blob/main/tests/test_agent_graph_trace.py) · [检索接口测试](https://github.com/0010Grent/MedGraphRAG/blob/main/tests/test_rag_retrieve_contract.py)

### 2.5 `AnAcretiondisk9986/ClinMedAgent-RAG`

**业务背景**　本地医学教材检索与证据定位。用户或 Agent 查询教材时，可看到书名、原书页码、章节和证据原文。

**数据**　面向用户自行导入的医学教材 PDF。优先提取 PDF 文字层，扫描页可使用可选 OCR。按页组织证据块，并保存书籍、章节、页码、块 ID 和本地相对路径。

**技术栈**　Python、PyMuPDF、SQLite / FTS5 中文字符二元组、可选 Ollama 嵌入与重排、CLI、本地 Web、MCP stdio、JSON Lines Bridge。

**实现路线**

1. 导入教材，识别可提取文字的 PDF 页面，按页解析与建索引。用相对路径关联原书，并校准可识别的原书页码。
2. 查询先做书名或缩写匹配、题型识别和关键词构造。按书限定范围后，用 FTS5 找词法候选。可选向量后端对词法候选做有界重排。
3. 遇到选择题或对比题，构造多条查询并合并证据。程序去除重复段落，并限制同一书页能占用的证据名额。证据包保留题目、搜索结果和可回查的原文。
4. CLI、Web 和 MCP 共用书库。MCP 的检索工具可直接列出原文证据，问答工具提供证据包，由调用方继续组织答案。

**与当前项目的对比**　两者都以教材原文可追溯为目标。这个仓库掌握 PDF 的书籍和页码结构，你的汇总 TXT 已经能精确定位到文件字符区间。第一版可以先把这些现有字段用于原文展示和工具返回。按书筛选与纸书页码展示需要能核对的原始分书文件或页码映射。检索方面，你有独立的 BM25 与向量候选；该项目的可选向量排序在词法候选之后执行。

[仓库](https://github.com/AnAcretiondisk9986/ClinMedAgent-RAG) · [书库与检索](https://github.com/AnAcretiondisk9986/ClinMedAgent-RAG/blob/main/medical_rag/library.py) · [查询构造](https://github.com/AnAcretiondisk9986/ClinMedAgent-RAG/blob/main/medical_rag/qa.py) · [MCP 工具](https://github.com/AnAcretiondisk9986/ClinMedAgent-RAG/blob/main/medical_rag/mcp_server.py)

### 2.6 `xiangqian12345678/qwen3-medical-rag`

**业务背景**　以 Qwen3 医疗知识问答为场景的分阶段实战工程。仓库按数据处理、词库、向量索引、知识图谱、单轮与多轮 RAG、Agent 和完整文本问答流程分目录组织，适合追踪各组件怎样逐步接入。

**数据**　文档规定 PDF、TXT、JSONL 等输入格式，清洗和标注后输出标准化 JSONL。Milvus 建库入口读取 `output/annotation`，图谱构建入口读取 `data/graph` 的文档。公开说明以处理流程、字段和目录为主，复现具体业务场景时需按格式准备对应语料。

**技术栈**　Python、LangChain、LangGraph、Milvus、Neo4j。支持 Qwen3 等生成模型，README 列出 Ollama、DashScope 和 OpenAI 兼容接入，以及 BGE‑M3 等嵌入选项。BM25 词库构建使用中文分词，排序阶段支持 Cross‑Encoder，网络检索是可配置的召回来源。

**实现路线**

1. 统一文档格式并清洗、标注主题和关键词，构建 BM25 词库。将标注数据写入 Milvus 的稠密与稀疏索引。另有脚本从文本提取知识并写入 Neo4j。
2. 单轮 RAG 模块封装知识库、检索器和生成链。多轮入口分别加载模型、Milvus 与图谱配置，初始化 `DialogueAgent`。
3. `DialogueAgent` 先判断是否追问，再按开关执行查询改写、多查询、子问题拆分、上位概念查询或生成假想答案。假想答案用于扩展检索查询。
4. 召回节点可并行调用 Milvus、Neo4j 和网页搜索。随后按配置执行相关性过滤、冗余去除和重排，再将筛选出的文档交给模型作答。

**与当前项目的对比**　它把多路来源和多种查询增强编排到同一流程。你的项目用固定的中文教材、题集和 Top‑3 预算，更适合衡量每个改动带来的实际收益。可以借它的**查询增强、召回、过滤、重排模块边界**，针对已确认的漏召题分别比较原查询、简短改写和 HyDE。只有新方法能把关键教材块送进 Top‑3，才值得接进共用问答流程。

[仓库](https://github.com/xiangqian12345678/qwen3-medical-rag) · [Milvus 入库](https://github.com/xiangqian12345678/qwen3-medical-rag/blob/main/3.%E7%B4%A2%E5%BC%95%E6%9E%84%E5%BB%BA/run_build_index.py) · [图谱构建](https://github.com/xiangqian12345678/qwen3-medical-rag/blob/main/4.%E7%9F%A5%E8%AF%86%E5%9B%BE%E8%B0%B1/run_create_graph.py) · [Agent 编排](https://github.com/xiangqian12345678/qwen3-medical-rag/blob/main/9.%E6%96%87%E6%9C%ACRAG%E6%A0%87%E5%87%86%E4%BA%A7%E5%93%81/dialogue_agent.py) · [多源召回](https://github.com/xiangqian12345678/qwen3-medical-rag/blob/main/9.%E6%96%87%E6%9C%ACRAG%E6%A0%87%E5%87%86%E4%BA%A7%E5%93%81/integrated_recall.py)

### 2.7 `fangkai00/Medical-RAG-QA-System`

**业务背景**　面向医学指南、专家共识与研究文献的文档问答。用户可以在 Streamlit 提问，也可以通过 CLI 批处理，输出回答与来源。

**数据**　知识库输入为医学 PDF 及其解析后的 Markdown。`sources.csv` 记录文件名、显示名称和内容域，清单包含中国干眼临床诊疗专家共识、原发性肝癌诊疗指南和医学文献。批量入口读取示例问题，可指定文本、数值、布尔值或列表等输出类型。

**技术栈**　Python、MinerU 或 Docling、LangChain 文本切分器、tiktoken、FAISS、Jieba + BM25、RRF、可选 LLM / Jina 重排、Streamlit。示例配置通过 DashScope 使用 Qwen 嵌入与生成模型。

**实现路线**

1. 将 PDF 解析为 Markdown。切分器优先按页边界创建父块，缺少页标记时按约 2,000 token 合成父块，再切成约 500 token 的子块并保留父文本。
2. 用子块建立全局及分域的 FAISS、BM25 索引。问答时识别内容域和答案类型，据此选库和提示词。识别失败时可走全局检索。
3. 向量和 BM25 分别匹配子块。启用 Small‑to‑Big 时，两路可返回子块所属的父页或父块并按页去重，再用 RRF 融合。混合重排配置还可对融合候选做重排。
4. 把检索上下文交给模型回答，返回对应来源。`Pipeline` 提供纯向量、混合、混合加重排三种预设，CLI 和 Streamlit 可复用。

**与当前项目的对比**　两者都做向量与 BM25 融合。这个仓库利用 PDF 页和文档域组织上下文，你的现有语料是汇总 TXT，可直接利用已保存的原文字符区间做轻量回填。如果错例显示题目需要的前提被切到相邻块，可以用同一条检索结果，对照「只给命中子块」和「补同章节的相邻原文」，比较必答要点覆盖和引用支持度。合成父块的编号用于内部定位，纸书页码需要有可核对的页标记。

[仓库](https://github.com/fangkai00/Medical-RAG-QA-System) · [语料清单](https://github.com/fangkai00/Medical-RAG-QA-System/blob/main/data/medical_data/sources.csv) · [父子分块](https://github.com/fangkai00/Medical-RAG-QA-System/blob/main/src/text_splitter.py) · [分域路由](https://github.com/fangkai00/Medical-RAG-QA-System/blob/main/src/intent_router.py) · [混合召回](https://github.com/fangkai00/Medical-RAG-QA-System/blob/main/src/retrieval.py) · [问答预设](https://github.com/fangkai00/Medical-RAG-QA-System/blob/main/src/pipeline.py)

## 3. 对照当前项目后的取舍

| 你的待完成项或决策 | 最适合参考的仓库 | 可以直接落到项目里的做法 |
|---|---|---|
| 开放题证据评测 | `yolo-hyl/medical-rag` | 补全 `eval/eval_pipeline.py`，逐题保存问题、Top‑20 候选排名、实际入模的 Top‑3、回答、引用和人工参考要点。为要点标注证据块 ID，分别计算 Recall@20、Recall@3，并核查引用是否支持回答。 |
| 引用与原文展示 | `AnAcretiondisk9986/ClinMedAgent-RAG` | 共用问答模块返回证据列表，前端按引用编号展示原文和出处。首版用现有块 ID、来源文件和字符区间即可实现。 |
| 统一问答与工具接口 | `AnAcretiondisk9986/ClinMedAgent-RAG` | 把「问题或检索词 → 教材块列表」收敛成一个只读接口。返回正文、排名和来源，CLI、评测、Web 和将来的 Agent 共享这组字段。 |
| 查询分解与一次重检 | `0010Grent/MedGraphRAG`、`xiangqian12345678/qwen3-medical-rag` | 用人工定位过的漏召题对照原查询、简短改写和 HyDE，每次只切换一种改写。记录召回证据、触发原因和耗时。确认有效后，用 LangGraph 编排有限重检。 |
| 同章节上下文回填 | `fangkai00/Medical-RAG-QA-System` | 用已定位的文本块做检索单元，通过原文区间补相邻内容。固定上下文预算，比较必答点覆盖与引用支持度。 |
| 图谱和新的应用功能 | `honeyandme/RAGQnASystem`、`Lin-A1/MediGraphRAG` | 图谱实验用需要明确实体关系的题评测。教材自测题生成可作为另一个入口，记录每题所依据的原文，并用独立题集验收。 |

目前最值得先落地的是 **开放题评测 → 共用问答返回结构 → 原文展示**。这三步能把现有的建库、选择题实验和字符区间连成可演示的教材问答。等证据评测能指出具体失败位置，再决定投入证据门控、HyDE、图谱或多步重检。[当前实施顺序](MEDICAL_RAG_IMPLEMENTATION_PLAN.md)
