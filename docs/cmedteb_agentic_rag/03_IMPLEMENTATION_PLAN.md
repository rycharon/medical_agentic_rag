# CMedTEB 中文医学知识库 Agent 分阶段实现路径

从当前 `medical_agentic_rag` 的项目根目录开始。**首版交付为 Streamlit 问答页面和自动评测报告。** 在同一仓库内归档 MedQA 专用代码、数据和实验记录，保留共用检索能力。CMedTEB 使用独立数据目录、Milvus 集合、CLI 和页面入口。`single`、`planned`、`agentic` 的定义见架构文档。[技术设计](02_TECHNICAL_DESIGN.md)

## 1. 实施顺序

| 阶段 | 主要工作 | 可验收产物 |
|---|---|---|
| 0 | 归档 MedQA，分离专用入口和通用模块 | 归档目录、旧路径映射和复查说明 |
| 1 | 标准化已到位的 CMedTEB 数据，生成检索单元和评测切分 | 数据清单、检索单元、查询切分和可重跑的数据脚本 |
| 2 | 建两路索引，跑四组纯检索基线 | 索引、逐题文档排名、nDCG 与 Recall 指标 |
| 3 | 完成固定单轮问答和引用 | `single` 模式、可回查原文的 CLI |
| 4 | 实现 LangGraph 检索规划 | `planned` 模式，支持原题直查和有界并行子查询 |
| 5 | 增加证据判断和一次定向重检 | `agentic` 模式，有触发、补搜和终止轨迹 |
| 6 | 接入 Streamlit，完成三组对照 | 可演示的问答页面、逐题 JSONL 和评测汇总 |

## 2. 阶段 0　归档 MedQA 并保留复现路径

MedQA 老实验的原始文件、分块和逐题日志已归档到 `archive/medqa_textbook_rag/`。路径映射和离线复查命令见归档说明。[MedQA 归档说明](../../archive/medqa_textbook_rag/README.md)

| 对象 | 处理方式 |
|---|---|
| MedQA 专用入口 | 归档原 `main.py`、`eval/evaluate.py`，以及 `prepare_medqa.py`、`prepare_textbooks.py`、`filter_textbook_chunks.py` 和 `build_textbook_index.py`。 |
| 语料和历史记录 | 归档 MedQA 原始教材、题库、`data/processed/medqa`、`data/processed/textbooks`、教材实验脚本、MedQA 评测日志及旧方案说明。归档入口说明对应的数据版本和启动方式。 |
| 共用层 | 保留配置加载、Docker Compose、向量模型加载、Milvus 查询、Jieba 分词、BM25、RRF、BGE 重排和模型调用。把检索集合、输入文件和返回字段做成参数。 |
| Milvus 集合 | 保留旧教材集合供复查。CMedTEB 使用独立集合、数据清单和建库入口。 |

1. 梳理旧脚本通过 `PROJECT_DIR`、`DATA_DIR`、绝对导入和相对路径读取的文件。归档入口显式使用归档数据根目录，共用模块由项目根加载。
2. 为旧索引中的 `source_file` 建立旧路径到归档文件的映射。旧索引的 `chunk_id` 和字符区间用于原文复查。
3. 移动已核对的文件后，检查相关文档链接和命令。读一条旧评测题，用已知教材块的字符区间核对原文。Milvus 可用时再复查一次旧集合检索。

**验收标准**要求旧日志可查，归档入口能读旧题库，旧引用能定位原文。CMedTEB 的原始数据目录可独立使用。[旧评测入口](../../archive/medqa_textbook_rag/eval/evaluate.py) · [现有教材方案](../../archive/medqa_textbook_rag/docs/MEDICAL_RAG_IMPLEMENTATION_PLAN.md)

## 3. 阶段 1　接入数据

**进度已核对。** 三份原始文件已放入 `data/cmedteb/raw/retrieval/`。本地解析得到 **229,457 篇文档、734 条查询和 329,578 条相关性标注**。标注里的查询和文档 ID 均能回查，每条查询至少有一条正例。[原始语料](../../data/cmedteb/raw/retrieval/corpus.jsonl) · [测试查询](../../data/cmedteb/raw/retrieval/test_queries.jsonl) · [相关性标签](../../data/cmedteb/raw/retrieval/test_qrels.jsonl)

**阶段 1 已完成。** 34,801 篇文档被拆分，共生成 274,643 个检索单元。独立重新编码后，最长输入含特殊标记为 512 token，最长正文为 2,212 个 UTF-8 字节。准备清单记录原文件的 SHA-256、BGE tokenizer 版本和切分参数。[准备脚本](../../data/prepare_cmedteb.py) · [准备清单](../../data/cmedteb/prepared/manifest.json) · [项目划分](../../data/cmedteb/prepared/splits.json)

1. 将原始文档的 `id` 映射为 `doc_id`，查询的 `id` 映射为 `query_id`，同时规范化 `qid` 和 `docid`。所有 ID 统一用字符串。脚本检查空正文、重复 ID、缺失引用、重复或冲突标注，以及没有相关文档的查询，遇到异常时输出对应 ID。[CMedTEB 文件布局](https://huggingface.co/datasets/PhilipGAQ/CMedTEB#layout)
2. 使用现有 BGE 的分词器判断长度。抽查 5,000 篇语料时，**806 篇超过 512 token**。短文保留完整正文，长文首版按约 **448 个正文 token、64 个 token 重叠**切分，并确保加特殊标记后的实际输入在模型限制内。记录 `chunk_id`、父 `doc_id`、正文及原文字符区间。每条检索单元都校验实际 token 数和 UTF‑8 字节数。
3. 在 `data/cmedteb/prepared/` 输出 `documents.jsonl`、`retrieval_units.jsonl`、`queries.jsonl`、`qrels.jsonl`、`manifest.json` 和 `splits.json`。清单记录来源地址或可确认的 revision、原文件 SHA‑256、原文档数、分块数、模型标识及切分参数。检索链读取语料，评测端读取 `qrels`。
4. 按查询 ID 排序，再用固定种子 `42` 从 734 条查询划出 **100 条开发题和 634 条验收题**，把两份 ID 写入切分清单。用开发题选择检索策略和调整提示词，冻结后再跑验收题。报告标明这是项目切分及实际评测题数。

**验收结果。** 所有检索单元的字符区间均与原文匹配，按区间去除重叠后可完整还原正文。所有 qrels 均能回查，734 条查询都有正例。固定种子给出的 100 条开发题和 634 条验收题无交集，合并后覆盖全部查询。两次全量运行生成的六份文件分别具有相同的 SHA-256。

## 4. 阶段 2　搭建检索并跑基线

**本机建库环境。** Milvus 2.5.14 可连接，RTX 3050 Ti Laptop GPU 有 4 GB 显存。样本试跑使用 PyTorch 2.6.0 CPU 版，全量向量导入使用 PyTorch 2.5.1 的 CUDA 11.8 构建。

1. 新增 `data/build_cmedteb_index.py`，复用现有批处理和 Milvus 写入方式，索引到独立 CMedTEB 集合。配置中记录集合、模型、检索单元文件和数据版本。原始语料有 **1,178 篇超过旧文本字段的 4,096 字节**。新集合根据准备后的检索单元设置文本字段上限，并在写入前按 UTF‑8 字节数校验。[现有建库脚本](../../archive/medqa_textbook_rag/data/build_textbook_index.py) · [Milvus 字符串字段说明](https://milvus.io/docs/v2.5.x/string.md)
2. 先取约 **1,000 个检索单元**测试编码和写库，再跑全量。记录使用设备、批大小、每秒编码量、写入量和内存占用，估算全量耗时。确需提速时再配置 CUDA，并确认 PyTorch 能识别显卡后重新测同一批样本。小样本用于验证入库和测速，全量基线用完整语料。

   **千块试跑已完成。** 固定种子 42 从全量单元均匀抽取 1,000 块，写入独立样本集合。CPU 8 线程、批大小 16，编码 9.27 块/秒，upsert 请求 345.39 块/秒，整轮耗时 172.9 秒，Python 进程峰值工作集约 766 MiB。按编码和 upsert 吞吐粗估，全量约 8.5 小时，端到端耗时还包括查库、刷盘和索引构建。样本的 1,000 条记录都通过向量维度、归一化和原文区间回读核对。开发题 `1030` 的相关文档 `180342` 排在第 1。重跑复用了全部 1,000 条记录，写入 0 条。[建库脚本](../../data/build_cmedteb_index.py) · [试跑记录](../../data/cmedteb/index_runs/cmedteb_dense_v1_a176f307513b_sample_1000_20261121T064113399322Z.json)

3. 新增 `rag_modules/cmedteb_retriever.py` 作为数据适配和检索入口。使用已参数化的向量查询接口，适配 BM25 的文档读取格式。两路各取最多 20 篇不同文档，先按父 `doc_id` 归并，再用 RRF 融合取 Top‑20，按配置重排。为每篇文档保留命中块作为证据，指标始终按原始文档 ID 计算。
4. 新增 `eval/retrieval_metrics.py`，用 `qrels` 计算 nDCG@10、Recall@3、Recall@20。先用一个人工可算的**程序测试样例**核对公式，例如两个正相关文档中 Top‑3 命中一个，Recall@3 应为 0.5。这个样例用于校验计分代码。
5. 新增 `eval/evaluate_cmedteb_retrieval.py`。支持 `bm25`、`dense`、`hybrid`、`hybrid-rerank`，对同一开发查询序列写逐题结果。将指标差异追到具体 ID，确定后面 Agent 对照使用哪组检索策略。
6. 每次运行写入 `eval/results/cmedteb/<run_id>/`。`config.json` 保存语料版本、切分、检索参数和模型名。`per_query.jsonl` 保存文档排名、相关文档命中与耗时。`summary.json` 保存题数、失败数、指标和延迟。查询失败记录其阶段与原因。

**开发集进度。** 四种策略的检索与评测入口已实现。BM25 使用紧凑倒排表计算 BM25Okapi 分数，命中后从原始分块文件回读。全量语料上的 100 条开发题已完成 BM25 评测，nDCG@10 为 0.3042，Recall@3 为 0.1524，Recall@20 为 0.3720，失败 0 条。延迟采集与 GPU 导入并行，四组延迟对照时应在相同负载下采集。向量相关策略先校验全量集合的指纹与条数。[检索适配](../../rag_modules/cmedteb_retriever.py) · [评测入口](../../eval/evaluate_cmedteb_retrieval.py) · [BM25 汇总](../../eval/results/cmedteb/20261121T104718655085Z_dev_bm25/summary.json)

**验收标准**要求四组在同一题集可复跑。输出能核对某个相关文档是否被召回、进入前 20 或进入前三。检索不依赖生成模型。

## 5. 阶段 3　完成固定单轮 RAG

1. 新增 `rag_modules/qa_pipeline.py`，接收问题、模式及检索配置。先实现 `single`，由原问题检索一次，取最多 3 条文档送给现有 Qwen 接口。
2. 把入模文本编号为 `[1]`、`[2]`、`[3]`。要求关键结论附引用，资料不足时说明缺口。将模型输出中的编号解析回当轮文档，记录越界编号并阻止其成为可点击的出处。返回答案、原文、`doc_id`、最终排名及异常状态。
3. 新增 `main_cmedteb.py` 作为 CLI。先用一条能找到文档的查询验证「回答 → 引用号 → 原文 → 文档 ID」，再模拟空输入、无候选和模型接口错误。CLI 打印简要轨迹，具体业务逻辑放在共用模块。[现有 CLI 参考](../../archive/medqa_textbook_rag/main.py)

**验收标准**要求 CLI 可回答并展开真实来源。相关文档不足时有明确提示，运行错误可定位到对应组件。

**阶段 3 实时验收通过。** 开发题 `520` 通过 CLI 在全量 Milvus 集合上执行一次 `hybrid-rerank` 检索，取前三段调用一次 Qwen。回答中的三个引用均映射到实际入模证据，三个字符区间都与原始语料切片一致。实时入口显式选择检索策略，后续对照使用 `hybrid-rerank` 和 Top‑3 证据预算。[问答模块](../../rag_modules/qa_pipeline.py) · [CLI](../../main_cmedteb.py) · [实时验收轨迹](../../eval/results/cmedteb/20261121T123855338815Z_single_live_hybrid_rerank_520.json) · [BM25 回放轨迹](../../eval/results/cmedteb/20261121T120329521522Z_single_replay_520_live.json)

## 6. 阶段 4　实现检索规划

1. 新增 `agent/cmedteb_workflow.py`，定义状态、`plan_query`、`retrieve_queries` 和 `merge_candidates`。计划输出结构包含 `action`、`queries`、`reason`。给模型说明何时适合直接搜、何时需要拆解，并约束最多 3 条查询。
2. 先让单一概念问题走 `direct`，比较或多要点问题走 `decompose`。对计划去空、去重、校验字段。无有效拆解时使用原问题。查询计划只使用用户问题和运行时状态。
3. 先串行校验子查询结果和 ID 归并，再实现最多 3 条子查询有界并行。按子查询序号收集候选和耗时，用 RRF 合并子查询排名，按文档 ID 去重。最终证据由共用模块生成带引用回答。
4. 新增 `eval/evaluate_cmedteb_agent.py`，先测 `single` 与 `planned`。固定相同语料、检索配置、生成模型和 Top‑3 入模预算，记录规划触发率、检索调用数、延迟和逐题名次变化。

**验收标准**要求单一问题只执行一次检索，拆解路径最多发出 3 条检索查询。多路命中同一文档时最终排名只保留一个该文档 ID，报告能说明哪些变化由规划这一步产生。

**实现与开发集结果。** 查询规划、CLI 和同题对照评测入口已接通。100 道开发题的真实规划检索中，86 题直查且排名与 `single` 完全一致，14 题拆解。`planned` 的 Recall@3 为 0.2399，`single` 为 0.2501。检索问答继续默认使用 `single`。[LangGraph 工作流](../../agent/cmedteb_workflow.py) · [对照评测入口](../../eval/evaluate_cmedteb_agent.py) · [100 题结果](../../eval/results/cmedteb/20261121T131945342361Z_dev_agent/summary.json)

**保留原题的离线对照。** 在上述 14 道拆解题中，复用原题和规划顺序中的前两条子查询排名，按 `doc_id` 融合再用原题重排。Recall@3 为 0.2434，同批 `single` 为 0.2332，原 `planned` 为 0.1607。题 `718`、`1977` 找回了原有的相关文档，题 `884` 保留了原拆解新增的命中。对照组的两份排名均逐题复现。结果用于开发集诊断。[小对照汇总](../../eval/results/cmedteb/20261121T141759146511Z_dev_original_plus_two/summary.json) · [逐题与分支排名](../../eval/results/cmedteb/20261121T141759146511Z_dev_original_plus_two/per_query.jsonl)

## 7. 阶段 5　实现证据判断与一次重检

1. 在同一个 LangGraph 工作流增加 `check_evidence` 和 `rewrite_query`。证据检查输入**原问题和当前的入模候选前三**，输出是否足够、支持它的文档 ID 以及具体缺口。
2. 写清三条终止路径。证据充分时直接回答。若缺口可以补搜且预算可用，生成一条新的补充查询，再检索一次。预算用完或补充查询无效时，用已有证据回答能支持的部分，标出缺口。检索调用总上限为 4。
3. 保留首轮候选，跟补搜候选按原文档 ID 合并。沿用当前排序配置，重新选出 Top‑3。前三段及顺序完全相同时，复用首轮判断并记录 `evidence_unchanged`。证据变化时做最后一次判断。记录补搜原因、首轮 ID、新查询、最终排名和额外时延。
4. `eval/evaluate_cmedteb_agent.py` 新增 `agentic` 模式。用同批题对照规划版和完整版，统计从前三无相关文档变为有相关文档、反向变化、重检比例、作答覆盖率及失败。证据检查节点的输出用独立字段记录。

**验收标准**要求证据充分时跳过重检，有缺口时只触发一次，第二轮后一定终止。运行轨迹可以逐条还原为何补搜和最终引用来自哪篇文档。

**实现口径。** `planned` 和 `agentic` 的拆解首轮均保留原题，并最多执行两条子查询。同题评测共享一次首轮执行，逐题延迟计入同一份首轮实测开销。证据检查、改写、补搜及终止原因写入逐题轨迹。`comparison_planned_agentic.json` 核对两组首轮排名，并给出相关文档进出前三的变化。[证据工作流](../../agent/cmedteb_evidence.py) · [对照评测入口](../../eval/evaluate_cmedteb_agent.py)

**首个交付已验证。** 用模拟模型响应接入全量 Milvus、BM25 和 CUDA BGE 重排。证据充分时首轮检索 3 次且直接作答；需要补搜时总共检索 4 次并完成两轮检查；补搜后证据仍不足时返回带引用的部分答案和缺口。真实模型的证据判定与批量对照待跑。

## 8. 阶段 6　完成展示和评测报告

1. 新增 `app_cmedteb.py`。页面支持输入问题、切换单轮与完整 Agentic RAG、点击或展开引用原文。面板展示查了哪些查询、是否重检、补充的证据及耗时。
2. 三组先用少量开发题核对记录，再扩大到完整开发集。冻结后在 634 条验收题比较 `single`、`planned`、`agentic`。检索指标用发布标签，生成侧可在三个模式共享的一批固定查询上用 RAGAS Faithfulness，环境依赖在问答跑通后再接。另报引用定位成功率、作答覆盖率、重检比例、模型调用次数、P50/P95 延迟和失败数。引用校验用实际入模的文档 ID。
3. 报告按两个问题组织。**规划让哪些题搜得更好？补搜新增了哪些证据，为此多用了多少检索和模型调用？** 按实测结果展示改善、无收益或退化的代表性案例，并保留逐题数据供复核。
4. 提交可复现说明，列出数据版本、模型、配置、运行方式、指标口径和已知限制。报告真实结果，指标提升由同题对照决定。

**验收标准**要求可以从界面演示一条直接路径、一条查询拆解路径及一条补搜路径。评测日志、引用和展示原文能按文档 ID 互相核对。

**页面验收通过。** 用户已在浏览器确认单轮问答、查询拆解和证据补搜三条路径。回答只从已校验的引用列表生成可展开的原文，侧边栏展示查询、证据检查、补搜结果和耗时。BM25 与本地模型按进程复用。[Streamlit 入口](../../app_cmedteb.py)

**冻结验收配置。** 三组共用 `splits.json` 中的 634 道 `holdout` 题，按清单顺序运行。它与 100 道开发题无交集。固定使用全量集合 `cmedteb_dense_v1_54f15652e928`、`hybrid-rerank`、Top‑3 证据预算和 `qwen3.8-flash`（温度 0.1）。规划采用原题加最多两条子查询，并发上限为 3。`planned` 与 `agentic` 逐题共享首轮排名。证据检查仅允许一次补搜，补搜后的前三段及顺序完全相同时复用首轮判断。首轮验收用 `--retrieval-only`，生成侧单独评估。[查询切分](../../data/cmedteb/prepared/splits.json) · [开发集运行配置](../../eval/results/cmedteb/20261121T160508371977Z_dev_agent/config.json)

**生成评测准备。** 生成样本预先从 634 道题中固定抽取 50 道，以 `42:query_id` 的 SHA-256 排序取前 50。脚本核验三组题干、实际入模分块和原文区间，再用同一生成模型回放各模式保存的 Top‑3，保留 `agentic` 的最终证据缺口。输出逐题回答、作答覆盖率、引用定位成功率和 `faithfulness_input.jsonl`，供后续计算忠实度。[样本清单](../../eval/cmedteb_generation_sample.json) · [生成评测入口](../../eval/evaluate_cmedteb_generation.py)

## 9. 计划中的运行命令

数据准备入口可以从项目根目录执行。其余入口在对应阶段实现后使用，Docker 和 Milvus 在建库阶段启用。

```powershell
.\.venv\Scripts\python.exe .\data\prepare_cmedteb.py

docker compose up -d milvus
.\.venv\Scripts\python.exe .\data\build_cmedteb_index.py --limit 1000 --batch-size 16 --device cpu --cpu-threads 8
.\.venv\Scripts\python.exe .\data\build_cmedteb_index.py

.\.venv\Scripts\python.exe -m eval.evaluate_cmedteb_retrieval --strategy bm25 --split dev
# 全量集合就绪后可在同一进程评估四种策略
.\.venv\Scripts\python.exe -m eval.evaluate_cmedteb_retrieval --strategy bm25 --strategy dense --strategy hybrid --strategy hybrid-rerank --split dev

# 单轮问答和已保存的开发题回放，使用项目配置的生成接口
.\.venv\Scripts\python.exe .\main_cmedteb.py --strategy hybrid-rerank --device cuda
.\.venv\Scripts\python.exe .\main_cmedteb.py --replay-dir .\eval\results\cmedteb\20261121T104718655085Z_dev_bm25 --query-id 520

# 规划问答与 100 题开发集检索对照
.\.venv\Scripts\python.exe .\main_cmedteb.py --mode planned --strategy hybrid-rerank --device cuda --workers 1 --question '气虚体质和阴虚体质分别有哪些典型表现？'
.\.venv\Scripts\python.exe -m eval.evaluate_cmedteb_agent --mode single --mode planned --strategy hybrid-rerank --split dev --limit 100 --device cuda --workers 3 --retrieval-only

# 阶段 5 先在少量开发题对照一次补搜，把 --limit 改为 100 可运行完整开发集
.\.venv\Scripts\python.exe -m eval.evaluate_cmedteb_agent --mode planned --mode agentic --strategy hybrid-rerank --split dev --limit 5 --device cuda --workers 3 --retrieval-only

.\.venv\Scripts\python.exe -X utf8 -m streamlit run .\app_cmedteb.py --server.address 127.0.0.1 --theme.base light --theme.primaryColor '#216C5F' -- --device cuda

# 634 道验收题的三组检索对照
.\.venv\Scripts\python.exe -X utf8 -m eval.evaluate_cmedteb_agent --mode single --mode planned --mode agentic --strategy hybrid-rerank --split holdout --device cuda --workers 3 --retrieval-only

# 用已完成的开发集日志预检生成评测的输入
.\.venv\Scripts\python.exe -X utf8 -m eval.evaluate_cmedteb_generation --run-dir .\eval\results\cmedteb\20261121T160508371977Z_dev_agent --dry-run --mode planned --mode agentic --limit 3

# 634 题检索结束后，将 --run-dir 指向本次完整的检索评测目录
.\.venv\Scripts\python.exe -X utf8 -m eval.evaluate_cmedteb_generation --run-dir '<完整的 holdout 检索评测目录>'

# 核对忠实度输入，再用独立环境评分
$generationRun = '.\eval\results\cmedteb\20261122T110758238234Z_holdout_generation'
.\.venv\Scripts\python.exe -X utf8 -m eval.evaluate_cmedteb_faithfulness --run-dir $generationRun --dry-run
.\.venv\Scripts\python.exe -m venv .\.venv\faithfulness-eval
$judgePython = '.\.venv\faithfulness-eval\Scripts\python.exe'
& $judgePython -m pip install 'ragas==0.4.4' pydantic-settings
& $judgePython -X utf8 -m eval.evaluate_cmedteb_faithfulness --run-dir $generationRun --limit 1
# 试跑的三组都拿到有效分数后，按完整共同题集评分
& $judgePython -X utf8 -m eval.evaluate_cmedteb_faithfulness --run-dir $generationRun
```

Agent 对照固定使用 `hybrid-rerank`。开发集检索对照中的 `--retrieval-only` 跳过答案生成，规划仍使用项目配置的模型。

## 10. 最终评测报告结构

### 数据与复现配置

记录语料与分块 SHA-256、评测切分、Milvus 集合、向量模型和重排模型版本、生成模型与设备。用每个运行目录的 `config.json` 核对配置，附上检索和生成评测命令。检索使用完整的 634 道验收题，生成使用固定样本的 50 道题。

### 开发集结果

| 100 题检索基线 | nDCG@10 | Recall@3 | Recall@20 |
| --- | ---: | ---: | ---: |
| BM25 | 0.3042 | 0.1524 | 0.3720 |
| 纯向量 | 0.4035 | 0.2157 | 0.4394 |
| 混合检索 | 0.4125 | 0.1883 | 0.4873 |
| 混合加重排 | 0.4860 | 0.2501 | 0.4873 |

查询规划实验中，原 `planned` 的 Recall@3 为 0.2399，`single` 为 0.2501。对 14 道拆解题的离线复查里，保留原题加前两条子查询后，Recall@3 为 0.2434，同批 `single` 为 0.2332。采用保留原题的新版规划后，100 题补搜对照的前三至少命中一篇相关文档由 80 题增至 81 题，P50 由 4.42 秒增至 21.68 秒。[四组基线的重排汇总](../../eval/results/cmedteb/20261121T121651401989Z_dev_hybrid-rerank/summary.json) · [原规划对照](../../eval/results/cmedteb/20261121T131945342361Z_dev_agent/summary.json) · [保留原题对照](../../eval/results/cmedteb/20261121T141759146511Z_dev_original_plus_two/summary.json) · [补搜对照](../../eval/results/cmedteb/20261121T160508371977Z_dev_agent/summary.json)

### 正式检索验收

| 634 道验收题 | nDCG@10 | Recall@3 | Recall@20 | 前三有命中 | 补搜率 | 平均检索与模型调用 | P50 / P95 | 失败 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| single | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| planned | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| agentic | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

从两份逐题对照提取相关文档进出前三的数量，并检查两组共享首轮排名是否一致。分别用一条救回、一条退化和一条无收益案例说明证据在哪个阶段发生变化。

### 生成验收

| 固定的 50 道验收题 | 作答覆盖率 | 本轮有效引用数与总引用数 | 引用定位成功率 | 忠实度与实际评分题数 | 失败 |
| --- | ---: | --- | ---: | --- | ---: |
| single | 待填 | 待填 | 待填 | 待评 | 待填 |
| planned | 待填 | 待填 | 待填 | 待评 | 待填 |
| agentic | 待填 | 待填 | 待填 | 待评 | 待填 |

作答覆盖率的分母为该模式全部 50 道题，计入至少有一条有效引用的完整或部分回答。引用定位按每题去重后的编号计数，分母为有效和无效编号总数。忠实度以实际回答和入模分块为输入，最终报告同时给出可评分题数。单列无答案和部分作答，便于判断指标受覆盖率影响的程度。

本次三组共同作答 46 题。RAGAS Faithfulness 用同一个评审模型判断回答中的陈述能否从实际入模原文得到支持。逐题保存分数及评分错误。汇总均分只使用三组都取得有效分数的题，并列出共同评分题数。作答覆盖率仍使用完整的 50 题。[忠实度评分脚本](../../eval/evaluate_cmedteb_faithfulness.py) · [RAGAS Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)

### 结果解释与默认配置

待正式结果齐备后，综合前三证据收益、生成侧覆盖率和额外延迟确定默认配置。保留带出处的逐题案例、运行配置、结果目录和关键限制。

[需求和验收范围](01_REQUIREMENTS.md) · [架构与实现方案](02_TECHNICAL_DESIGN.md)
