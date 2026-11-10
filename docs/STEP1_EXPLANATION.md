# Step 1 实施解析：脚手架完善与 3C 数码双轨数据底座构建

本文档详细记录了 **Step 1（阶段一：工程脚手架配置与 3C 种子数据构建）** 的全部改动细节、数据本体建模逻辑、代码设计考量与面试高频考点。

---

## 一、 Step 1 核心目标与完成情况

| 核心任务 | 完成状态 | 产出物路径 |
| :--- | :---: | :--- |
| **1. Git 版本控制初始化** | 已完成 | `.git/` (初始化并配置严格忽略规则) |
| **2. 全局强类型配置中心** | 已完成 | `config.py` (Pydantic-Settings) |
| **3. 环境变量模版与工程规范** | 已完成 | `.env.example`, `.gitignore`, `docker-compose.yml` |
| **4. 3C 双轨种子数据生成器** | 已完成 | `data/seed_data_generator.py` |
| **5. 结构化商品与政策 JSON** | 已生成 | `data/raw/products.json`, `data/raw/policies.json` |
| **6. 面向 RAG 的非结构化语料** | 已生成 | `data/docs/*.md` (5 篇深度技术与合规长文) |
| **7. Neo4j 图谱导入物料** | 已生成 | `data/cypher/nodes.csv`, `relationships.csv`, Cypher 脚本 |

---

## 二、 代码改动与模块设计解析

### 1. 全局配置中心 (`config.py`)
- **设计选型**：使用 `pydantic-settings` 替代零散的 `os.environ.get()`。
- **核心价值**：
  - **强类型校验**：自动将环境变量字符串转换为 `int`、`float`、`bool` 等类型（如端口号、检索 Top-K、采样温度），防止由于类型转换错误导致线上崩溃。
  - **环境隔离**：仅加载项目内部的 `.env`，彻底与外部杂乱的全局环境解耦。
  - **模型参数固化**：
    - 稠密向量化模型：`BAAI/bge-small-zh-v1.5`（512 维，专为中文优化，CPU 推理延迟低于 15ms）；
    - 交叉重排模型：`BAAI/bge-reranker-base`（Cross-Encoder 架构，针对 Query-Doc 精排打分）；
    - 自动注册国内 Hugging Face 镜像加速：`https://hf-mirror.com`。

### 2. 双轨数据底座生成器 (`data/seed_data_generator.py`)
为了支撑后续的 **混合检索（Milvus + BM25）** 与 **知识图谱多跳推理（Neo4j）**，本模块设计了“文本”与“图谱”双轨并行的数据结构：

#### 轨道一：非结构化长文本 (`data/docs/`)
生成了 5 篇涵盖 3C 硬件选型、装机兼容与售后质检红线的详细文档：
1. `gpu_after_sales_policy.md`：独立显卡 7 天无理由退货红线（**金手指插拔划痕、上机通电即不可退**）、15 天性能故障换新判定、36 个月质保与个人送保（RMA）流程。
2. `laptop_after_sales_policy.md`：笔记本电脑整机售后规范，明确指出 **Windows OOBE 联网激活与预装 Office 激活属于虚拟数字资产变现，法律明确不支持 7 天无理由退货**。
3. `smartphone_and_devices_policy.md`：智能手机未解绑防盗账号（如 Apple ID、小米账号锁）直接拒收退货的质检标准。
4. `pc_diy_hardware_compatibility_guide.md`：DIY 配件兼容完全指南（CPU 插槽 LGA1700 与 AM5 区分、DDR4/DDR5 内存限制、显卡长度与机箱限长、**全模组电源线材混用烧毁禁忌**）。
5. `after_sales_warranty_and_rma_guide.md`：硬件个人送保操作指南与水冷漏液定损包赔机制。

#### 轨道二：结构化知识图谱本体 (`data/cypher/`)
生成了包含 **61 个实体节点** 与 **67 条拓扑关系边** 的 CSV 文件：
- **节点实体分类**：
  - `Product`（15 个具体硬件/数码单品：涵盖 i7-14700K、7800X3D、RTX 4070、RTX 4090、B760M 主板、850W 电源等）；
  - `Category`（8 个品类：独立显卡、处理器、主板、电源、内存、散热器、游戏本、手机）；
  - `Brand`（13 个知名品牌：Intel、AMD、NVIDIA、华硕、微星、七彩虹、海韵、振华等）；
  - `SpecItem`（9 个核心规格节点：LGA1700、AM5、DDR5、650W、850W、1000W、PCIe 5.0 等）；
  - `PolicyRule`（7 个售后政策节点：显卡政策、笔记本政策、电源政策、水冷政策等）；
  - `Condition`（7 个合规判定条件节点：未拆封、通电使用、金手指划痕、系统激活、线材烧毁等）。
- **关系边拓扑**：
  - `COMPATIBLE_WITH`：CPU 与主板、主板与内存的搭配兼容链路；
  - `REQUIRES_POWER`：显卡与高功率电源的最低供电依赖链路；
  - `GOVERNED_BY`：商品指向适用的售后条款；
  - `REQUIRES_CONDITION` 与 `EXCLUDES_CONDITION`：政策所依赖的正向条件与排他性拒退/拒保红线。

---

## 三、 知识图谱 Schema 与拓扑模型图

```mermaid
erDiagram
    PRODUCT ||--o{ SPEC_ITEM : "HAS_SPEC (硬件插槽/代数规格)"
    PRODUCT }o--|| CATEGORY : "BELONGS_TO_CATEGORY (所属品类)"
    PRODUCT }o--|| BRAND : "MADE_BY (所属品牌)"
    PRODUCT }o--o{ PRODUCT : "COMPATIBLE_WITH (跨配件兼容搭配)"
    PRODUCT }o--o{ PRODUCT : "REQUIRES_POWER (最低供电匹配)"
    PRODUCT }o--o{ POLICY_RULE : "GOVERNED_BY (适用售后政策)"
    POLICY_RULE ||--o{ CONDITION : "REQUIRES_CONDITION (退换货前置条件)"
    POLICY_RULE ||--o{ CONDITION : "EXCLUDES_CONDITION (拒退拒保排他条件)"
```

---

## 四、 Git 版本控制记录

本项目采用企业级 Conventional Commits 规范管理版本：
- **初始化命令**：`git init`
- **忽略规则 (`.gitignore`)**：
  - 忽略 `.venv/`（虚拟环境独立）；
  - 忽略 `.env`（敏感 API 密钥不入库）；
  - 忽略 `volumes/`（Docker 数据库挂载持久化文件）；
  - 忽略 `*.log` 与缓存目录。
- **Step 1 提交信息**：
  ```bash
  git commit -m "feat(step1): initialize project scaffold, config center and 3C hardware seed data generator"
  ```

---

## 五、 面试高频问题与满分回答策略 (Cheatsheet)

### Q1：你们项目的测试数据从何而来？数据质量如何把控？
> **满分回答**：
> “我们项目面向的是企业级 3C 数码硬件选型与售后合规场景，因此采用了**双轨数据工程设计**：
> 1. 我们构建了一套高保真的种子数据集，涵盖 15 款跨品类典型硬件参数与 7 套主流电商售后政策细则，确保核心测试用例具备明确的客观真值（Ground Truth）。
> 2. 数据层严格做到了结构化图谱与非结构化长文的解耦与对齐：长文本用于支持 Milvus 向量切分与父文档语义召回，而 CSV 抽取的实体与关系则导入 Neo4j，用于显式的插槽兼容校验与拒保条件排他推理。这保证了后续多跳问答评测的确定性与可复现性。”

### Q2：为什么这个场景单靠纯向量 RAG (Naive RAG) 做不好？必须要引入图数据库？
> **满分回答**：
> “在 3C 数码电商场景下，传统向量 RAG 存在两大根本性缺陷：
> 1. **无法进行多跳拓扑推理**：例如用户问‘*i7-14700K 选微星 B650 主板配海韵 850W 电源能点亮吗？*’，向量检索只能匹配到各个配件的语义文本，但它根本无法做结构化约束运算——即 LGA1700 插槽与 AM5 插槽是物理互斥的，无论语义多相似都无法兼容。图数据库通过 `(CPU)-[:HAS_SPEC]->(Socket)<-[:HAS_SPEC]-(Motherboard)` 路径遍历，能在毫秒级发现路径不通并精准驳回。
> 2. **合规质检与排他性条件判定存在幻觉**：例如‘*已通电使用*’或‘*已激活预装 Office*’在法律上直接否定了 7 天无理由退货。LLM 面对复杂的长篇政策容易妥协退让产生违规承诺，而图谱的 `EXCLUDES_CONDITION` 边提供了确定性的硬性规则拦截，杜绝了法律纠纷风险。”
