# MedQA 中文教材 RAG 归档

## 文件迁移

旧路径相对于仓库根目录，新位置相对于 `archive/medqa_textbook_rag/`。

| 旧路径 | 新位置 |
| --- | --- |
| `main.py`、`eval/evaluate.py` | [教材问答 CLI](main.py)、[选择题评测](eval/evaluate.py) |
| `data/prepare_medqa.py`、`data/prepare_textbooks.py`、`data/filter_textbook_chunks.py`、`data/build_textbook_index.py` | [题库清洗](data/prepare_medqa.py)、[教材切块](data/prepare_textbooks.py)、[分块过滤](data/filter_textbook_chunks.py)、[教材入库](data/build_textbook_index.py) |
| `data_clean/data_clean/questions/Mainland/` | [原始开发集](data_clean/data_clean/questions/Mainland/dev.jsonl)、[原始测试集](data_clean/data_clean/questions/Mainland/test.jsonl) |
| `data_clean/data_clean/textbooks/zh_paragraph/` | [原始教材目录](data_clean/data_clean/textbooks/zh_paragraph/)，含教材汇总及 10 份分册 |
| `medical_book_zh.json` | [另一份教材文本快照](medical_book_zh.json)，现有建库脚本使用的是 `all_books.txt` |
| `data/processed/medqa/`、`data/processed/textbooks/` | [清洗题库与排除记录](data/processed/medqa/)、[分块、过滤结果与清单](data/processed/textbooks/) |
| `archive/data_experiments/` | [11 个教材和题库实验脚本](data_experiments/) |
| `eval/*.log` | [8 份旧评测日志](eval/)，含闭卷、纯向量、重排、混合、选项感知和 9 题人工证据复核 |
| `docs/MEDICAL_RAG_IMPLEMENTATION_PLAN.md`、`docs/MEDICAL_RAG_GITHUB_PROJECT_COMPARISON.md`、`docs/RAG_OPTIMIZATION_ANALYSIS_AND_SOLUTIONS.md` | [旧实施方案](docs/MEDICAL_RAG_IMPLEMENTATION_PLAN.md)、[项目对照](docs/MEDICAL_RAG_GITHUB_PROJECT_COMPARISON.md)、[检索与重排分析](docs/RAG_OPTIMIZATION_ANALYSIS_AND_SOLUTIONS.md) |

## 离线回查

在仓库根目录执行以下命令。两条命令都只读本地文件。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m archive.medqa_textbook_rag.eval.evaluate --show-questions --question-id medqa_mainland_dev_000034
.\.venv\Scripts\python.exe -X utf8 -m archive.medqa_textbook_rag.citations medqa_zh_all_books_c500_o80_v2_011396
```

旧索引中的 `source_file` 为 `data_clean/data_clean/textbooks/zh_paragraph/all_books.txt`。归档后，同一值解析为 [归档教材](data_clean/data_clean/textbooks/zh_paragraph/all_books.txt)。已有分块、索引和日志沿用原来的 `source_file`、`chunk_id` 和字符区间。原文以 UTF-8 读取，按换行标准化后的 Python 字符串切片，区间包含起点。回查命令支持 `c600_o80_v1` 和 `c500_o80_v2`，会比对原文切片和保存的块正文。

上面的开发题和引用都来自 9 题人工证据复核。示例教材块的区间是 `[4150200, 4150613)`，可将切片的 SHA-256 与日志中的 `text_sha256` 对照。[9 题人工证据复核日志](eval/medqa_manual_evidence_dev9_20261119.log)

阶段 0 复查时，示例题与原题和日志中的标准答案一致。日志中 9 题的 46 条引用记录均匹配教材切片、分块正文和日志哈希。示例题的 BM25 Top-20 顺序与旧日志一致。

Docker 启动后补查了旧集合。Milvus 返回 40,641 条记录，示例题的向量 Top-20 顺序与旧日志完全一致，20 个命中块的来源、字符区间和正文均与归档教材吻合。

## 重跑旧实验

- 选择题评测读取清洗后的开发集 3,375 题，归档也保留清洗后的测试集 3,408 题。
- 正式索引和 BM25 使用 `chunks_c500_o80_v2_filtered.jsonl` 的 40,641 个教材块。集合是 `medqa_textbooks_bge_small_zh_c500_o80_v2`，向量模型是 `BAAI/bge-small-zh-v1.5`，512 维，索引为 FLAT + COSINE。旧集合依靠仓库根目录的 Compose 和 `volumes/` 持久化数据。
- 在线评测读取仓库根目录的 `.env`。闭卷只需要生成接口，RAG 另需要 Milvus 和本地 BGE 权重，重排模式另需要 BGE 重排模型。历史运行使用的模型和结果以对应日志为准。

```powershell
# 教材问答和选择题评测
docker compose up -d milvus
.\.venv\Scripts\python.exe -m archive.medqa_textbook_rag.main
.\.venv\Scripts\python.exe -m archive.medqa_textbook_rag.eval.evaluate --mode closed-book --limit 100
.\.venv\Scripts\python.exe -m archive.medqa_textbook_rag.eval.evaluate --mode rag --limit 100
.\.venv\Scripts\python.exe -m archive.medqa_textbook_rag.eval.evaluate --mode rag --rerank --limit 100
.\.venv\Scripts\python.exe -m archive.medqa_textbook_rag.eval.evaluate --mode rag --hybrid --limit 100
.\.venv\Scripts\python.exe -m archive.medqa_textbook_rag.eval.evaluate --mode rag --hybrid --option-aware --limit 100

# 旧集合缺失时，可用已保存的分块建库
.\.venv\Scripts\python.exe -m archive.medqa_textbook_rag.data.build_textbook_index
```

需要重新生成归档内的处理文件时，可依次运行 `archive.medqa_textbook_rag.data.prepare_medqa`、`archive.medqa_textbook_rag.data.prepare_textbooks` 和 `archive.medqa_textbook_rag.data.filter_textbook_chunks`，均使用同样的 `python -m` 形式，会覆盖对应的处理产物。早期实验用 `python -m archive.medqa_textbook_rag.data_experiments.<脚本名>` 执行。
