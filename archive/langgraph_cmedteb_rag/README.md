# LangGraph CMedTEB Agentic RAG 归档

本目录保留项目在迁移至 **LlamaIndex Workflows** 之前的 LangGraph 状态机实现、早期 3C 骨架代码，以及对应的评测脚本与单元测试，便于对照复现消融实验结论。

## 文件迁移清单

| 旧路径 | 归档路径 | 说明 |
| --- | --- | --- |
| `agent/cmedteb_workflow.py` | [cmedteb_workflow.py](agent/cmedteb_workflow.py) | LangGraph `PlanningState` 查询规划与多路检索图 |
| `agent/cmedteb_evidence.py` | [cmedteb_evidence.py](agent/cmedteb_evidence.py) | LangGraph `EvidenceState` 证据充分性检查与一次补搜图 |
| `agent/{nodes,prompts,state,tools,workflow}.py` | `agent/` | 早期 3C 电商 LangGraph 骨架文件 |
| `app.py` | [app.py](app.py) | 早期 3C Streamlit 占位入口 |
| `eval/evaluate_cmedteb_agent.py` | [evaluate_cmedteb_agent.py](eval/evaluate_cmedteb_agent.py) | `single` / `planned` / `agentic` 对比评测脚本 |
| `tests/test_cmedteb_evidence.py` | [test_cmedteb_evidence.py](tests/test_cmedteb_evidence.py) | 补搜后 Top-3 证据变化与重检边界单元测试 |

## 复现测试与评测

在仓库根目录执行以下命令（需保留 `langgraph` 依赖）：

```powershell
# 运行归档版证据补搜单元测试
.\.venv\Scripts\python.exe -m pytest archive\langgraph_cmedteb_rag\tests\test_cmedteb_evidence.py

# 复跑 LangGraph 三模式对比评测（需 Milvus 与 .env 中的 LLM_API_KEY）
.\.venv\Scripts\python.exe -m archive.langgraph_cmedteb_rag.eval.evaluate_cmedteb_agent --mode single --mode planned --mode agentic --split dev --limit 20
```
