"""基础配置与核心模块导入冒烟测试。"""

from agent.cmedteb_llama_workflow import CMedTEBAgenticWorkflow
from config import BASE_DIR, DATA_DIR, settings
from rag_modules.cmedteb_retriever import CMedTEBRetriever, RECALL_DEPTH, RERANK_POOL_K, TOP_K


def test_core_config_and_symbols_import():
    assert BASE_DIR.is_dir()
    assert DATA_DIR == BASE_DIR / "data"
    assert settings.embedding_dim == 512
    assert settings.milvus_index_type in {"FLAT", "HNSW"}
    assert TOP_K == 20
    assert RECALL_DEPTH >= TOP_K
    assert RERANK_POOL_K >= TOP_K
    assert CMedTEBRetriever is not None
    assert CMedTEBAgenticWorkflow is not None
