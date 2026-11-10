"""
================================================================================
项目全局配置中心 (Config Settings)
================================================================================
基于 pydantic-settings 实现系统全局强类型配置管理。
负责校验与加载本地环境变量（.env）、模型权重标识、数据库连接凭证及检索超参数。

面试考点：
- 为什么使用 Pydantic Settings 管理配置？
  提供严格的类型检查、默认值回退、环境隔离与敏感凭证防护，避免在业务代码中散落 os.environ 导致的 KeyError。
================================================================================
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

# 项目根目录与核心子目录路径定义
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
RAW_DIR = DATA_DIR / "raw"
CYPHER_DIR = DATA_DIR / "cypher"


class Settings(BaseSettings):
    """全局系统配置项定义，优先从当前目录的 .env 文件中加载"""
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # --------------------------------------------------------------------------
    # 1. 大模型服务配置 (OpenAI 协议兼容接口，如 DeepSeek, Qwen, Kimi 等)
    # --------------------------------------------------------------------------
    llm_api_key: str = Field(default="", description="大模型 API Key（用于路由、意图改写与生成）")
    llm_base_url: str = Field(default="https://api.deepseek.com/v1", description="OpenAI 兼容的基础请求 URL")
    llm_model_id: str = Field(default="deepseek-chat", description="大模型调用名称（如 deepseek-chat 或 qwen-plus）")
    llm_temperature: float = Field(default=0.1, description="采样温度，检索与合规质检任务建议设置低温度以减少幻觉")

    # --------------------------------------------------------------------------
    # 2. 图数据库配置 (Neo4j 5.x)
    # --------------------------------------------------------------------------
    neo4j_uri: str = Field(default="bolt://localhost:7687", description="Neo4j Bolt 协议连接地址")
    neo4j_user: str = Field(default="neo4j", description="Neo4j 数据库账号")
    neo4j_password: str = Field(default="ecommerce123", description="Neo4j 数据库密码（至少8位）")

    # --------------------------------------------------------------------------
    # 3. 向量数据库配置 (Milvus 2.5 Standalone)
    # --------------------------------------------------------------------------
    milvus_host: str = Field(default="localhost", description="Milvus 服务宿主机地址")
    milvus_port: str = Field(default="19530", description="Milvus gRPC 通信端口")
    milvus_collection_name: str = Field(default="ecom_3c_knowledge", description="3C 知识库与售后政策集合名称")

    # --------------------------------------------------------------------------
    # 4. 本地嵌入与精排模型配置
    # --------------------------------------------------------------------------
    # 向量化模型：采用轻量且针对中文语义优化的 bge-small-zh-v1.5（512维，CPU毫秒级推理）
    embedding_model_name: str = Field(default="BAAI/bge-small-zh-v1.5", description="文本稠密向量化模型名称或本地路径")
    embedding_dim: int = Field(default=512, description="稠密向量维度")

    # 重排模型：采用 Cross-Encoder 架构的 bge-reranker-base 进行 Query-Doc 深度交互打分
    reranker_model_name: str = Field(default="BAAI/bge-reranker-base", description="交叉编码重排模型名称或本地路径")
    device: str = Field(default="cpu", description="推理硬件设备：cpu 或 cuda")

    # --------------------------------------------------------------------------
    # 5. 混合检索与状态机超参数
    # --------------------------------------------------------------------------
    dense_top_k: int = Field(default=10, description="Milvus 稠密向量检索初筛候选数")
    sparse_top_k: int = Field(default=10, description="BM25 稀疏词法检索初筛候选数")
    rrf_k: int = Field(default=60, description="RRF 倒数排名融合平滑常数")
    rerank_top_n: int = Field(default=4, description="BGE 重排精选出的文档块数量")
    parent_doc_top_n: int = Field(default=2, description="自动回填的父文档全文数量")
    max_agent_iterations: int = Field(default=2, description="LangGraph 检索自省与诊断式改写的最大重试轮次")

    # --------------------------------------------------------------------------
    # 6. 国内镜像源与环境加速
    # --------------------------------------------------------------------------
    hf_endpoint: str = Field(default="https://hf-mirror.com", description="Hugging Face 国内加速镜像地址")


# 实例化单例配置对象
settings = Settings()

# 自动注册国内 HF 镜像环境变量（加速模型下载）
if settings.hf_endpoint:
    os.environ["HF_ENDPOINT"] = settings.hf_endpoint
