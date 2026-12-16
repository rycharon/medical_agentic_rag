"""项目使用的 OpenAI 兼容模型客户端和 JSON 输出解析。"""

import json
import re

from openai import OpenAI

from config import settings


def open_llm_client():
    return OpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=30,
        max_retries=1,
    )


def read_model_json(raw):
    raw = raw.strip()
    if not raw:
        raise ValueError("模型返回了空正文")
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL | re.IGNORECASE)
    value = json.loads(fence[1] if fence else raw)
    if not isinstance(value, dict):
        raise ValueError("模型输出须为 JSON 对象")
    return value
