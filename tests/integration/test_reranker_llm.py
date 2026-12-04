"""集成测试（需真实 LLM）：LLMReranker 的端到端打分与解析。

运行前提：真实 provider 密钥可用（否则 skip）。

断言重点：
- 模型返回的 JSON 数组能被 ``_parse_llm_response`` 解析；
- 结果按 ``rerank_score`` 降序，且每个候选带 ``rerank_score``；
- 未知 passage_id 被丢弃、输出数量 <= 候选数。
"""

from __future__ import annotations

import pytest

from src.core.settings import load_settings
from src.libs.reranker.llm_reranker import LLMReranker

from .._keys import has_real_key

pytestmark = [pytest.mark.integration, pytest.mark.llm]


def _require_llm_credentials() -> None:
    """没有真实 LLM 密钥时跳过用例。

    Raises:
        pytest.skip: 当前 provider 缺少可用密钥时。
    """
    settings = load_settings()
    provider = (settings.llm.provider or "").lower()
    if provider == "ollama":
        return
    env_key = {
        "openai": "OPENAI_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "azure": "AZURE_OPENAI_API_KEY",
    }.get(provider)
    if env_key is None or not has_real_key(env_key):
        pytest.skip(f"未配置 {env_key}（provider={provider}），跳过真实 LLM 重排测试")


def test_llm_reranker_orders_candidates() -> None:
    """真实 LLM 重排 3 个候选，输出按重排分降序。"""
    _require_llm_credentials()
    settings = load_settings()
    reranker = LLMReranker(settings)

    candidates = [
        {
            "id": "c1",
            "text": "BM25 is a lexical ranking function based on term frequency.",
            "score": 0.1,
            "metadata": {"source_path": "a.pdf"},
        },
        {
            "id": "c2",
            "text": "The weather in Shanghai is warm in spring.",
            "score": 0.9,
            "metadata": {"source_path": "b.pdf"},
        },
        {
            "id": "c3",
            "text": "Hybrid search fuses dense and sparse rankings with RRF.",
            "score": 0.5,
            "metadata": {"source_path": "c.pdf"},
        },
    ]

    ranked = reranker.rerank("How does hybrid search combine BM25 and vectors?", candidates)

    assert ranked, "LLM 重排返回空列表"
    assert all("rerank_score" in item for item in ranked)
    scores = [item["rerank_score"] for item in ranked]
    assert scores == sorted(scores, reverse=True)
    assert {item["id"] for item in ranked} <= {item["id"] for item in candidates}
