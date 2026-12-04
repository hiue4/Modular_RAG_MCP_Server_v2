"""集成测试（需真实 LLM）：MetadataEnricher 的 LLM 元数据生成路径。

运行前提：
- 与 ``test_chunk_refiner_llm`` 相同：真实 provider 密钥可用，否则 skip。

断言重点：
- 解析器能从模型输出中拿到 title / summary / tags（或优雅回退到规则结果）；
- 元数据被合并进 chunk.metadata，且 ``enriched_by`` 标明来源；
- chunk 数量与 id 不变（等长保序）。
"""

from __future__ import annotations

import pytest

from src.core.settings import load_settings
from src.core.types import Chunk
from src.ingestion.transform.metadata_enricher import MetadataEnricher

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
        pytest.skip(f"未配置 {env_key}（provider={provider}），跳过真实 LLM 元数据测试")


def test_enricher_produces_title_summary_tags() -> None:
    """真实调用 LLM 生成元数据，并校验三件套字段非空。"""
    _require_llm_credentials()
    settings = load_settings()
    enricher = MetadataEnricher(settings)

    original = Chunk(
        id="doc_meta_0000_cafebabe",
        text=(
            "Hybrid retrieval combines dense vector search with BM25 sparse search. "
            "Reciprocal rank fusion merges the two ranked lists into one."
        ),
        metadata={"source_path": "documents/hybrid.pdf", "chunk_index": 0},
    )

    enriched = enricher.transform([original])

    assert len(enriched) == 1
    chunk = enriched[0]
    assert chunk.id == original.id
    assert chunk.metadata.get("title")
    assert chunk.metadata.get("summary")
    assert isinstance(chunk.metadata.get("tags"), list)
    assert chunk.metadata.get("enriched_by") in {"llm", "rule"}
