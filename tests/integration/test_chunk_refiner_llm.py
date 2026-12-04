"""集成测试（需真实 LLM）：ChunkRefiner 的 LLM 精修路径。

运行前提：
- ``config/settings.yaml`` 的 ``llm.provider`` 对应密钥已配置（如 DEEPSEEK_API_KEY / OPENAI_API_KEY）。
- 未配置密钥时整条用例 **skip**，不会让 ``pytest -m "not llm"`` 失败。

断言重点：
- 走 LLM 路径时 ``metadata["refined_by"] == "llm"``；
- 模型不可用时优雅降级为 ``"rule"``（并通过 ``refine_fallback_reason`` 留下原因）；
- 无论哪条路径，chunk 数量与 id 都必须保持不变（Transform 的等长保序契约）。
"""

from __future__ import annotations

import pytest

from src.core.settings import load_settings
from src.core.types import Chunk
from src.ingestion.transform.chunk_refiner import ChunkRefiner

from .._keys import has_real_key

pytestmark = [pytest.mark.integration, pytest.mark.llm]


def _require_llm_credentials() -> None:
    """没有真实 LLM 密钥时跳过用例。

    Raises:
        pytest.skip: 当前 provider 缺少可用密钥时。
    """
    settings = load_settings()
    provider = (settings.llm.provider or "").lower()
    # ollama 是本地模型，不需要 key；其余 provider 检查各自的环境变量。
    if provider == "ollama":
        return
    env_key = {
        "openai": "OPENAI_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "azure": "AZURE_OPENAI_API_KEY",
    }.get(provider)
    if env_key is None or not has_real_key(env_key):
        pytest.skip(f"未配置 {env_key}（provider={provider}），跳过真实 LLM 精修测试")


def test_refiner_runs_through_llm_or_falls_back() -> None:
    """真实调用 LLM 精修一个 chunk，并校验等长保序与来源标记。"""
    _require_llm_credentials()
    settings = load_settings()
    refiner = ChunkRefiner(settings)

    original = Chunk(
        id="doc_test_0000_deadbeef",
        text="## 标题\n\n这是一段  需要被清洗的正文。\n[IMAGE: img_1]\n\n\n结束。",
        metadata={"source_path": "documents/demo.pdf", "chunk_index": 0},
    )

    refined = refiner.transform([original])

    assert len(refined) == 1
    assert refined[0].id == original.id
    assert refined[0].text.strip()
    # 图片占位符必须原样保留（规格 9.9.1 的硬要求）。
    assert "[IMAGE: img_1]" in refined[0].text
    assert refined[0].metadata["refined_by"] in {"llm", "rule"}
    if refined[0].metadata["refined_by"] == "rule":
        # 走规则回退时必须留下原因，否则线上无法区分"没开 LLM"与"LLM 挂了"。
        assert "refine_fallback_reason" in refined[0].metadata
