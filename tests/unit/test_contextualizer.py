"""``Contextualizer``（上下文感知分块）的单元测试。

覆盖点：

- 关闭时零改动（老配置升级行为不变）；
- ``rule`` 模式生成含标题/位置的前缀，并写入 ``context_prefix``；
- 幂等：重复调用不会二次加前缀；
- ``llm`` 模式使用模型返回内容，且第二次调用命中缓存（不再请求 LLM）；
- LLM 失败/空返回时回退 ``rule`` 前缀，不中断；
- 超长前缀按 ``max_prefix_chars`` 裁剪。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.core.settings import load_settings
from src.core.types import Chunk
from src.ingestion.transform.contextualizer import Contextualizer

pytestmark = pytest.mark.unit


def _chunk(text: str, index: int = 0) -> Chunk:
    """构造一个最小可用的测试 Chunk。

    Args:
        text: 块正文。
        index: 块序号。

    Returns:
        满足 ``Chunk`` 契约的实例。
    """
    return Chunk(
        id=f"doc_demo_{index:04d}_abcd1234",
        text=text,
        metadata={"source_path": "documents/demo.pdf", "chunk_index": index},
        source_ref="doc_demo",
    )


def _settings(**overrides: Any):
    """构造带 contextual_retrieval 配置的 Settings。

    Args:
        **overrides: 覆盖 ``contextual_retrieval`` 内的字段。

    Returns:
        新的 frozen Settings。

    Raises:
        无。
    """
    base = load_settings()
    assert base.ingestion is not None
    config: dict[str, Any] = {"enabled": True, "mode": "rule"}
    config.update(overrides)
    return replace(base, ingestion=replace(base.ingestion, contextual_retrieval=config))


class _FakeLLM:
    """记录调用次数并返回固定内容的假 LLM。"""

    def __init__(self, content: str = "关于动态规划的状态定义", error: Exception | None = None) -> None:
        """保存返回值与异常。

        Args:
            content: ``chat`` 返回的 ``content``。
            error: 非 None 时 ``chat`` 直接抛出。
        """
        self.content = content
        self.error = error
        self.calls = 0

    def chat(self, messages: Any, **kwargs: Any) -> Any:
        """返回预置响应。

        Args:
            messages: 消息列表（忽略）。
            **kwargs: 预留。

        Returns:
            带 ``content`` / ``model`` / ``usage`` 的简单对象。

        Raises:
            Exception: 构造时传入了 ``error``。
        """
        self.calls += 1
        if self.error is not None:
            raise self.error

        class _Resp:
            content = self.content
            model = "fake-model"
            usage = {"prompt_tokens": 10, "completion_tokens": 5}

        return _Resp()


def test_disabled_returns_chunks_unchanged() -> None:
    """关闭时正文与元数据都不变。"""
    contextualizer = Contextualizer(_settings(enabled=False))
    chunks = [_chunk("状态转移方程如下")]

    result = contextualizer.transform(chunks, title="动态规划")

    assert result is chunks
    assert result[0].text == "状态转移方程如下"
    assert "context_prefix" not in result[0].metadata


def test_rule_mode_prefixes_text_and_metadata() -> None:
    """规则模式：前缀含标题与位置，正文被前置，metadata 标记来源。"""
    contextualizer = Contextualizer(_settings())
    chunks = [_chunk("状态转移方程如下。后面还有解释")]

    contextualizer.transform(chunks, title="动态规划")

    prefix = chunks[0].metadata["context_prefix"]
    assert "动态规划" in prefix
    assert "1/1" in prefix
    assert chunks[0].text.startswith(prefix)
    assert chunks[0].metadata["contextualized_by"] == "rule"
    assert chunks[0].text.endswith("状态转移方程如下。后面还有解释")


def test_transform_is_idempotent() -> None:
    """重复调用不会重复加前缀（metadata 已存在则跳过）。"""
    contextualizer = Contextualizer(_settings())
    chunks = [_chunk("正文")]

    contextualizer.transform(chunks, title="标题")
    first_text = chunks[0].text
    contextualizer.transform(chunks, title="标题")

    assert chunks[0].text == first_text


def test_llm_mode_uses_model_output_and_caches(tmp_path: Path) -> None:
    """LLM 模式采用模型输出；第二次调用命中缓存，不再请求模型。"""
    fake = _FakeLLM(content="动态规划的状态定义与初始化")
    contextualizer = Contextualizer(_settings(mode="llm", max_workers=1), llm=fake)
    contextualizer.cache_dir = tmp_path
    chunks = [_chunk("dp[i] = max(dp[i-1], dp[i-2] + cost)")]

    contextualizer.transform(chunks, title="动态规划")
    assert chunks[0].metadata["context_prefix"] == "动态规划的状态定义与初始化"
    assert fake.calls == 1

    # 新实例 + 同一缓存目录：应完全命中缓存。
    chunks2 = [_chunk("dp[i] = max(dp[i-1], dp[i-2] + cost)")]
    contextualizer2 = Contextualizer(_settings(mode="llm", max_workers=1), llm=fake)
    contextualizer2.cache_dir = tmp_path
    contextualizer2.transform(chunks2, title="动态规划")

    assert fake.calls == 1
    assert chunks2[0].metadata["context_prefix"] == "动态规划的状态定义与初始化"


def test_llm_failure_falls_back_to_rule(tmp_path: Path) -> None:
    """LLM 抛异常时该块回退规则前缀，整体不失败。"""
    fake = _FakeLLM(error=RuntimeError("rate limited"))
    contextualizer = Contextualizer(_settings(mode="llm", max_workers=1), llm=fake)
    contextualizer.cache_dir = tmp_path
    chunks = [_chunk("完全背包问题")]

    contextualizer.transform(chunks, title="动态规划")

    assert chunks[0].metadata["context_prefix"]
    assert "动态规划" in chunks[0].metadata["context_prefix"]


def test_prefix_is_clipped() -> None:
    """超长前缀被裁剪到上限以内。"""
    fake = _FakeLLM(content="很长的描述" * 100)
    contextualizer = Contextualizer(
        _settings(mode="llm", max_workers=1, max_prefix_chars=20), llm=fake
    )
    chunks = [_chunk("正文")]

    contextualizer.transform(chunks, title="标题")

    assert len(chunks[0].metadata["context_prefix"]) <= 20


def test_invalid_max_prefix_chars_raises() -> None:
    """非法配置在构造期即失败。"""
    with pytest.raises(ValueError, match="max_prefix_chars"):
        Contextualizer(_settings(max_prefix_chars=0))
