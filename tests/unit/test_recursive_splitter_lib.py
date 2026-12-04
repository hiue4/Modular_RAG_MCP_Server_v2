"""RecursiveSplitter 单元测试：默认分隔符、参数校验、超长文本与兜底语义。

为什么需要这个文件
------------------
递归切分器是当前唯一的 Splitter 实现，``chunk_size`` / ``chunk_overlap`` 直接决定
召回质量。规格要求：默认分隔符按"段落 → 行 → 句末 → … → 逐字符"排列；overlap 必须
严格小于 size；空文本在入口即失败；超长无标点文本也必须被切成不超过上限的块。

设计原则：
- 参数解析链（显式 → settings.ingestion → 默认）用 Settings 副本验证，不依赖真实 yaml。
- 对"至少一块"契约做显式测试：底层返回空列表时回退为 ``[text]``。
- 底层异常统一包装 RuntimeError，断言异常信息带上文本长度与当前参数。

注意事项：
- ``chunk_size`` 的度量是字符数（``len``），不是 token；测试直接按 len 断言。
- 分隔符列表会做浅拷贝，测试通过修改入参列表验证实例不受影响。
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.core.settings import IngestionSettings, load_settings
from src.libs.splitter.base_splitter import BaseSplitter
from src.libs.splitter.recursive_splitter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SEPARATORS,
    RecursiveSplitter,
)

pytestmark = pytest.mark.unit


class _EmptySplitter:
    """底层切分器替身：永远返回空列表，用于验证"至少一块"兜底。"""

    def split_text(self, text: str) -> list[str]:
        """忽略输入并返回空列表。

        Args:
            text: 待切分文本（忽略）。

        Returns:
            空列表。
        """
        return []


class _BrokenSplitter:
    """底层切分器替身：split_text 必定抛错。"""

    def split_text(self, text: str) -> list[str]:
        """模拟底层实现崩溃。

        Args:
            text: 忽略。

        Raises:
            RuntimeError: 总是抛出。
        """
        raise RuntimeError("tokenizer exploded")


def test_defaults_match_spec() -> None:
    """验证契约：无配置时采用默认 chunk_size/overlap 与固定分隔符优先级。"""
    splitter = RecursiveSplitter(settings=None)

    assert splitter.chunk_size == DEFAULT_CHUNK_SIZE == 1000
    assert splitter.chunk_overlap == DEFAULT_CHUNK_OVERLAP == 200
    assert splitter.separators == DEFAULT_SEPARATORS
    assert splitter.separators == [
        "\n\n",
        "\n",
        ". ",
        "! ",
        "? ",
        "; ",
        ", ",
        " ",
        "",
    ]


def test_settings_override_defaults() -> None:
    """验证契约：settings.ingestion 的 chunk 参数作为第二优先级来源。"""
    base = load_settings()
    settings = replace(
        base,
        ingestion=IngestionSettings(
            chunk_size=60,
            chunk_overlap=10,
            splitter="recursive",
            batch_size=5,
        ),
    )

    splitter = RecursiveSplitter(settings)

    assert splitter.chunk_size == 60
    assert splitter.chunk_overlap == 10


def test_explicit_parameters_override_settings() -> None:
    """验证契约：显式构造参数优先级高于 settings.ingestion。"""
    base = load_settings()
    settings = replace(
        base,
        ingestion=IngestionSettings(
            chunk_size=60, chunk_overlap=10, splitter="recursive", batch_size=5
        ),
    )

    splitter = RecursiveSplitter(settings, chunk_size=25, chunk_overlap=2)

    assert splitter.chunk_size == 25
    assert splitter.chunk_overlap == 2


def test_separators_are_copied_from_input_list() -> None:
    """验证契约：分隔符列表是实例私有副本，调用方后续修改不影响已构造实例。"""
    separators = ["\n\n", "\n", ""]
    splitter = RecursiveSplitter(settings=None, separators=separators)

    separators.append("SHOULD-NOT-APPEAR")

    assert splitter.separators == ["\n\n", "\n", ""]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 0, "chunk_overlap": 0},
        {"chunk_size": -1, "chunk_overlap": 0},
        {"chunk_size": True, "chunk_overlap": 0},
        {"chunk_size": 10, "chunk_overlap": -1},
        {"chunk_size": 10, "chunk_overlap": 10},
        {"chunk_size": 10, "chunk_overlap": 11},
        {"chunk_size": 10, "chunk_overlap": True},
    ],
)
def test_invalid_parameters_raise_value_error(kwargs: dict[str, int]) -> None:
    """验证契约：非法 size/overlap 或 overlap >= size 在构造期抛 ValueError。"""
    with pytest.raises(ValueError):
        RecursiveSplitter(settings=None, **kwargs)


@pytest.mark.parametrize("text", ["", "   ", "\n\t\n"])
def test_empty_or_whitespace_text_raises_value_error(text: str) -> None:
    """验证契约：空/纯空白文本在切分前抛 ValueError，不返回空列表。"""
    splitter = RecursiveSplitter(settings=None)

    with pytest.raises(ValueError):
        splitter.split_text(text)


def test_non_string_text_raises_value_error() -> None:
    """验证契约：非字符串输入抛 ValueError（类型错误不包装成 RuntimeError）。"""
    splitter = RecursiveSplitter(settings=None)

    with pytest.raises(ValueError):
        splitter.split_text(None)  # type: ignore[arg-type]


def test_long_text_is_split_into_bounded_chunks() -> None:
    """验证契约：超长文本切成多块，每块长度不超过 chunk_size，且无空块。"""
    splitter = RecursiveSplitter(settings=None, chunk_size=30, chunk_overlap=5)

    chunks = splitter.split_text("字" * 200)

    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 30 for chunk in chunks)


def test_paragraph_boundaries_are_preferred() -> None:
    """验证契约：段落分隔符优先，短段落尽量保持完整、不跨段硬切。"""
    splitter = RecursiveSplitter(settings=None, chunk_size=30, chunk_overlap=0)
    paragraphs = ["A" * 20, "B" * 20, "C" * 20]

    chunks = splitter.split_text("\n\n".join(paragraphs))

    assert len(chunks) >= 2
    assert all(len(chunk) <= 30 for chunk in chunks)
    assert any("A" in chunk and "B" not in chunk for chunk in chunks)


def test_empty_underlying_result_falls_back_to_full_text() -> None:
    """验证契约：底层返回空列表时回退为 ``[text]``，保证至少一个 chunk。"""
    splitter = RecursiveSplitter(settings=None)
    splitter._splitter = _EmptySplitter()

    chunks = splitter.split_text("some text")

    assert chunks == ["some text"]


def test_underlying_failure_is_wrapped_with_context() -> None:
    """验证契约：底层异常包成 RuntimeError，消息包含文本长度与切分参数。"""
    splitter = RecursiveSplitter(settings=None, chunk_size=25, chunk_overlap=5)
    splitter._splitter = _BrokenSplitter()

    with pytest.raises(RuntimeError) as excinfo:
        splitter.split_text("x" * 100)

    message = str(excinfo.value)
    assert "length=100" in message
    assert "chunk_size=25" in message
    assert "chunk_overlap=5" in message
    assert "tokenizer exploded" in message


def test_trace_does_not_change_split_result() -> None:
    """验证契约：trace 只是旁路可观测参数，不影响切分输出。"""
    splitter = RecursiveSplitter(settings=None, chunk_size=40, chunk_overlap=5)
    text = "First sentence. " * 10

    without_trace = splitter.split_text(text)
    with_trace = splitter.split_text(text, trace=object())

    assert with_trace == without_trace


def test_validate_chunks_is_shared_contract() -> None:
    """验证契约：BaseSplitter.validate_chunks 拒绝空列表/空块，且原样返回合法列表。"""
    chunks = ["a", "b"]

    assert BaseSplitter.validate_chunks(chunks) is chunks

    with pytest.raises(ValueError):
        BaseSplitter.validate_chunks([])
    with pytest.raises(ValueError):
        BaseSplitter.validate_chunks(["a", "  "])
