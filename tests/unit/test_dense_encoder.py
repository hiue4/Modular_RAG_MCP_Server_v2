"""``DenseEncoder`` 的单元测试（规格 9.5.1）。

覆盖点：

- 按 ``batch_size`` 分批：调用次数、每批条数与返回顺序。
- 空输入 / 空文本 ``ValueError``（错误信息带 index 与 chunk id）。
- 批返回数量不符、维度不一致、批调用失败统一包装 ``RuntimeError``。
- ``batch_size <= 0`` 构造期 ``ValueError``。
- trace 原样透传给底层 Embedding。

设计原则：

- 用假 ``BaseEmbedding`` 精确控制每批返回，不触网、不读配置。
"""

from __future__ import annotations

import pytest

from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.ingestion.embedding import DenseEncoder
from src.libs.embedding import BaseEmbedding

pytestmark = pytest.mark.unit


class FakeEmbedding(BaseEmbedding):
    """可预置返回向量或异常的假 Embedding 后端。"""

    def __init__(
        self,
        vectors: list[list[float]] | None = None,
        error: Exception | None = None,
    ) -> None:
        """保存假返回。

        Args:
            vectors: 非 None 时所有批都返回这一份固定列表（用于构造非法响应）。
            error: 非 None 时 ``embed`` 直接抛出。
        """
        self.vectors = vectors
        self.error = error
        self.calls: list[dict[str, object]] = []

    def embed(self, texts: list[str], trace: object = None, **kwargs: object) -> list[list[float]]:
        """记录调用并返回预置向量。

        Args:
            texts: 本批文本。
            trace: 调用方透传的 trace。
            **kwargs: 预留参数。

        Returns:
            与 ``texts`` 等长的向量列表（默认按文本长度生成）。

        Raises:
            Exception: 构造时传入了 ``error`` 则原样抛出。
        """
        self.calls.append({"texts": list(texts), "trace": trace})
        if self.error is not None:
            raise self.error
        if self.vectors is not None:
            return self.vectors
        return [[float(len(text)), float(index)] for index, text in enumerate(texts)]

    def get_dimension(self) -> int:
        """返回假向量的维度。"""
        return 2


def _chunk(text: str, index: int = 0) -> Chunk:
    """构造一个测试 Chunk。

    Args:
        text: 块正文。
        index: 块序号。

    Returns:
        满足 ``Chunk`` 契约的实例。
    """
    return Chunk(
        id=f"doc_test_{index:04d}_beefcafe",
        text=text,
        metadata={"source_path": "docs/a.pdf", "chunk_index": index},
    )


def test_encode_splits_into_expected_batches() -> None:
    """5 个块、批大小 2 时应产生 3 批（2/2/1）且调用顺序一致。"""
    embedding = FakeEmbedding()
    encoder = DenseEncoder(embedding, batch_size=2)
    chunks = [_chunk(f"text-{index}", index) for index in range(5)]

    vectors = encoder.encode(chunks)

    assert [len(call["texts"]) for call in embedding.calls] == [2, 2, 1]
    assert len(vectors) == 5
    assert [call["texts"] for call in embedding.calls] == [
        ["text-0", "text-1"],
        ["text-2", "text-3"],
        ["text-4"],
    ]


def test_encode_preserves_input_order() -> None:
    """返回向量必须按输入顺序对齐（第 i 个向量属于第 i 个 chunk）。"""
    embedding = FakeEmbedding()
    encoder = DenseEncoder(embedding, batch_size=10)
    chunks = [_chunk("a"), _chunk("bb", 1), _chunk("ccc", 2)]

    vectors = encoder.encode(chunks)

    assert vectors == [[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]]


def test_encode_passes_trace_to_backend() -> None:
    """trace 必须原样透传给 ``Embedding.embed``。"""
    embedding = FakeEmbedding()
    encoder = DenseEncoder(embedding, batch_size=10)
    trace = TraceContext(trace_type="ingestion")

    encoder.encode([_chunk("hello")], trace)

    assert embedding.calls[0]["trace"] is trace


def test_encode_rejects_empty_chunk_list() -> None:
    """空输入是上游断链信号，必须 ValueError。"""
    encoder = DenseEncoder(FakeEmbedding())

    with pytest.raises(ValueError, match="at least one chunk"):
        encoder.encode([])


def test_encode_rejects_blank_text_with_location() -> None:
    """任一 chunk 文本为空/纯空白即 ValueError，错误信息含下标与 id。"""
    encoder = DenseEncoder(FakeEmbedding())
    chunks = [_chunk("ok"), _chunk("   ", 1)]

    with pytest.raises(ValueError, match="index 1") as excinfo:
        encoder.encode(chunks)

    assert chunks[1].id in str(excinfo.value)


def test_encode_wraps_batch_failure_as_runtime_error() -> None:
    """底层 Embedding 抛异常时包装成 RuntimeError 并保留批区间。"""
    encoder = DenseEncoder(FakeEmbedding(error=ValueError("backend down")), batch_size=2)

    with pytest.raises(RuntimeError, match="Failed to encode batch 0-2") as excinfo:
        encoder.encode([_chunk("a"), _chunk("b", 1)])

    assert "backend down" in str(excinfo.value)


def test_encode_rejects_batch_count_mismatch() -> None:
    """批返回数量与批文本数不一致必须 RuntimeError（避免向量错位）。"""
    encoder = DenseEncoder(FakeEmbedding(vectors=[[0.1], [0.2], [0.3]]), batch_size=2)

    with pytest.raises(RuntimeError, match="returned 3 vectors for 2 texts"):
        encoder.encode([_chunk("a"), _chunk("b", 1)])


def test_encode_rejects_dimension_mismatch() -> None:
    """同一批内向量维度不一致必须 RuntimeError，以第一条为基准。"""
    embedding = FakeEmbedding(vectors=[[0.1], [0.2, 0.3], [0.4]])
    encoder = DenseEncoder(embedding, batch_size=3)
    chunks = [_chunk("a"), _chunk("b", 1), _chunk("c", 2)]

    with pytest.raises(RuntimeError, match="dimension mismatch at index 1"):
        encoder.encode(chunks)


def test_batch_size_must_be_positive() -> None:
    """批大小 <= 0 在构造期即失败。"""
    with pytest.raises(ValueError, match="batch_size must be positive"):
        DenseEncoder(FakeEmbedding(), batch_size=0)


class _FlakyEmbedding(FakeEmbedding):
    """前 N 次调用失败、之后成功的假 Embedding（验证重试）。"""

    def __init__(self, failures: int) -> None:
        """初始化失败次数。

        Args:
            failures: 前多少次调用抛异常。

        Note:
            继承 FakeEmbedding 复用 calls 记录与向量生成逻辑。
        """
        super().__init__()
        self._remaining_failures = failures

    def embed(self, texts: list[str], trace: object = None, **kwargs: object) -> list[list[float]]:
        """前 ``failures`` 次抛错，之后正常返回。

        Args:
            texts: 本批文本。
            trace: 透传的 trace。
            **kwargs: 预留。

        Returns:
            向量列表。

        Raises:
            RuntimeError: 仍处于"失败阶段"时。
        """
        self.calls.append({"texts": list(texts), "trace": trace})
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise RuntimeError("transient 400")
        return [[float(len(text)), float(index)] for index, text in enumerate(texts)]


def test_encode_retries_transient_failure() -> None:
    """瞬时失败应自动重试，最终成功且总共调用 2 次。"""
    embedding = _FlakyEmbedding(failures=1)
    encoder = DenseEncoder(embedding, batch_size=2)

    vectors = encoder.encode([_chunk("aa"), _chunk("bbb", 1)])

    assert len(vectors) == 2
    assert len(embedding.calls) == 2  # 第一次失败 + 一次重试成功


def test_encode_truncates_overlong_text() -> None:
    """超过 MAX_EMBED_CHARS 的 chunk 截断后再送编码，避免整批 400。"""
    from src.ingestion.embedding.dense_encoder import MAX_EMBED_CHARS

    embedding = FakeEmbedding()
    encoder = DenseEncoder(embedding, batch_size=10)

    vectors = encoder.encode([_chunk("x" * (MAX_EMBED_CHARS + 500))])

    assert len(vectors) == 1
    assert len(embedding.calls[0]["texts"][0]) == MAX_EMBED_CHARS

    with pytest.raises(ValueError, match="batch_size must be positive"):
        DenseEncoder(FakeEmbedding(), batch_size=-3)
