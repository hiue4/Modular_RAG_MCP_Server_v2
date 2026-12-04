"""``BatchProcessor`` 的单元测试（规格 9.5.3）。

覆盖点：

- 批数 / 每批条数 / 批内顺序（先 dense 后 sparse）。
- 单批失败只计 ``failed_chunks`` 并继续后续批（失败隔离）。
- trace 动态 stage 名：``batch_0`` / ``batch_1_error`` / ``batch_processing``。
- 空输入与非法 ``batch_size`` 的 ``ValueError``。

设计原则：

- 两个编码器都用假实现：本模块的契约是"分批 + 对齐 + 失败隔离"，不是编码本身。
- 失败批用"dense 抛错"模拟，同时验证 sparse 不会在该批被调用（dense 先行的语义）。
"""

from __future__ import annotations

import pytest

from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.ingestion.embedding import BatchProcessor, BatchResult

pytestmark = pytest.mark.unit


class FakeDenseEncoder:
    """按批返回固定向量、可指定失败批的假稠密编码器。"""

    def __init__(self, fail_batches: set[int] | None = None) -> None:
        """保存失败批集合。

        Args:
            fail_batches: 需要抛错的批序号（0 基）。
        """
        self.fail_batches = fail_batches or set()
        self.calls: list[list[str]] = []

    def encode(self, chunks: list[Chunk], trace: object = None) -> list[list[float]]:
        """编码一批 chunk（或按配置抛错）。

        Args:
            chunks: 本批块。
            trace: 调用方透传的 trace。

        Returns:
            与批等长的二维向量。

        Raises:
            RuntimeError: 当前批序号在 ``fail_batches`` 中时。
        """
        batch_index = len(self.calls)
        self.calls.append([chunk.id for chunk in chunks])
        if batch_index in self.fail_batches:
            raise RuntimeError(f"dense boom on batch {batch_index}")
        return [[float(index), 0.5] for index, _ in enumerate(chunks)]


class FakeSparseEncoder:
    """返回最小合法统计项的假稀疏编码器。"""

    def __init__(self) -> None:
        """初始化调用记录。"""
        self.calls: list[list[str]] = []

    def encode(self, chunks: list[Chunk], trace: object = None) -> list[dict[str, object]]:
        """为一组 chunk 产出词频统计。

        Args:
            chunks: 本批块。
            trace: 调用方透传的 trace。

        Returns:
            与批等长的统计项列表。
        """
        self.calls.append([chunk.id for chunk in chunks])
        return [
            {
                "chunk_id": chunk.id,
                "term_frequencies": {"term": 1},
                "doc_length": 1,
                "unique_terms": 1,
            }
            for chunk in chunks
        ]


def _chunk(index: int) -> Chunk:
    """构造一个测试 Chunk。

    Args:
        index: 块序号（同时用于 id）。

    Returns:
        满足 ``Chunk`` 契约的实例。
    """
    return Chunk(
        id=f"doc_test_{index:04d}_1234abcd",
        text=f"text {index}",
        metadata={"source_path": "docs/a.pdf", "chunk_index": index},
    )


def test_process_creates_expected_batches() -> None:
    """5 个块、批大小 2 → 3 批（2/2/1），成功计数正确。"""
    dense = FakeDenseEncoder()
    sparse = FakeSparseEncoder()
    processor = BatchProcessor(dense, sparse, batch_size=2)

    result = processor.process([_chunk(index) for index in range(5)])

    assert result.batch_count == 3
    assert [len(call) for call in dense.calls] == [2, 2, 1]
    assert result.successful_chunks == 5
    assert result.failed_chunks == 0
    assert len(result.dense_vectors) == 5
    assert len(result.sparse_stats) == 5
    assert result.total_time >= 0.0


def test_process_calls_dense_before_sparse_per_batch() -> None:
    """批内必须先 dense 后 sparse；dense 失败时该批不调用 sparse。"""
    dense = FakeDenseEncoder(fail_batches={1})
    sparse = FakeSparseEncoder()
    processor = BatchProcessor(dense, sparse, batch_size=2)

    result = processor.process([_chunk(index) for index in range(5)])

    assert dense.calls == [
        ["doc_test_0000_1234abcd", "doc_test_0001_1234abcd"],
        ["doc_test_0002_1234abcd", "doc_test_0003_1234abcd"],
        ["doc_test_0004_1234abcd"],
    ]
    assert sparse.calls == [
        ["doc_test_0000_1234abcd", "doc_test_0001_1234abcd"],
        ["doc_test_0004_1234abcd"],
    ]
    assert result.successful_chunks == 3
    assert result.failed_chunks == 2
    assert result.batch_count == 3
    assert len(result.dense_vectors) == 3
    assert len(result.sparse_stats) == 3


def test_failed_batch_is_isolated_and_later_batches_continue() -> None:
    """失败批不产出占位数据，但后续批仍必须被处理。"""
    processor = BatchProcessor(
        FakeDenseEncoder(fail_batches={0}), FakeSparseEncoder(), batch_size=2
    )

    result = processor.process([_chunk(index) for index in range(4)])

    assert result.successful_chunks == 2
    assert result.failed_chunks == 2
    assert result.batch_count == 2
    assert result.dense_vectors == [[0.0, 0.5], [1.0, 0.5]]


def test_trace_records_dynamic_stage_names() -> None:
    """trace 必须依次记录 ``batch_i`` / ``batch_i_error`` / ``batch_processing``。"""
    processor = BatchProcessor(
        FakeDenseEncoder(fail_batches={1}), FakeSparseEncoder(), batch_size=2
    )
    trace = TraceContext(trace_type="ingestion")

    processor.process([_chunk(index) for index in range(5)], trace)

    assert [stage["stage"] for stage in trace.stages] == [
        "batch_0",
        "batch_1_error",
        "batch_1",
        "batch_2",
        "batch_processing",
    ]
    error_payload = trace.get_stage_data("batch_1_error")
    assert error_payload is not None
    assert error_payload["batch_size"] == 2
    assert "dense boom" in error_payload["error"]

    failed_batch = trace.get_stage_data("batch_1")
    assert failed_batch is not None
    assert failed_batch["chunks_processed"] == 0
    assert failed_batch["batch_size"] == 2

    summary = trace.get_stage_data("batch_processing")
    assert summary is not None
    assert summary["total_chunks"] == 5
    assert summary["batch_count"] == 3
    assert summary["batch_size"] == 2
    assert summary["successful_chunks"] == 3
    assert summary["failed_chunks"] == 2


def test_process_requires_at_least_one_chunk() -> None:
    """空输入必须 ValueError（不应静默成功）。"""
    processor = BatchProcessor(FakeDenseEncoder(), FakeSparseEncoder())

    with pytest.raises(ValueError, match="at least one chunk"):
        processor.process([])


def test_batch_size_must_be_positive() -> None:
    """批大小 <= 0 在构造期失败。"""
    with pytest.raises(ValueError, match="batch_size must be positive"):
        BatchProcessor(FakeDenseEncoder(), FakeSparseEncoder(), batch_size=0)

    with pytest.raises(ValueError, match="batch_size must be positive"):
        BatchProcessor(FakeDenseEncoder(), FakeSparseEncoder(), batch_size=-1)


def test_batch_result_to_dict() -> None:
    """``to_dict`` 输出六个字段且向量列表按引用保留。"""
    vectors = [[0.1, 0.2]]
    result = BatchResult(
        dense_vectors=vectors,
        sparse_stats=[{"chunk_id": "a"}],
        batch_count=1,
        total_time=0.01,
        successful_chunks=1,
        failed_chunks=0,
    )

    payload = result.to_dict()

    assert payload == {
        "dense_vectors": vectors,
        "sparse_stats": [{"chunk_id": "a"}],
        "batch_count": 1,
        "total_time": 0.01,
        "successful_chunks": 1,
        "failed_chunks": 0,
    }
    assert payload["dense_vectors"] is vectors
