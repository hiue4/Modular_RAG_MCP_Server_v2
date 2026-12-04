"""``VectorUpserter`` 的 ID 算法与幂等测试（规格 9.6.1 / 15.3 幂等测试）。

覆盖点：

- ``vector_id`` 精确算法（路径哈希 + 4 位序号 + transform 后正文哈希）。
- metadata 冗余 ``text`` 与 ``chunk_id``。
- 长度不等 / 缺字段 / 空向量 / 空输入 → ``ValueError``；底层失败 → ``RuntimeError``。
- 同一输入两次 upsert：ID 相同、假 store 记录数不变（幂等）。
- ``upsert_batch`` 展平后单次写入。

设计原则：

- 用假 ``BaseVectorStore`` 记录写入，避免依赖真实 Chroma 的磁盘副作用；
  ID 与 metadata 契约才是本模块的职责。
"""

from __future__ import annotations

import hashlib
from typing import Any

import pytest

from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.ingestion.storage.vector_upserter import VectorUpserter

pytestmark = pytest.mark.unit


class FakeVectorStore:
    """按 id 覆盖写的内存假向量库。"""

    def __init__(self, error: Exception | None = None) -> None:
        """初始化空库。

        Args:
            error: 非 None 时 ``upsert`` 直接抛出该异常。
        """
        self.records: dict[str, dict[str, Any]] = {}
        self.calls: list[dict[str, Any]] = []
        self.error = error

    def upsert(
        self,
        records: list[dict[str, Any]],
        trace: object = None,
        **kwargs: Any,
    ) -> None:
        """按 id 覆盖写入记录。

        Args:
            records: 待写入记录。
            trace: 调用方透传的 trace。
            **kwargs: 预留参数。

        Raises:
            Exception: 构造时传入了 ``error`` 则原样抛出。
        """
        self.calls.append({"records": records, "trace": trace})
        if self.error is not None:
            raise self.error
        for record in records:
            self.records[record["id"]] = record


def _make_upserter(store: object, collection: str = "demo") -> VectorUpserter:
    """绕过真实工厂，构造绑定假 store 的 VectorUpserter。

    Args:
        store: 假向量库实例。
        collection: collection 名。

    Returns:
        可直接调用 ``upsert`` 的实例。

    Note:
        只跳过 ``__init__``（它会创建真实 Chroma）；其余方法逻辑完整保留。
    """
    upserter = VectorUpserter.__new__(VectorUpserter)
    upserter._settings = None  # noqa: SLF001 - 构造期才需要的字段
    upserter._collection_name = collection  # noqa: SLF001
    upserter._vector_store = store  # noqa: SLF001
    return upserter


def _chunk(
    text: str,
    index: int = 0,
    metadata: dict[str, Any] | None = None,
) -> Chunk:
    """构造一个带 source_path/chunk_index 的测试 Chunk。

    Args:
        text: 块正文。
        index: 块序号。
        metadata: 可选的完整 metadata 覆盖（用于构造缺字段用例）。

    Returns:
        满足 ``Chunk`` 契约的实例。
    """
    payload: dict[str, Any] = {"source_path": "docs/a.pdf", "chunk_index": index}
    if metadata is not None:
        payload = metadata
    return Chunk(
        id=f"doc_test_{index:04d}_feedface",
        text=text,
        metadata=payload,
    )


def _expected_id(source_path: str, index: int, content: str) -> str:
    """按规格 9.6.1 计算期望的 vector_id。

    Args:
        source_path: 源文件路径。
        index: 块序号。
        content: transform 后的正文。

    Returns:
        形如 ``{hash8}_{index:04d}_{hash8}`` 的字符串。
    """
    source_hash = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:8]
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
    return f"{source_hash}_{index:04d}_{content_hash}"


def test_vector_id_algorithm_and_order() -> None:
    """vector_id 必须严格按规格算法生成，且顺序与输入一致。"""
    store = FakeVectorStore()
    upserter = _make_upserter(store)
    chunks = [_chunk("alpha", 0), _chunk("beta", 1)]

    vector_ids = upserter.upsert(chunks, [[0.1, 0.2], [0.3, 0.4]])

    assert vector_ids == [
        _expected_id("docs/a.pdf", 0, "alpha"),
        _expected_id("docs/a.pdf", 1, "beta"),
    ]
    assert list(store.records) == vector_ids


def test_records_redundantly_store_text_and_chunk_id() -> None:
    """记录 metadata 必须冗余 ``text`` 与 ``chunk_id``（检索回显依赖）。"""
    store = FakeVectorStore()
    upserter = _make_upserter(store)
    chunk = _chunk("正文内容", 3)

    vector_ids = upserter.upsert([chunk], [[0.5]])

    record = store.records[vector_ids[0]]
    assert record["id"] == vector_ids[0]
    assert record["vector"] == [0.5]
    assert record["metadata"]["text"] == "正文内容"
    assert record["metadata"]["chunk_id"] == vector_ids[0]
    assert record["metadata"]["source_path"] == "docs/a.pdf"
    assert record["metadata"]["chunk_index"] == 3


def test_upsert_is_idempotent_for_same_input() -> None:
    """同一输入两次 upsert：ID 相同、store 记录数不变。"""
    store = FakeVectorStore()
    upserter = _make_upserter(store)
    chunks = [_chunk("alpha", 0), _chunk("beta", 1)]
    vectors = [[0.1, 0.2], [0.3, 0.4]]

    first_ids = upserter.upsert(chunks, vectors)
    second_ids = upserter.upsert(chunks, vectors)

    assert first_ids == second_ids
    assert len(store.records) == 2
    assert len(store.calls) == 2


def test_content_change_produces_new_versioned_id() -> None:
    """正文变化生成新 ID（自然版本化），旧版本仍留在库里。"""
    store = FakeVectorStore()
    upserter = _make_upserter(store)

    old_id = upserter.upsert([_chunk("old text", 0)], [[0.1]])[0]
    new_id = upserter.upsert([_chunk("new text", 0)], [[0.2]])[0]

    assert old_id != new_id
    assert set(store.records) == {old_id, new_id}


def test_upsert_rejects_length_mismatch() -> None:
    """chunks 与 vectors 长度不等必须 ValueError（防止向量错位）。"""
    upserter = _make_upserter(FakeVectorStore())

    with pytest.raises(ValueError, match="length mismatch"):
        upserter.upsert([_chunk("a", 0), _chunk("b", 1)], [[0.1]])


def test_upsert_rejects_empty_inputs() -> None:
    """空 chunks 或空 vectors 都必须 ValueError。"""
    upserter = _make_upserter(FakeVectorStore())

    with pytest.raises(ValueError, match="non-empty"):
        upserter.upsert([], [])

    with pytest.raises(ValueError, match="non-empty"):
        upserter.upsert([_chunk("a")], [])


@pytest.mark.parametrize(
    ("metadata", "missing_key"),
    [
        ({"chunk_index": 0}, "source_path"),
        ({"source_path": "docs/a.pdf"}, "chunk_index"),
    ],
)
def test_upsert_rejects_missing_required_metadata(
    metadata: dict[str, Any], missing_key: str
) -> None:
    """metadata 缺 ``source_path`` / ``chunk_index`` 必须 ValueError。"""
    upserter = _make_upserter(FakeVectorStore())

    with pytest.raises(ValueError, match=missing_key):
        upserter.upsert([_chunk("text", 0, metadata)], [[0.1]])


def test_upsert_rejects_empty_vector() -> None:
    """空向量会被 Chroma 拒绝，必须提前给语义化 ValueError。"""
    upserter = _make_upserter(FakeVectorStore())

    with pytest.raises(ValueError, match="Empty or invalid vector"):
        upserter.upsert([_chunk("text")], [[]])


def test_upsert_wraps_store_failure_as_runtime_error() -> None:
    """底层 upsert 失败时包装 RuntimeError 并带 collection 名。"""
    upserter = _make_upserter(FakeVectorStore(error=OSError("disk full")))

    with pytest.raises(RuntimeError, match="demo") as excinfo:
        upserter.upsert([_chunk("text")], [[0.1]])

    assert "disk full" in str(excinfo.value)


def test_upsert_passes_trace_to_store() -> None:
    """trace 必须原样透传给底层 store。"""
    store = FakeVectorStore()
    upserter = _make_upserter(store)
    trace = TraceContext(trace_type="ingestion")

    upserter.upsert([_chunk("text")], [[0.1]], trace)

    assert store.calls[0]["trace"] is trace


def test_upsert_batch_flattens_into_single_call() -> None:
    """多批输入展平后只调用一次底层 upsert，顺序保持。"""
    store = FakeVectorStore()
    upserter = _make_upserter(store)

    vector_ids = upserter.upsert_batch(
        [
            ([_chunk("a", 0)], [[0.1]]),
            ([_chunk("b", 1), _chunk("c", 2)], [[0.2], [0.3]]),
        ]
    )

    assert len(vector_ids) == 3
    assert len(store.calls) == 1
    assert vector_ids[1] == _expected_id("docs/a.pdf", 1, "b")


def test_upsert_batch_rejects_empty_batches() -> None:
    """空批次列表必须 ValueError。"""
    upserter = _make_upserter(FakeVectorStore())

    with pytest.raises(ValueError, match="at least one batch"):
        upserter.upsert_batch([])


def test_properties_expose_collection_and_store() -> None:
    """``collection_name`` / ``vector_store`` 只读属性必须回显注入值。"""
    store = FakeVectorStore()
    upserter = _make_upserter(store, collection="papers")

    assert upserter.collection_name == "papers"
    assert upserter.vector_store is store
