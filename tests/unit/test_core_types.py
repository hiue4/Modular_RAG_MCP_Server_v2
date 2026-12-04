"""核心数据契约（src/core/types.py）的单元测试。

覆盖点：

- ``Document`` / ``Chunk`` 的 ``source_path`` 强制校验。
- ``RetrievalResult`` 的 chunk_id / score 构造期校验（含 bool 陷阱）。
- 四类对象的 ``to_dict`` / ``from_dict`` 往返一致。
- ``ChunkRecord.from_chunk`` 的 metadata 隔离语义。

设计原则：
- 这些类型是全项目数据总线，测试只断言"契约"，不掺业务逻辑。
"""

from __future__ import annotations

import pytest

from src.core.types import Chunk, ChunkRecord, Document, ProcessedQuery, RetrievalResult


def _chunk(**overrides) -> Chunk:
    """构造一个合法 Chunk（供各用例复用/局部覆盖）。

    Args:
        **overrides: 覆盖默认字段的键值。

    Returns:
        合法 Chunk 实例。

    Note:
        默认 metadata 一定带 source_path，因为这是 Chunk 的构造期硬约束。
    """
    data = {
        "id": "doc_abcd_0000_1a2b3c4d",
        "text": "示例正文",
        "metadata": {"source_path": "documents/demo.pdf", "chunk_index": 0},
        "source_ref": "doc_abcd",
    }
    data.update(overrides)
    return Chunk(**data)  # type: ignore[arg-type]


def test_document_requires_source_path() -> None:
    """缺 source_path 的 Document 构造即失败。"""
    with pytest.raises(ValueError):
        Document(id="d1", text="x", metadata={"doc_type": "pdf"})


def test_document_roundtrip() -> None:
    """to_dict / from_dict 往返后字段一致。"""
    doc = Document(
        id="d1",
        text="# T\n正文",
        metadata={"source_path": "a.pdf", "images": [{"id": "i1"}]},
    )

    restored = Document.from_dict(doc.to_dict())

    assert restored.id == doc.id
    assert restored.text == doc.text
    assert restored.metadata["images"][0]["id"] == "i1"


def test_chunk_requires_source_path() -> None:
    """Chunk 也强制要求 source_path（引用生成与按文件删除的锚点）。"""
    with pytest.raises(ValueError):
        Chunk(id="c1", text="x", metadata={"chunk_index": 0})


def test_retrieval_result_validates_chunk_id() -> None:
    """空 chunk_id 会破坏 RRF 去重与回查，构造期必须拒绝。"""
    with pytest.raises(ValueError):
        RetrievalResult(chunk_id="  ", score=0.5, text="x", metadata={})


def test_retrieval_result_rejects_bool_score() -> None:
    """True 虽然是 int 子类，但不能当相关性分数。"""
    with pytest.raises(ValueError):
        RetrievalResult(chunk_id="c1", score=True, text="x", metadata={})  # type: ignore[arg-type]


def test_retrieval_result_rejects_non_numeric_score() -> None:
    """字符串分数必须被拒绝。"""
    with pytest.raises(ValueError):
        RetrievalResult(chunk_id="c1", score="0.9", text="x", metadata={})  # type: ignore[arg-type]


def test_retrieval_result_normalizes_score_to_float() -> None:
    """int 分会统一转 float，避免下游 round 得到 int。"""
    result = RetrievalResult(chunk_id="c1", score=1, text="x", metadata={})

    assert isinstance(result.score, float)
    assert result.score == 1.0


def test_retrieval_result_roundtrip() -> None:
    """to_dict / from_dict 往返一致。"""
    original = RetrievalResult(
        chunk_id="c1", score=0.25, text="t", metadata={"source_path": "a.pdf"}
    )

    restored = RetrievalResult.from_dict(original.to_dict())

    assert restored.chunk_id == original.chunk_id
    assert restored.score == pytest.approx(0.25)


def test_chunk_record_from_chunk_isolates_metadata() -> None:
    """from_chunk 的 metadata 是拷贝：改记录不应影响原 chunk。"""
    chunk = _chunk()

    record = ChunkRecord.from_chunk(chunk)
    record.metadata["title"] = "注入的标题"

    assert "title" not in chunk.metadata
    assert record.id == chunk.id


def test_processed_query_defaults() -> None:
    """ProcessedQuery 的 expanded_terms / filters 有独立默认值（不共享可变对象）。"""
    first = ProcessedQuery(original_query="q1", keywords=["a"])
    second = ProcessedQuery(original_query="q2", keywords=["b"])

    first.filters["collection"] = "x"
    first.expanded_terms.append("y")

    assert second.filters == {}
    assert second.expanded_terms == []


def test_chunk_roundtrip_keeps_offsets() -> None:
    """带 offsets 的 Chunk 往返后可选字段不丢。"""
    chunk = _chunk(start_offset=10, end_offset=20)

    restored = Chunk.from_dict(chunk.to_dict())

    assert restored.start_offset == 10
    assert restored.end_offset == 20
    assert restored.source_ref == "doc_abcd"
