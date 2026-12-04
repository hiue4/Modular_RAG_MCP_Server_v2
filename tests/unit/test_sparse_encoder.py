"""``SparseEncoder`` 的单元测试（规格 9.5.2）。

覆盖点：

- 必须与共享分词器 ``src.core.text_tokenizer.tokenize`` 完全一致（索引/查询一致性）。
- ``term_frequencies`` / ``doc_length`` / ``unique_terms`` 的统计口径。
- 输出顺序与输入对齐；空输入与空文本的边界行为。
- ``min_term_length`` 参数校验与 ``get_corpus_stats`` 的 DF/avg 计算。

设计原则：

- 一致性用例直接调用共享分词器做对拍，而不是硬编码 token 列表：这样分词器升级时
  测试仍然表达"两边必须相同"的契约。
"""

from __future__ import annotations

from collections import Counter

import pytest

from src.core.text_tokenizer import tokenize
from src.core.types import Chunk
from src.ingestion.embedding import SparseEncoder

pytestmark = pytest.mark.unit


def _chunk(text: str, index: int = 0) -> Chunk:
    """构造一个测试 Chunk。

    Args:
        text: 块正文。
        index: 块序号。

    Returns:
        满足 ``Chunk`` 契约的实例。
    """
    return Chunk(
        id=f"doc_test_{index:04d}_abcd1234",
        text=text,
        metadata={"source_path": "docs/a.pdf", "chunk_index": index},
    )


def test_matches_shared_tokenizer() -> None:
    """词频/长度/去重词数必须与共享分词器的输出逐项一致。"""
    encoder = SparseEncoder()
    text = "RAG 与 BM25 检索增强 machine-learning 与 RAG"
    expected_tokens = tokenize(text)
    assert expected_tokens

    stats = encoder.encode([_chunk(text)])[0]

    assert stats["chunk_id"] == "doc_test_0000_abcd1234"
    assert stats["term_frequencies"] == dict(Counter(expected_tokens))
    assert stats["doc_length"] == len(expected_tokens)
    assert stats["unique_terms"] == len(set(expected_tokens))


def test_term_frequency_counts_repetitions() -> None:
    """``doc_length`` 计重复（token 总数），``unique_terms`` 计去重词数。"""
    encoder = SparseEncoder()

    stats = encoder.encode([_chunk("rag rag rag bm25")])[0]

    assert stats["term_frequencies"] == {"rag": 3, "bm25": 1}
    assert stats["doc_length"] == 4
    assert stats["unique_terms"] == 2


def test_encode_preserves_input_order() -> None:
    """输出列表必须与输入 chunk 顺序一一对应。"""
    encoder = SparseEncoder()
    chunks = [_chunk("alpha beta", 0), _chunk("gamma delta", 1), _chunk("epsilon", 2)]

    stats = encoder.encode(chunks)

    assert [item["chunk_id"] for item in stats] == [chunk.id for chunk in chunks]


def test_empty_input_returns_empty_list() -> None:
    """空输入返回空列表（纯统计语义）。"""
    assert SparseEncoder().encode([]) == []


def test_empty_text_yields_zero_statistics() -> None:
    """空文本不抛错，得到 doc_length=0、空词频。"""
    stats = SparseEncoder().encode([_chunk("")])[0]

    assert stats["term_frequencies"] == {}
    assert stats["doc_length"] == 0
    assert stats["unique_terms"] == 0


def test_min_term_length_validation_and_effect() -> None:
    """min_term_length < 1 非法；设为 1 时单字母 ASCII token 被保留。"""
    with pytest.raises(ValueError, match="min_term_length"):
        SparseEncoder(min_term_length=0)

    stats = SparseEncoder(min_term_length=1).encode([_chunk("a b RAG")])[0]

    assert "a" in stats["term_frequencies"]
    assert "rag" in stats["term_frequencies"]


def test_lowercase_flag_is_forwarded() -> None:
    """lowercase=False 时保留原始大小写，证明参数确实传给了共享分词器。"""
    stats = SparseEncoder(lowercase=False).encode([_chunk("RAG Retrieval")])[0]

    assert "RAG" in stats["term_frequencies"]
    assert "rag" not in stats["term_frequencies"]


def test_get_corpus_stats_counts_document_frequency() -> None:
    """DF 统计"包含该词的文档数"，平均长度 = 总 token / 文档数。"""
    encoder = SparseEncoder()
    encoded = [
        {"chunk_id": "a", "term_frequencies": {"rag": 2, "bm25": 1}, "doc_length": 3},
        {"chunk_id": "b", "term_frequencies": {"rag": 1}, "doc_length": 1},
    ]

    stats = encoder.get_corpus_stats(encoded)

    assert stats["num_docs"] == 2
    assert stats["avg_doc_length"] == 2.0
    assert stats["document_frequency"] == {"rag": 2, "bm25": 1}


def test_get_corpus_stats_empty_corpus() -> None:
    """空语料返回零值结构，避免下游除零。"""
    assert SparseEncoder().get_corpus_stats([]) == {
        "num_docs": 0,
        "avg_doc_length": 0.0,
        "document_frequency": {},
    }
