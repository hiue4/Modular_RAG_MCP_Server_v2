"""DenseRetriever（src/core/query_engine/dense_retriever.py）的单元测试。

覆盖点（对应 PROJECT_SPEC 7.3）：

- 参数校验：空查询 / 非法 ``top_k`` → ``ValueError``，缺依赖 → ``RuntimeError``；
- 依赖失败 → 带上下文的 ``RuntimeError``（Embedding 与向量库两条边界）；
- ``filters`` / ``top_k`` / ``trace`` 原样透传给向量库；
- 原始 dict → ``RetrievalResult`` 的归一化，坏结果逐条跳过而不是整批失败。

全部依赖均为本地假对象，不访问网络、不需要 API Key。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.core.query_engine.dense_retriever import DenseRetriever

pytestmark = pytest.mark.unit


class FakeEmbedding:
    """记录调用参数的假 Embedding 客户端。"""

    def __init__(
        self,
        vectors: list[list[float]] | None = None,
        error: Exception | None = None,
    ) -> None:
        """保存预设返回与要抛出的异常。

        Args:
            vectors: ``embed`` 的返回值；None 表示默认向量。
            error: 非 None 时 ``embed`` 直接抛出该异常。
        """
        self.vectors = [[0.1, 0.2, 0.3]] if vectors is None else vectors
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def embed(self, texts: list[str], trace: Any | None = None) -> list[list[float]]:
        """记录入参并返回预设向量。

        Args:
            texts: 待编码文本列表。
            trace: 透传的 trace 对象。

        Returns:
            预设的向量列表。

        Raises:
            Exception: 构造时传入了 ``error`` 时原样抛出。
        """
        self.calls.append({"texts": texts, "trace": trace})
        if self.error is not None:
            raise self.error
        return self.vectors


class FakeVectorStore:
    """记录调用参数的假向量库。"""

    def __init__(
        self,
        results: Any = None,
        error: Exception | None = None,
    ) -> None:
        """保存预设返回与要抛出的异常。

        Args:
            results: ``query`` 的返回值；None 表示空列表。
            error: 非 None 时 ``query`` 直接抛出该异常。
        """
        self.results = [] if results is None else results
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def query(
        self,
        vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
    ) -> Any:
        """记录入参并返回预设结果。

        Args:
            vector: 查询向量。
            top_k: 召回条数。
            filters: 元数据过滤条件。
            trace: 透传的 trace 对象。

        Returns:
            预设的原始结果。

        Raises:
            Exception: 构造时传入了 ``error`` 时原样抛出。
        """
        self.calls.append({"vector": vector, "top_k": top_k, "filters": filters, "trace": trace})
        if self.error is not None:
            raise self.error
        return self.results


def test_retrieve_passes_filters_top_k_and_trace() -> None:
    """``top_k`` / ``filters`` / ``trace`` 必须原样透传给向量库。"""
    embedding = FakeEmbedding()
    store = FakeVectorStore(
        results=[
            {
                "id": "chunk-1",
                "score": 0.87,
                "text": "RAG 介绍",
                "metadata": {"source_path": "documents/a.pdf"},
            }
        ]
    )
    retriever = DenseRetriever(embedding_client=embedding, vector_store=store)
    trace = object()
    filters = {"collection": "papers"}

    results = retriever.retrieve("RAG 是什么", top_k=3, filters=filters, trace=trace)

    assert len(results) == 1
    assert results[0].chunk_id == "chunk-1"
    assert results[0].score == pytest.approx(0.87)
    assert results[0].text == "RAG 介绍"
    assert store.calls[0]["top_k"] == 3
    assert store.calls[0]["filters"] is filters
    assert store.calls[0]["trace"] is trace
    assert embedding.calls[0]["texts"] == ["RAG 是什么"]
    assert embedding.calls[0]["trace"] is trace


def test_default_top_k_is_used_when_none() -> None:
    """未传 ``top_k`` 时使用构造期的默认值。"""
    store = FakeVectorStore()
    retriever = DenseRetriever(
        embedding_client=FakeEmbedding(), vector_store=store, default_top_k=7
    )

    retriever.retrieve("RAG")

    assert store.calls[0]["top_k"] == 7


def test_settings_override_default_top_k() -> None:
    """提供 settings 时 ``retrieval.dense_top_k`` 优先于构造参数。"""
    settings = SimpleNamespace(retrieval=SimpleNamespace(dense_top_k=4))
    store = FakeVectorStore()
    retriever = DenseRetriever(
        settings=settings,  # type: ignore[arg-type]
        embedding_client=FakeEmbedding(),
        vector_store=store,
        default_top_k=99,
    )

    retriever.retrieve("RAG")

    assert store.calls[0]["top_k"] == 4


def test_embedding_failure_becomes_runtime_error() -> None:
    """Embedding 后端的任何异常都包装成 ``Failed to embed query`` 的 RuntimeError。"""
    original = ConnectionError("gateway down")
    retriever = DenseRetriever(
        embedding_client=FakeEmbedding(error=original),
        vector_store=FakeVectorStore(),
    )

    with pytest.raises(RuntimeError, match="Failed to embed query") as exc_info:
        retriever.retrieve("RAG")

    assert exc_info.value.__cause__ is original


def test_empty_embedding_result_raises_runtime_error() -> None:
    """Embedding 返回空列表属于后端违约，必须给出清晰错误而不是 IndexError。"""
    retriever = DenseRetriever(
        embedding_client=FakeEmbedding(vectors=[]),
        vector_store=FakeVectorStore(),
    )

    with pytest.raises(RuntimeError, match="returned no vectors"):
        retriever.retrieve("RAG")


def test_vector_store_failure_becomes_runtime_error() -> None:
    """向量库查询失败包装成 ``Failed to query vector store`` 的 RuntimeError。"""
    original = TimeoutError("chroma timeout")
    retriever = DenseRetriever(
        embedding_client=FakeEmbedding(),
        vector_store=FakeVectorStore(error=original),
    )

    with pytest.raises(RuntimeError, match="Failed to query vector store") as exc_info:
        retriever.retrieve("RAG")

    assert exc_info.value.__cause__ is original


def test_malformed_results_are_skipped() -> None:
    """单条坏结果（非 dict / 缺 id / 空 id）被跳过，好结果保留。"""
    store = FakeVectorStore(
        results=[
            "not-a-dict",
            {"score": 1.0},
            {"id": ""},
            {"id": "good", "score": 0.5, "text": "ok", "metadata": {}},
            {"chunk_id": "alias", "score": 0.2},
        ]
    )
    retriever = DenseRetriever(embedding_client=FakeEmbedding(), vector_store=store)

    results = retriever.retrieve("RAG")

    assert [item.chunk_id for item in results] == ["good", "alias"]


def test_text_falls_back_to_metadata_text() -> None:
    """顶层 ``text`` 缺失时回退 ``metadata["text"]``（Chroma 的存储形态）。"""
    store = FakeVectorStore(
        results=[{"id": "c1", "score": 1.0, "metadata": {"text": "metadata 正文"}}]
    )
    retriever = DenseRetriever(embedding_client=FakeEmbedding(), vector_store=store)

    results = retriever.retrieve("RAG")

    assert results[0].text == "metadata 正文"


def test_non_list_results_return_empty() -> None:
    """向量库返回非列表（None/单 dict）视为后端违约，返回空列表而不是崩溃。"""
    store = FakeVectorStore(results={"id": "c1"})
    retriever = DenseRetriever(embedding_client=FakeEmbedding(), vector_store=store)

    assert retriever.retrieve("RAG") == []


def test_missing_dependencies_raise_runtime_error() -> None:
    """缺 Embedding 或 VectorStore 属于装配错误，用 RuntimeError 表达。"""
    only_store = DenseRetriever(vector_store=FakeVectorStore())
    only_embedding = DenseRetriever(embedding_client=FakeEmbedding())

    with pytest.raises(RuntimeError, match="requires both an embedding client"):
        only_store.retrieve("RAG")
    with pytest.raises(RuntimeError, match="requires both an embedding client"):
        only_embedding.retrieve("RAG")


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_invalid_query_raises_value_error(query: Any) -> None:
    """非字符串 / 空白查询是参数错误，抛 ``ValueError``。"""
    retriever = DenseRetriever(embedding_client=FakeEmbedding(), vector_store=FakeVectorStore())

    with pytest.raises(ValueError, match="Query must be a non-empty string"):
        retriever.retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "3"])
def test_invalid_top_k_raises_value_error(top_k: Any) -> None:
    """``top_k`` 必须是正整数（bool 与浮点同样拒绝）。"""
    retriever = DenseRetriever(embedding_client=FakeEmbedding(), vector_store=FakeVectorStore())

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        retriever.retrieve("RAG", top_k=top_k)


def test_default_top_k_must_be_positive() -> None:
    """构造期默认召回数为 0 会让检索静默失效，必须拒绝。"""
    with pytest.raises(ValueError, match="default_top_k must be a positive integer"):
        DenseRetriever(default_top_k=0)


def test_provider_name_derived_from_dependencies() -> None:
    """无 settings 时 provider 名从依赖类名推断；缺依赖时退化为 unknown。"""
    retriever = DenseRetriever(embedding_client=FakeEmbedding(), vector_store=FakeVectorStore())

    assert retriever.provider_name == "fakeembedding/fakevectorstore"
    assert DenseRetriever().provider_name == "unknown"


def test_provider_name_prefers_settings() -> None:
    """有 settings 时 provider 名取自配置，与 settings.yaml 的写法一致。"""
    settings = SimpleNamespace(
        retrieval=SimpleNamespace(dense_top_k=5),
        embedding=SimpleNamespace(provider="openai"),
        vector_store=SimpleNamespace(provider="chroma"),
    )
    retriever = DenseRetriever(settings=settings)  # type: ignore[arg-type]

    assert retriever.provider_name == "openai/chroma"


def test_transform_preserves_metadata_copy() -> None:
    """转换后的 metadata 是拷贝：修改结果不会污染向量库原始 dict。"""
    raw_metadata = {"source_path": "a.pdf"}
    store = FakeVectorStore(
        results=[{"id": "c1", "score": 1.0, "text": "t", "metadata": raw_metadata}]
    )
    retriever = DenseRetriever(embedding_client=FakeEmbedding(), vector_store=store)

    results = retriever.retrieve("RAG")
    results[0].metadata["extra"] = True

    assert "extra" not in raw_metadata
