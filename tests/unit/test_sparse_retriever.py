"""SparseRetriever（src/core/query_engine/sparse_retriever.py）的单元测试。

覆盖点（对应 PROJECT_SPEC 7.4）：

- 关键词入参校验（传原始查询字符串必须被拒绝，避免"按字符检索"）；
- 索引加载失败 / 无命中时提前返回空列表（不抛错、不做无意义的向量库往返）；
- BM25 分数与 ``get_by_ids`` 回查正文的合并、缺失记录逐条跳过；
- BM25 查询与向量库回查失败 → ``RuntimeError``；``collection`` / ``top_k`` 透传。

BM25 索引器与向量库均为本地假对象，不读磁盘、不访问网络。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.core.query_engine.sparse_retriever import SparseRetriever

pytestmark = pytest.mark.unit


class FakeBM25Indexer:
    """记录 ``load`` / ``query`` 调用的假 BM25 索引器。"""

    backend = "json"

    def __init__(
        self,
        loaded: Any = True,
        hits: Any = None,
        load_error: Exception | None = None,
        query_error: Exception | None = None,
    ) -> None:
        """保存预设行为。

        Args:
            loaded: ``load`` 的返回值；``False`` 表示索引不可用。
            hits: ``query`` 的返回值；None 表示空命中。
            load_error: 非 None 时 ``load`` 抛出该异常。
            query_error: 非 None 时 ``query`` 抛出该异常。
        """
        self.loaded = loaded
        self.hits = [] if hits is None else hits
        self.load_error = load_error
        self.query_error = query_error
        self.load_calls: list[str] = []
        self.query_calls: list[dict[str, Any]] = []

    def load(self, collection: str) -> Any:
        """记录 collection 并返回预设的加载结果。

        Args:
            collection: 集合名。

        Returns:
            构造时传入的 ``loaded`` 值。

        Raises:
            Exception: 构造时传入了 ``load_error`` 时原样抛出。
        """
        self.load_calls.append(collection)
        if self.load_error is not None:
            raise self.load_error
        return self.loaded

    def query(
        self,
        query_terms: list[str],
        top_k: int,
        trace: Any | None = None,
    ) -> Any:
        """记录入参并返回预设命中。

        Args:
            query_terms: 关键词列表。
            top_k: 召回条数。
            trace: 透传的 trace 对象。

        Returns:
            预设的 BM25 命中列表。

        Raises:
            Exception: 构造时传入了 ``query_error`` 时原样抛出。
        """
        self.query_calls.append({"query_terms": query_terms, "top_k": top_k, "trace": trace})
        if self.query_error is not None:
            raise self.query_error
        return self.hits


class FakeVectorStore:
    """记录 ``get_by_ids`` 调用的假向量库。"""

    def __init__(self, records: Any = None, error: Exception | None = None) -> None:
        """保存预设返回与异常。

        Args:
            records: ``get_by_ids`` 的返回值；None 表示空列表。
            error: 非 None 时 ``get_by_ids`` 抛出该异常。
        """
        self.records = [] if records is None else records
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def get_by_ids(self, chunk_ids: list[str], trace: Any | None = None) -> Any:
        """记录 ID 列表并返回预设记录。

        Args:
            chunk_ids: 待回查的 chunk ID 列表。
            trace: 透传的 trace 对象。

        Returns:
            与输入顺序对齐的记录列表。

        Raises:
            Exception: 构造时传入了 ``error`` 时原样抛出。
        """
        self.calls.append({"chunk_ids": chunk_ids, "trace": trace})
        if self.error is not None:
            raise self.error
        return self.records


def _make_retriever(
    bm25: FakeBM25Indexer | None = None,
    store: FakeVectorStore | None = None,
    **kwargs: Any,
) -> SparseRetriever:
    """构造一个注入了假依赖的 SparseRetriever。

    Args:
        bm25: 假 BM25 索引器；None 时新建默认实例。
        store: 假向量库；None 时新建默认实例。
        **kwargs: 透传给构造器的其它参数（default_top_k / default_collection）。

    Returns:
        配置完成的检索器。
    """
    return SparseRetriever(
        bm25_indexer=bm25 if bm25 is not None else FakeBM25Indexer(),
        vector_store=store if store is not None else FakeVectorStore(),
        **kwargs,
    )


def test_merges_bm25_scores_with_store_contents() -> None:
    """BM25 只给 ID+分数，正文与 metadata 必须来自向量库回查。"""
    bm25 = FakeBM25Indexer(
        hits=[{"chunk_id": "c1", "score": 2.5}, {"chunk_id": "c2", "score": 1.0}]
    )
    store = FakeVectorStore(
        records=[
            {"text": "正文一", "metadata": {"source_path": "a.pdf"}},
            {"text": "正文二", "metadata": {"source_path": "b.pdf"}},
        ]
    )
    retriever = _make_retriever(bm25, store)

    results = retriever.retrieve(["RAG", "BM25"])

    assert [item.chunk_id for item in results] == ["c1", "c2"]
    assert [item.score for item in results] == [2.5, 1.0]
    assert results[0].text == "正文一"
    assert results[0].metadata["source_path"] == "a.pdf"
    assert store.calls[0]["chunk_ids"] == ["c1", "c2"]


def test_keywords_are_stripped_and_cleaned() -> None:
    """关键词会去首尾空白并丢弃非字符串/空项，再交给 BM25。"""
    bm25 = FakeBM25Indexer(hits=[{"chunk_id": "c1", "score": 1.0}])
    store = FakeVectorStore(records=[{"text": "t", "metadata": {}}])
    retriever = _make_retriever(bm25, store)

    retriever.retrieve([" RAG ", "", None, "BM25"])  # type: ignore[list-item]

    assert bm25.query_calls[0]["query_terms"] == ["RAG", "BM25"]


@pytest.mark.parametrize(
    "keywords",
    ["RAG 检索", [], ["  ", ""], [None, 1], None],
)
def test_invalid_keywords_raise_value_error(keywords: Any) -> None:
    """传原始查询字符串 / 空列表 / 纯空白 → ``ValueError``（绝不按字符检索）。"""
    retriever = _make_retriever()

    with pytest.raises(ValueError, match="keywords must be a non-empty list"):
        retriever.retrieve(keywords)


def test_index_load_failure_returns_empty_without_query() -> None:
    """索引不可用时直接返回空列表：不算故障，也不调用 BM25 / 向量库。"""
    bm25 = FakeBM25Indexer(loaded=False)
    store = FakeVectorStore()
    retriever = _make_retriever(bm25, store)

    assert retriever.retrieve(["RAG"]) == []
    assert bm25.query_calls == []
    assert store.calls == []


def test_index_load_exception_degrades_to_empty() -> None:
    """``load`` 抛异常时降级为空结果，而不是让整条查询链路失败。"""
    bm25 = FakeBM25Indexer(load_error=OSError("index file unreadable"))
    store = FakeVectorStore()
    retriever = _make_retriever(bm25, store)

    assert retriever.retrieve(["RAG"]) == []
    assert store.calls == []


def test_no_hits_early_exit_before_store_lookup() -> None:
    """BM25 无命中时提前返回，避免一次无意义的向量库往返。"""
    bm25 = FakeBM25Indexer(hits=[])
    store = FakeVectorStore()
    retriever = _make_retriever(bm25, store)

    assert retriever.retrieve(["RAG"]) == []
    assert store.calls == []


def test_missing_records_are_skipped() -> None:
    """``get_by_ids`` 返回 ``{}`` 的位置（索引与库不同步）只跳过该条。"""
    bm25 = FakeBM25Indexer(
        hits=[{"chunk_id": "c1", "score": 2.0}, {"chunk_id": "c2", "score": 1.0}]
    )
    store = FakeVectorStore(records=[{"text": "正文一", "metadata": {}}, {}])
    retriever = _make_retriever(bm25, store)

    results = retriever.retrieve(["RAG"])

    assert [item.chunk_id for item in results] == ["c1"]


def test_records_without_text_are_skipped() -> None:
    """回查到记录但没有任何正文的命中无法展示，按无效结果跳过。"""
    bm25 = FakeBM25Indexer(
        hits=[{"chunk_id": "c1", "score": 1.0}, {"chunk_id": "c2", "score": 1.0}]
    )
    store = FakeVectorStore(
        records=[
            {"metadata": {"text": ""}},
            {"metadata": {"text": "metadata 里的正文"}},
        ]
    )
    retriever = _make_retriever(bm25, store)

    results = retriever.retrieve(["RAG"])

    assert [item.chunk_id for item in results] == ["c2"]
    assert results[0].text == "metadata 里的正文"


def test_malformed_hits_are_skipped() -> None:
    """缺 ``chunk_id`` 或非 dict 的 BM25 命中被跳过，其余命中照常回查。"""
    bm25 = FakeBM25Indexer(hits=[{"score": 9.9}, "bad", {"id": "c3", "score": 0.5}])
    store = FakeVectorStore(records=[{"text": "正文三", "metadata": {}}])
    retriever = _make_retriever(bm25, store)

    results = retriever.retrieve(["RAG"])

    assert [item.chunk_id for item in results] == ["c3"]
    assert store.calls[0]["chunk_ids"] == ["c3"]


def test_bm25_query_failure_becomes_runtime_error() -> None:
    """BM25 查询异常包装成 ``Failed to query BM25 index`` 的 RuntimeError。"""
    original = RuntimeError("corrupt index")
    retriever = _make_retriever(FakeBM25Indexer(query_error=original))

    with pytest.raises(RuntimeError, match="Failed to query BM25 index") as exc_info:
        retriever.retrieve(["RAG"])

    assert exc_info.value.__cause__ is original


def test_store_lookup_failure_becomes_runtime_error() -> None:
    """向量库回查异常包装成 ``Failed to fetch chunk contents`` 的 RuntimeError。"""
    original = ConnectionError("chroma down")
    bm25 = FakeBM25Indexer(hits=[{"chunk_id": "c1", "score": 1.0}])
    retriever = _make_retriever(bm25, FakeVectorStore(error=original))

    with pytest.raises(RuntimeError, match="Failed to fetch chunk contents") as exc_info:
        retriever.retrieve(["RAG"])

    assert exc_info.value.__cause__ is original


def test_collection_and_top_k_are_passed_through() -> None:
    """显式 collection 决定加载哪个索引；top_k 透传给 BM25。"""
    bm25 = FakeBM25Indexer(hits=[{"chunk_id": "c1", "score": 1.0}])
    store = FakeVectorStore(records=[{"text": "t", "metadata": {}}])
    retriever = _make_retriever(bm25, store)
    trace = object()

    retriever.retrieve(["RAG"], top_k=3, collection="papers", trace=trace)

    assert bm25.load_calls == ["papers"]
    assert bm25.query_calls[0]["top_k"] == 3
    assert bm25.query_calls[0]["trace"] is trace
    assert store.calls[0]["trace"] is trace


def test_default_collection_is_used_when_none() -> None:
    """未传 collection 时使用构造期的 ``default_collection``。"""
    bm25 = FakeBM25Indexer(hits=[{"chunk_id": "c1", "score": 1.0}])
    store = FakeVectorStore(records=[{"text": "t", "metadata": {}}])
    retriever = _make_retriever(bm25, store, default_collection="knowledge_hub")

    retriever.retrieve(["RAG"])

    assert bm25.load_calls == ["knowledge_hub"]


def test_default_top_k_used_when_none() -> None:
    """未传 ``top_k`` 时使用构造期的默认值。"""
    bm25 = FakeBM25Indexer(hits=[{"chunk_id": "c1", "score": 1.0}])
    store = FakeVectorStore(records=[{"text": "t", "metadata": {}}])
    retriever = _make_retriever(bm25, store, default_top_k=4)

    retriever.retrieve(["RAG"])

    assert bm25.query_calls[0]["top_k"] == 4


def test_settings_override_default_top_k() -> None:
    """提供 settings 时 ``retrieval.sparse_top_k`` 优先于构造参数。"""
    settings = SimpleNamespace(retrieval=SimpleNamespace(sparse_top_k=6))
    bm25 = FakeBM25Indexer(hits=[{"chunk_id": "c1", "score": 1.0}])
    store = FakeVectorStore(records=[{"text": "t", "metadata": {}}])
    retriever = SparseRetriever(
        settings=settings,  # type: ignore[arg-type]
        bm25_indexer=bm25,
        vector_store=store,
        default_top_k=99,
    )

    retriever.retrieve(["RAG"])

    assert bm25.query_calls[0]["top_k"] == 6


def test_missing_dependencies_raise_runtime_error() -> None:
    """缺 BM25 索引器或向量库属于装配错误，用 RuntimeError 表达。"""
    with pytest.raises(RuntimeError, match="requires both a BM25 indexer"):
        SparseRetriever(vector_store=FakeVectorStore()).retrieve(["RAG"])
    with pytest.raises(RuntimeError, match="requires both a BM25 indexer"):
        SparseRetriever(bm25_indexer=FakeBM25Indexer()).retrieve(["RAG"])


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "3"])
def test_invalid_top_k_raises_value_error(top_k: Any) -> None:
    """``top_k`` 必须是正整数（bool / 浮点 / 字符串同样拒绝）。"""
    retriever = _make_retriever()

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        retriever.retrieve(["RAG"], top_k=top_k)


@pytest.mark.parametrize("collection", ["", "   ", None, 123])
def test_invalid_default_collection_raises_value_error(collection: Any) -> None:
    """默认集合名会拼进索引目录，空/非字符串必须在构造期拒绝。"""
    with pytest.raises(ValueError, match="default_collection must be a non-empty string"):
        SparseRetriever(default_collection=collection)


def test_default_top_k_must_be_positive() -> None:
    """构造期默认召回数必须为正整数。"""
    with pytest.raises(ValueError, match="default_top_k must be a positive integer"):
        SparseRetriever(default_top_k=0)


def test_provider_name_reports_backend() -> None:
    """provider 名优先展示索引后端（bm25/json），无 backend 属性时退化为 bm25。"""
    with_backend = SparseRetriever(bm25_indexer=FakeBM25Indexer())

    class PlainIndexer:
        """没有 ``backend`` 属性的极简索引器。"""

        def load(self, collection: str) -> bool:
            """总是返回可用。

            Args:
                collection: 集合名。

            Returns:
                True。
            """
            return True

        def query(self, query_terms: list[str], top_k: int, trace: Any = None) -> list:
            """总是返回空命中。

            Args:
                query_terms: 关键词。
                top_k: 召回数。
                trace: 透传 trace。

            Returns:
                空列表。
            """
            return []

    assert with_backend.provider_name == "bm25/json"
    assert SparseRetriever(bm25_indexer=PlainIndexer()).provider_name == "bm25"
    assert SparseRetriever().provider_name == "bm25"


def test_non_list_store_records_return_empty() -> None:
    """向量库返回非列表视为后端违约：返回空列表而不是崩溃。"""
    bm25 = FakeBM25Indexer(hits=[{"chunk_id": "c1", "score": 1.0}])
    store = FakeVectorStore(records={"text": "t"})
    retriever = _make_retriever(bm25, store)

    assert retriever.retrieve(["RAG"]) == []
