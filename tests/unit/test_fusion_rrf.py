"""RRFFusion / HybridSearch（src/core/query_engine/fusion.py / hybrid_search.py）单元测试。

覆盖点（对应 PROJECT_SPEC 7.5 / 7.6）：

- RRF 公式 ``1/(k+rank)``、跨路累加、同分按 ``chunk_id`` 升序、``top_k`` 截断；
- ``weights`` 与 ``rrf_score`` 的参数校验、空输入语义（外层空 → ValueError，全空子列表 → []）；
- HybridSearch：双路融合、单路失败降级、双路失败 RuntimeError、显式 filters 覆盖、
  融合后 metadata 过滤、``return_details`` 形态、trace 四阶段、无融合器时的交错降级。

所有检索器 / 融合器依赖均为本地假对象，不访问网络。
"""

from __future__ import annotations

from typing import Any

import pytest

from src.core.query_engine.fusion import DEFAULT_K, RRFFusion, rrf_score
from src.core.query_engine.hybrid_search import (
    HybridSearch,
    HybridSearchConfig,
    HybridSearchResult,
)
from src.core.query_engine.query_processor import QueryProcessor
from src.core.types import ProcessedQuery, RetrievalResult

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# 辅助构造器与假对象
# ---------------------------------------------------------------------------


def _r(
    chunk_id: str,
    score: float = 1.0,
    text: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> RetrievalResult:
    """构造一条 ``RetrievalResult``。

    Args:
        chunk_id: 结果 ID。
        score: 原始检索分（RRF 不读取该值）。
        text: 正文；None 时用 ``text-{chunk_id}``。
        metadata: 元数据；None 时为空 dict。

    Returns:
        构造完成的结果对象。
    """
    return RetrievalResult(
        chunk_id=chunk_id,
        score=score,
        text=text if text is not None else f"text-{chunk_id}",
        metadata={} if metadata is None else metadata,
    )


class FakeDenseRetriever:
    """记录调用参数的假稠密检索器。"""

    provider_name = "fake-dense"

    def __init__(
        self, results: list[RetrievalResult] | None = None, error: Exception | None = None
    ) -> None:
        """保存预设结果与异常。

        Args:
            results: ``retrieve`` 的返回值；None 表示空列表。
            error: 非 None 时 ``retrieve`` 抛出该异常。
        """
        self.results = [] if results is None else results
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """记录入参并返回预设结果。

        Args:
            query: 原始查询。
            top_k: 召回条数。
            filters: 过滤条件。
            trace: 透传的 trace。

        Returns:
            预设的结果列表。

        Raises:
            Exception: 构造时传入了 ``error`` 时原样抛出。
        """
        self.calls.append({"query": query, "top_k": top_k, "filters": filters, "trace": trace})
        if self.error is not None:
            raise self.error
        return list(self.results)


class FakeSparseRetriever:
    """记录调用参数的假稀疏检索器。"""

    provider_name = "fake-sparse"

    def __init__(
        self, results: list[RetrievalResult] | None = None, error: Exception | None = None
    ) -> None:
        """保存预设结果与异常。

        Args:
            results: ``retrieve`` 的返回值；None 表示空列表。
            error: 非 None 时 ``retrieve`` 抛出该异常。
        """
        self.results = [] if results is None else results
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        keywords: list[str],
        top_k: int | None = None,
        collection: str | None = None,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """记录入参并返回预设结果。

        Args:
            keywords: 关键词列表。
            top_k: 召回条数。
            collection: 集合名。
            trace: 透传的 trace。

        Returns:
            预设的结果列表。

        Raises:
            Exception: 构造时传入了 ``error`` 时原样抛出。
        """
        self.calls.append(
            {"keywords": keywords, "top_k": top_k, "collection": collection, "trace": trace}
        )
        if self.error is not None:
            raise self.error
        return list(self.results)


class FakeQueryProcessor:
    """返回固定 ``ProcessedQuery`` 的假预处理器。"""

    def __init__(self, keywords: list[str], filters: dict[str, Any] | None = None) -> None:
        """保存解析结果。

        Args:
            keywords: 要返回的关键词列表。
            filters: 要返回的过滤条件。
        """
        self.keywords = keywords
        self.filters = {} if filters is None else filters
        self.calls: list[str] = []

    def process(self, query: str) -> ProcessedQuery:
        """记录查询并返回固定解析结果。

        Args:
            query: 原始查询。

        Returns:
            预设的 ``ProcessedQuery``。
        """
        self.calls.append(query)
        return ProcessedQuery(
            original_query=query,
            keywords=list(self.keywords),
            filters=dict(self.filters),
        )


class FakeTrace:
    """收集阶段记录的假 TraceContext。"""

    def __init__(self) -> None:
        """初始化空阶段列表。"""
        self.stages: list[tuple[str, dict[str, Any]]] = []

    def record_stage(
        self, stage_name: str, data: dict[str, Any], elapsed_ms: float | None = None
    ) -> None:
        """记录一个阶段。

        Args:
            stage_name: 阶段名。
            data: 阶段负载。
            elapsed_ms: 耗时（本假对象不关心）。
        """
        self.stages.append((stage_name, data))

    @property
    def names(self) -> list[str]:
        """返回按顺序记录的阶段名。

        Returns:
            阶段名列表。
        """
        return [name for name, _data in self.stages]


def _search(
    dense: FakeDenseRetriever | None = None,
    sparse: FakeSparseRetriever | None = None,
    fusion: RRFFusion | None = None,
    processor: Any | None = None,
    **config_kwargs: Any,
) -> HybridSearch:
    """构造一个便于断言的 HybridSearch。

    Args:
        dense: 假稠密检索器。
        sparse: 假稀疏检索器。
        fusion: 融合器；None 表示使用交错降级。
        processor: 假预处理器；None 表示使用默认 QueryProcessor。        **config_kwargs: 透传给 ``HybridSearchConfig`` 的覆盖项。

    Returns:
        配置完成的编排器。
    """
    config_kwargs.setdefault("parallel_retrieval", False)
    return HybridSearch(
        query_processor=processor if processor is not None else QueryProcessor(),
        dense_retriever=dense,
        sparse_retriever=sparse,
        fusion=fusion,
        config=HybridSearchConfig(**config_kwargs),
    )


# ---------------------------------------------------------------------------
# RRFFusion
# ---------------------------------------------------------------------------


def test_fuse_uses_one_over_k_plus_rank() -> None:
    """第一条排名贡献 ``1/(k+1)``，第二条 ``1/(k+2)``（1 基排名）。"""
    fused = RRFFusion(k=60).fuse([[_r("a"), _r("b")]])

    assert [item.chunk_id for item in fused] == ["a", "b"]
    assert fused[0].score == pytest.approx(1.0 / 61)
    assert fused[1].score == pytest.approx(1.0 / 62)


def test_scores_accumulate_across_ranking_lists() -> None:
    """同一 chunk 在两路命中时，两路贡献相加。"""
    fused = RRFFusion(k=60).fuse([[_r("a")], [_r("b"), _r("a")]])

    by_id = {item.chunk_id: item.score for item in fused}

    assert by_id["a"] == pytest.approx(1.0 / 61 + 1.0 / 62)
    assert by_id["b"] == pytest.approx(1.0 / 61)
    assert fused[0].chunk_id == "a"


def test_equal_scores_are_sorted_by_chunk_id() -> None:
    """同分时按 ``chunk_id`` 升序，保证同一批输入永远得到同一顺序。"""
    fused = RRFFusion(k=60).fuse([[_r("zeta")], [_r("alpha")], [_r("beta")]])

    assert [item.chunk_id for item in fused] == ["alpha", "beta", "zeta"]


def test_fuse_truncates_to_top_k() -> None:
    """``top_k`` 截断发生在排序之后。"""
    fused = RRFFusion(k=60).fuse([[_r("a"), _r("b"), _r("c")]], top_k=2)

    assert [item.chunk_id for item in fused] == ["a", "b"]


def test_fuse_keeps_first_seen_text_and_copies_metadata() -> None:
    """同一 chunk 跨路命中时保留先出现的内容，且 metadata 是拷贝。"""
    original_metadata = {"source_path": "a.pdf"}
    first = _r("a", text="first", metadata=original_metadata)
    second = _r("a", text="second", metadata={"source_path": "b.pdf"})

    fused = RRFFusion(k=60).fuse([[first], [second]])
    fused[0].metadata["mutated"] = True

    assert fused[0].text == "first"
    assert "mutated" not in original_metadata


def test_fuse_skips_non_result_items() -> None:
    """列表里的非 ``RetrievalResult`` 条目被跳过，不影响其余结果。"""
    fused = RRFFusion(k=60).fuse([[_r("a"), {"chunk_id": "bad"}]])

    assert [item.chunk_id for item in fused] == ["a"]


def test_fuse_empty_outer_list_raises_value_error() -> None:
    """外层空列表是编排错误（忘了跑检索），必须抛错。"""
    with pytest.raises(ValueError, match="ranking_lists must be a non-empty list"):
        RRFFusion().fuse([])
    with pytest.raises(ValueError, match="ranking_lists must be a non-empty list"):
        RRFFusion().fuse(None)  # type: ignore[arg-type]


def test_fuse_all_empty_sublists_returns_empty_list() -> None:
    """所有子列表都为空表示"检索正常但没命中"，返回空列表而不是抛错。"""
    assert RRFFusion().fuse([[], []]) == []


def test_fuse_rejects_non_list_sublist() -> None:
    """子列表必须是 list。"""
    with pytest.raises(ValueError, match="Each ranking list must be a list"):
        RRFFusion().fuse([[_r("a")], "bad"])  # type: ignore[list-item]


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "2"])
def test_fuse_rejects_invalid_top_k(top_k: Any) -> None:
    """``top_k`` 必须是正整数或 None。"""
    with pytest.raises(ValueError, match="top_k must be a positive integer or None"):
        RRFFusion().fuse([[_r("a")]], top_k=top_k)


@pytest.mark.parametrize("k", [0, -1, True, 1.5, "60"])
def test_rrf_fusion_rejects_invalid_k(k: Any) -> None:
    """平滑常数必须是正整数（bool / 浮点 / 字符串同样拒绝）。"""
    with pytest.raises(ValueError, match="k must be a positive integer"):
        RRFFusion(k=k)


def test_rrf_fusion_default_k() -> None:
    """默认 ``k`` 为论文推荐值 60，且暴露为类属性。"""
    fusion = RRFFusion()

    assert fusion.k == 60
    assert RRFFusion.DEFAULT_K == 60
    assert DEFAULT_K == 60
    assert RRFFusion(k=10).k == 10


def test_fuse_with_weights_scales_contribution() -> None:
    """权重为 0 的一路只提供候选、不贡献分数。"""
    fused = RRFFusion(k=60).fuse_with_weights(
        [[_r("a")], [_r("b")]],
        weights=[1.0, 0.0],
    )

    by_id = {item.chunk_id: item.score for item in fused}

    assert by_id["a"] == pytest.approx(1.0 / 61)
    assert by_id["b"] == pytest.approx(0.0)
    assert fused[0].chunk_id == "a"


def test_fuse_with_weights_skips_empty_list_but_keeps_alignment() -> None:
    """空子列表仍参与权重下标对齐，不会把第二路权重错配到第一路。"""
    fused = RRFFusion(k=60).fuse_with_weights(
        [[], [_r("b")]],
        weights=[1.0, 2.0],
    )

    assert fused[0].score == pytest.approx(2.0 / 61)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ([1.0], "weights length"),
        ([1.0, -1.0], "weights must be non-negative"),
        ([1.0, "x"], "weights must contain only numbers"),
        ([1.0, True], "weights must contain only numbers"),
        ("bad", "weights must be a list of numbers"),
    ],
)
def test_fuse_with_weights_validates_weights(weights: Any, message: str) -> None:
    """权重长度/类型/非负性都必须校验。"""
    with pytest.raises(ValueError, match=message):
        RRFFusion().fuse_with_weights([[_r("a")], [_r("b")]], weights=weights)


def test_fuse_with_weights_rejects_non_list_sublist() -> None:
    """带权入口同样要求每个子列表是 list。"""
    with pytest.raises(ValueError, match="Each ranking list must be a list"):
        RRFFusion().fuse_with_weights([[], "bad"], weights=[1.0, 1.0])  # type: ignore[list-item]


def test_rrf_score_formula() -> None:
    """``rrf_score`` 是单一公式来源：``1/(k+rank)``。"""
    assert rrf_score(1, 60) == pytest.approx(1.0 / 61)
    assert rrf_score(3) == pytest.approx(1.0 / (DEFAULT_K + 3))


@pytest.mark.parametrize(("rank", "k"), [(0, 60), (1, 0), (-1, 60), (1, -1), (True, 60)])
def test_rrf_score_rejects_invalid_arguments(rank: Any, k: Any) -> None:
    """排名与 k 都必须是正整数。"""
    with pytest.raises(ValueError):
        rrf_score(rank, k)


# ---------------------------------------------------------------------------
# HybridSearch
# ---------------------------------------------------------------------------


def test_search_fuses_both_paths() -> None:
    """两路都成功时走 RRF 融合，并把完整查询 / 关键词分别交给对应检索器。"""
    dense = FakeDenseRetriever([_r("dense-1")])
    sparse = FakeSparseRetriever([_r("sparse-1"), _r("dense-1")])
    search = _search(dense, sparse, RRFFusion(k=60), fusion_top_k=5)
    query = "RAG 检索 collection:papers"

    results = search.search(query)

    assert [item.chunk_id for item in results] == ["dense-1", "sparse-1"]
    assert results[0].score == pytest.approx(1.0 / 61 + 1.0 / 62)
    assert results[1].score == pytest.approx(1.0 / 61)
    # 稠密路消费原始查询（语义完整），稀疏路消费关键词列表。
    assert dense.calls[0]["query"] == query
    assert sparse.calls[0]["keywords"] == ["RAG", "检索"]
    assert dense.calls[0]["filters"] == {"collection": "papers"}
    assert sparse.calls[0]["collection"] == "papers"


def test_search_uses_configured_per_path_top_k() -> None:
    """每路候选数来自 ``config.dense_top_k`` / ``sparse_top_k``。"""
    dense = FakeDenseRetriever([_r("d1")])
    sparse = FakeSparseRetriever([_r("s1")])
    search = _search(dense, sparse, RRFFusion(), dense_top_k=7, sparse_top_k=9)

    search.search("RAG")

    assert dense.calls[0]["top_k"] == 7
    assert sparse.calls[0]["top_k"] == 9


def test_dense_failure_falls_back_to_sparse_results() -> None:
    """稠密路失败时用稀疏结果兜底并标记 ``used_fallback``。"""
    dense = FakeDenseRetriever(error=RuntimeError("embedding down"))
    sparse = FakeSparseRetriever([_r("s1"), _r("s2")])
    search = _search(dense, sparse, RRFFusion())

    detail = search.search("RAG", return_details=True)

    assert isinstance(detail, HybridSearchResult)
    assert [item.chunk_id for item in detail.results] == ["s1", "s2"]
    assert detail.used_fallback is True
    assert detail.dense_error is not None and "embedding down" in detail.dense_error
    assert detail.sparse_error is None
    assert detail.dense_results == []


def test_sparse_failure_falls_back_to_dense_results() -> None:
    """稀疏路失败（如索引缺失）时用稠密结果兜底。"""
    dense = FakeDenseRetriever([_r("d1")])
    sparse = FakeSparseRetriever(error=RuntimeError("index missing"))
    search = _search(dense, sparse, RRFFusion())

    detail = search.search("RAG", return_details=True)

    assert [item.chunk_id for item in detail.results] == ["d1"]
    assert detail.used_fallback is True
    assert detail.sparse_error is not None and "index missing" in detail.sparse_error


def test_both_paths_failing_raises_runtime_error() -> None:
    """两路都失败意味着没有任何召回来源，必须让调用方知道。"""
    search = _search(
        FakeDenseRetriever(error=RuntimeError("dense boom")),
        FakeSparseRetriever(error=RuntimeError("sparse boom")),
        RRFFusion(),
    )

    with pytest.raises(RuntimeError, match="Both dense and sparse retrieval failed"):
        search.search("RAG")


def test_explicit_filters_override_query_filters() -> None:
    """显式 ``filters`` 覆盖查询串里解析出的同名过滤器。"""
    dense = FakeDenseRetriever()
    sparse = FakeSparseRetriever()
    search = _search(dense, sparse, RRFFusion())

    search.search("RAG collection:papers", filters={"collection": "explicit"})

    assert dense.calls[0]["filters"]["collection"] == "explicit"
    assert sparse.calls[0]["collection"] == "explicit"


def test_post_metadata_filter_drops_non_matching_results() -> None:
    """融合后兜底过滤会剔除 metadata 不匹配的结果（BM25 路不认识 filters）。"""
    dense = FakeDenseRetriever([_r("d1")])
    sparse = FakeSparseRetriever([_r("s1", metadata={"collection": "other"})])
    search = _search(dense, sparse, RRFFusion(k=60), fusion_top_k=5)

    results = search.search("RAG", filters={"collection": "papers"})

    assert [item.chunk_id for item in results] == ["d1"]


def test_post_metadata_filter_can_be_disabled() -> None:
    """``metadata_filter_post=False`` 时保留融合结果的全部条目。"""
    dense = FakeDenseRetriever([_r("d1")])
    sparse = FakeSparseRetriever([_r("s1", metadata={"collection": "other"})])
    search = _search(
        dense,
        sparse,
        RRFFusion(k=60),
        fusion_top_k=5,
        metadata_filter_post=False,
    )

    results = search.search("RAG", filters={"collection": "papers"})

    assert {item.chunk_id for item in results} == {"d1", "s1"}


def test_post_metadata_filter_matches_tags_source_and_doc_type() -> None:
    """tags 用交集、source_path 用子串、doc_type 用精确匹配。"""
    dense = FakeDenseRetriever(
        [
            _r(
                "keep",
                metadata={
                    "tags": "mcp,rag",
                    "source_path": "papers/a.pdf",
                    "doc_type": "pdf",
                },
            ),
            _r(
                "drop",
                metadata={
                    "tags": ["other"],
                    "source_path": "blogs/b.md",
                    "doc_type": "md",
                },
            ),
        ]
    )
    search = _search(dense, FakeSparseRetriever([]), RRFFusion(), fusion_top_k=5)

    results = search.search(
        "RAG",
        filters={"tags": ["rag"], "source_path": "papers/", "doc_type": "pdf"},
    )

    assert [item.chunk_id for item in results] == ["keep"]


def test_collection_filter_accepts_source_collection_alias() -> None:
    """collection 过滤兼容旧数据的 ``source_collection`` 键名。"""
    dense = FakeDenseRetriever(
        [
            _r("keep", metadata={"source_collection": "papers"}),
            _r("drop", metadata={"source_collection": "blogs"}),
        ]
    )
    search = _search(dense, FakeSparseRetriever([]), RRFFusion(), fusion_top_k=5)

    results = search.search("RAG", filters={"collection": "papers"})

    assert [item.chunk_id for item in results] == ["keep"]


def test_return_details_exposes_raw_paths_and_processed_query() -> None:
    """``return_details=True`` 返回两路原始结果与解析后的查询契约。"""
    dense = FakeDenseRetriever([_r("d1")])
    sparse = FakeSparseRetriever([_r("s1")])
    search = _search(dense, sparse, RRFFusion())

    detail = search.search("RAG collection:papers", return_details=True)

    assert isinstance(detail, HybridSearchResult)
    assert [item.chunk_id for item in detail.dense_results] == ["d1"]
    assert [item.chunk_id for item in detail.sparse_results] == ["s1"]
    assert detail.used_fallback is False
    assert detail.dense_error is None
    assert detail.sparse_error is None
    assert detail.processed_query.filters == {"collection": "papers"}
    assert detail.results


def test_search_records_four_trace_stages() -> None:
    """trace 必须严格按 query_processing → dense → sparse → fusion 记录。"""
    trace = FakeTrace()
    search = _search(
        FakeDenseRetriever([_r("d1")]),
        FakeSparseRetriever([_r("s1")]),
        RRFFusion(),
    )

    search.search("RAG collection:papers", trace=trace)

    assert trace.names == [
        "query_processing",
        "dense_retrieval",
        "sparse_retrieval",
        "fusion",
    ]
    fusion_data = dict(trace.stages)["fusion"]
    assert fusion_data["method"] == "rrf"
    assert fusion_data["input_lists"] == 2
    assert fusion_data["input_sizes"] == [1, 1]
    assert fusion_data["result_count"] == 2


def test_trace_still_records_fusion_when_both_paths_empty() -> None:
    """两路都成功但都为空时仍要记录 fusion 阶段（result_count=0）。"""
    trace = FakeTrace()
    search = _search(FakeDenseRetriever([]), FakeSparseRetriever([]), RRFFusion())

    results = search.search("RAG", trace=trace)

    assert results == []
    fusion_data = dict(trace.stages)["fusion"]
    assert fusion_data["result_count"] == 0


def test_interleave_fallback_when_no_fusion_configured() -> None:
    """未注入融合器时降级为"稠密优先 + 按 chunk_id 去重"的交错合并。"""
    trace = FakeTrace()
    dense = FakeDenseRetriever([_r("d1"), _r("d2")])
    sparse = FakeSparseRetriever([_r("s1"), _r("d1")])
    search = _search(dense, sparse, fusion=None)

    results = search.search("RAG", trace=trace)

    assert [item.chunk_id for item in results] == ["d1", "s1", "d2"]
    assert dict(trace.stages)["fusion"]["method"] == "interleave"


def test_search_without_any_retriever_returns_empty() -> None:
    """没有任何可用检索路时返回空列表（不抛错），由上层决定如何提示。"""
    search = HybridSearch()

    assert search.search("RAG") == []


def test_sparse_path_is_skipped_without_keywords() -> None:
    """关键词为空时 BM25 路不执行（空关键词无法检索）。"""
    dense = FakeDenseRetriever([_r("d1")])
    sparse = FakeSparseRetriever(error=AssertionError("sparse must not run"))
    search = _search(dense, sparse, RRFFusion(), processor=FakeQueryProcessor([]))

    results = search.search("collection:papers")

    assert [item.chunk_id for item in results] == ["d1"]
    assert sparse.calls == []


def test_sparse_path_can_be_disabled_by_config() -> None:
    """``enable_sparse=False`` 时只跑稠密路，fusion 阶段照常记录。"""
    trace = FakeTrace()
    sparse = FakeSparseRetriever(error=AssertionError("sparse must not run"))
    search = _search(FakeDenseRetriever([_r("d1")]), sparse, RRFFusion(), enable_sparse=False)

    results = search.search("RAG", trace=trace)

    assert [item.chunk_id for item in results] == ["d1"]
    assert "sparse_retrieval" not in trace.names
    assert trace.names[-1] == "fusion"


def test_parallel_retrieval_still_fuses_both_paths() -> None:
    """默认的并行执行路径同样能拿到两路结果并融合。"""
    dense = FakeDenseRetriever([_r("d1")])
    sparse = FakeSparseRetriever([_r("s1")])
    search = _search(dense, sparse, RRFFusion(), parallel_retrieval=True)

    results = search.search("RAG")

    assert {item.chunk_id for item in results} == {"d1", "s1"}
    assert dense.calls and sparse.calls


@pytest.mark.parametrize("top_k", [True, 1.5, "3", -1])
def test_search_rejects_invalid_top_k(top_k: Any) -> None:
    """``top_k`` 必须是正整数（0 走 ``or`` 语义回退默认值，不在此列）。"""
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        HybridSearch().search("RAG", top_k=top_k)


def test_search_top_k_zero_falls_back_to_config_default() -> None:
    """``top_k=0`` 按 ``or`` 语义回退到 ``config.fusion_top_k``。"""
    dense = FakeDenseRetriever([_r("d1"), _r("d2"), _r("d3")])
    search = _search(dense, FakeSparseRetriever([]), RRFFusion(), fusion_top_k=2)

    results = search.search("RAG", top_k=0)

    assert len(results) == 2


@pytest.mark.parametrize("query", ["", "   ", None])
def test_search_rejects_invalid_query(query: Any) -> None:
    """空查询 / 非字符串是参数错误。"""
    with pytest.raises(ValueError, match="Query must be a non-empty string"):
        HybridSearch().search(query)


def test_search_rejects_non_dict_filters() -> None:
    """``filters`` 必须是 dict 或 None。"""
    with pytest.raises(ValueError, match="filters must be a dict or None"):
        HybridSearch().search("RAG", filters=["collection"])  # type: ignore[arg-type]


def test_hybrid_search_rejects_fusion_without_fuse_method() -> None:
    """注入的融合器必须实现 ``fuse`` 契约。"""
    with pytest.raises(ValueError, match="fusion must provide a callable fuse"):
        HybridSearch(fusion=object())  # type: ignore[arg-type]


@pytest.mark.parametrize("field_name", ["dense_top_k", "sparse_top_k", "fusion_top_k"])
def test_config_rejects_invalid_top_k(field_name: str) -> None:
    """三个 ``*_top_k`` 配置都必须是正整数。"""
    with pytest.raises(ValueError, match=f"{field_name} must be a positive integer"):
        HybridSearchConfig(**{field_name: 0})


def test_config_property_returns_same_object() -> None:
    """``config`` property 返回构造时的同一配置对象。"""
    config = HybridSearchConfig(fusion_top_k=3)
    search = HybridSearch(config=config)

    assert search.config is config
