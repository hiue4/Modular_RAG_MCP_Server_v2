"""多查询检索（RAG-Fusion）：多个改写变体分别检索，再用 RRF 融合。

为什么需要
----------
单次检索的召回上限由"query 与文档措辞是否对得上"决定。把同一问题改写成多个说法
（见 :mod:`src.core.query_engine.query_rewriter`），分别检索后融合，等于**用多把钥匙
开同一把锁**：只要有一个变体命中，正确答案就能进入最终结果。

工作方式
--------
::

    query ──QueryRewriter──> [q, q1, q2, q3]
                                 │  │  │  │
                                 ▼  ▼  ▼  ▼
                            HybridSearch（每个变体各跑一次 dense+sparse+RRF）
                                 │  │  │  │
                                 └──┴──┴──┴──> RRFFusion（跨变体再融合）──> top_k

两次 RRF 是不同层次的融合：
- **内层**（HybridSearch 内部）：融合"稠密路 vs 稀疏路"；
- **外层**（本模块）：融合"不同问法"。

设计原则
--------
- **原始 query 必跑**：即使所有变体都失败，也要用原话检索一次；
- **单变体失败不致命**：某个变体检索异常只记 warning，其余变体照常融合；
- **只有一个变体时直接返回**：不做无意义的二次融合，避免分数语义漂移；
- **可观测**：trace 里记录实际用了几个变体、每个变体贡献了多少候选。

注意事项：
- 延迟随变体数近似线性增长（每个变体 = 一次 embedding + 一次向量查询 + 一次 BM25）；
- 变体越多不越好：噪声变体会把不相关结果推进 top-k，建议 2–4 个。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from src.core.query_engine.fusion import RRFFusion
from src.core.query_engine.query_rewriter import QueryRewriter
from src.observability.logger import get_logger

if TYPE_CHECKING:
    from src.core.query_engine.hybrid_search import HybridSearch
    from src.core.types import RetrievalResult

logger = get_logger(__name__)

# 每个变体取回的候选数下限：融合需要足够的候选池，否则"多一把钥匙"没有意义。
MIN_PER_VARIANT_K = 10


class MultiQuerySearch:
    """在 ``HybridSearch`` 之上加一层"变体扩展 + 跨变体融合"。

    Attributes:
        rewriter: 查询改写器。
        per_variant_k: 每个变体取回的候选数。

    Example:
        >>> search = MultiQuerySearch(hybrid, QueryRewriter(settings))  # doctest: +SKIP
        >>> results = search.search("怎么推转移方程", top_k=5)             # doctest: +SKIP

    Note:
        本类只做编排，不持有向量库/BM25 连接——那些都在注入的 ``HybridSearch`` 里，
        因此可以安全地在多线程中复用同一实例（底层检索器本身是只读的）。
    """

    def __init__(
        self,
        search: HybridSearch,
        rewriter: QueryRewriter,
        fusion: RRFFusion | None = None,
        per_variant_k: int | None = None,
    ) -> None:
        """构造多查询检索器。

        Args:
            search: 已装配的单查询混合检索器。
            rewriter: 查询改写器（关闭时退化为单查询）。
            fusion: 跨变体融合器；None 时用默认 k 的 ``RRFFusion``。
            per_variant_k: 每个变体取回条数；None 时自动按 ``top_k * 2`` 计算。

        Returns:
            None。

        Raises:
            ValueError: ``per_variant_k`` 传入非正整数时。

        Note:
            ``per_variant_k`` 必须 >= ``top_k``，否则融合后不可能凑满 top_k 条。
        """
        if per_variant_k is not None and (
            isinstance(per_variant_k, bool) or not isinstance(per_variant_k, int) or per_variant_k < 1
        ):
            raise ValueError("per_variant_k must be a positive integer")
        self._search = search
        self._rewriter = rewriter
        self._fusion = fusion if fusion is not None else RRFFusion()
        self._per_variant_k = per_variant_k

    @property
    def rewriter(self) -> QueryRewriter:
        """返回注入的改写器（供调用方读取 enabled / mode）。

        Args:
            无。

        Returns:
            ``QueryRewriter`` 实例。

        Raises:
            无。
        """
        return self._rewriter

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """扩展查询 → 逐变体检索 → 跨变体融合。

        Args:
            query: 用户原始查询。
            top_k: 最终返回条数；None 表示由底层 ``HybridSearch`` 决定。
            filters: 透传给底层检索的过滤条件。
            trace: 可选 TraceContext。

        Returns:
            ``RetrievalResult`` 列表，按跨变体 RRF 分数降序。

        Raises:
            ValueError: ``query`` 为空时（由改写器或底层检索抛出）。
            RuntimeError: 所有变体都检索失败、且原始 query 也失败时。

        Note:
            变体扩展失败（如 LLM 不可用）时改写器会退化为"只用原始 query"，
            因此本方法总能给出结果，不会因为改写失败而整体失败。
        """
        effective_top_k = top_k or 10
        per_variant_k = max(self._per_variant_k or effective_top_k * 2, MIN_PER_VARIANT_K)

        variants = self._rewriter.rewrite(query)
        rankings: list[list[RetrievalResult]] = []
        used_variants = 0

        for variant in variants:
            try:
                # return_details=False 时返回 list[RetrievalResult]；cast 只为让类型收窄。
                results = cast(
                    "list[RetrievalResult]",
                    self._search.search(
                        variant, top_k=per_variant_k, filters=filters, trace=trace
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - 单变体失败不影响其它
                logger.warning("Retrieval failed for variant %r: %s", variant[:60], exc)
                continue
            used_variants += 1
            if results:
                rankings.append(list(results))

        # 原始 query 是底线：如果连它都失败，说明是系统性问题，必须让上层知道。
        if not rankings:
            raise RuntimeError("All query variants failed to retrieve any results")

        if len(rankings) == 1:
            return list(rankings[0][:effective_top_k])
        fused = self._fusion.fuse(rankings, top_k=effective_top_k, trace=trace)
        logger.debug(
            "Multi-query fused %d variant(s) into %d result(s)", used_variants, len(fused)
        )
        return fused
