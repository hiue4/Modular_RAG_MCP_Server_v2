"""混合检索编排核心：查询处理 → 双路检索 → RRF 融合 → 元数据后置过滤。

为什么存在这个模块
------------------
单路检索永远有盲区：稠密路语义强但专有名词弱，BM25 字面强但同义词弱。本模块把两条路
编排成一次查询：并行执行、容忍单路失败、用 RRF 融合、最后按元数据兜底过滤，并统一
输出 ``RetrievalResult``。它是 MCP 工具 ``query_knowledge_hub`` 背后的"大脑"。

它在流水线中的位置
------------------
    QueryProcessor.process()
        └── HybridSearch.search()
              ├── DenseRetriever.retrieve()   ┐
              ├── SparseRetriever.retrieve()  ┘ 并行 / 串行
              ├── RRFFusion.fuse()（或未注入时交错合并）
              ├── _apply_metadata_filters()（collection/doc_type/tags/source_path）
              └── List[RetrievalResult] 或 HybridSearchResult
        └── CoreReranker.rerank()（可选，由 MCP 工具编排）

设计原则：
- **单路故障不拖垮整体**：任一路异常只标记该路 error；两路都失败才抛 RuntimeError。
- **显式降级**：单路失败时用另一路结果并置 ``used_fallback=True``，调用方可据此提示。
- **trace 契约稳定**：严格按规格 6.3 记录 query_processing / dense_retrieval /
  sparse_retrieval / fusion 四个阶段，字段名与 Dashboard 消费逻辑一致。
- **依赖可注入**：QueryProcessor / 两路检索器 / 融合器全部可替换，便于单元测试和
  未来接入新检索源。

注意事项：
- ``_snapshot_results`` 是模块级函数而不是方法：trace 快照格式是查询链路的公共契约，
  ``CoreReranker`` 也会复用同一份实现，放在模块级便于 import 且不携带实例状态。
- 并行检索使用 ``ThreadPoolExecutor(max_workers=2)``：两路都是阻塞 I/O（HTTP 向量化、
  Chroma 查询、磁盘 BM25），线程池即可；不要改成 asyncio，MCP 层已用 ``to_thread``。
- ``metadata_filter_post`` 是"融合后兜底"：向量库自身可能已按 filters 过滤过，但 BM25
  路不认识 filters，因此必须在融合后统一再过滤一次，否则 BM25 会漏出别的 collection。
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any

from src.core.query_engine.dense_retriever import DenseRetriever, create_dense_retriever
from src.core.query_engine.fusion import RRFFusion
from src.core.query_engine.query_processor import QueryProcessor, create_query_processor
from src.core.query_engine.sparse_retriever import SparseRetriever, create_sparse_retriever
from src.core.settings import Settings
from src.core.types import ProcessedQuery, RetrievalResult
from src.observability.logger import get_logger

logger = get_logger("modular-rag.query_engine.hybrid_search")

# 并行检索的单路超时（秒）。两路都是 I/O 型任务，30s 足够覆盖慢速 Embedding 网关；
# 超时只标记该路 error，另一路结果仍然可用（降级语义见 search Step 5）。
RETRIEVAL_TIMEOUT_SECONDS = 30


def _snapshot_results(results: list[RetrievalResult]) -> list[dict[str, Any]]:
    """把检索结果转换成 trace 存盘用的轻量快照。

    Args:
        results: ``RetrievalResult`` 列表；允许为空或非列表（返回空快照）。

    Returns:
        ``[{"chunk_id","score","text","source"}]`` 列表。score 保留 4 位小数，text 是
        全文（Dashboard 需要展示片段），source 取 ``metadata.source_path``，缺失时回退
        ``metadata.source``，再缺失为空字符串。

    Raises:
        无。任何单条结果的字段异常都被容错处理，trace 快照绝不能反过来影响检索主流程。

    Note:
        这是规格 6.3 的"快照辅助"，``HybridSearch`` 的四个阶段与 ``CoreReranker`` 的
        ``rerank`` 阶段共用同一种结构；改字段名必须同步 Dashboard 的 TraceService。
    """
    # 非列表输入（None / 单条）一律当作空快照：trace 是旁路，不应因类型错误抛异常。
    if not isinstance(results, list):
        return []
    snapshot: list[dict[str, Any]] = []
    for result in results:
        # 跳过非 RetrievalResult 的脏数据，而不是让整条 trace 记录失败。
        if not isinstance(result, RetrievalResult):
            continue
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        # source 的回退顺序与 CitationGenerator 保持一致：source_path 优先。
        source = metadata.get("source_path") or metadata.get("source") or ""
        # text 强制成字符串：RetrievalResult 不校验 text 类型，trace 落盘前必须可 JSON 化。
        text = result.text if isinstance(result.text, str) else str(result.text or "")
        snapshot.append(
            {
                "chunk_id": result.chunk_id,
                # round 到 4 位：JSONL 体积可控，且 Dashboard 展示精度足够。
                "score": round(float(result.score), 4),
                "text": text,
                "source": str(source),
            }
        )
    return snapshot


@dataclass
class HybridSearchConfig:
    """混合检索的运行参数。

    Attributes:
        dense_top_k: 稠密路候选数，默认 20。
        sparse_top_k: 稀疏路候选数，默认 20。
        fusion_top_k: 融合后默认保留数，也是 ``search(top_k=None)`` 的默认值，默认 10。
        enable_dense: 是否启用稠密路，默认 True。
        enable_sparse: 是否启用稀疏路，默认 True。
        parallel_retrieval: 两路是否并行，默认 True；False 时串行执行（便于调试）。
        metadata_filter_post: 融合后是否再按 filters 过滤，默认 True。

    Raises:
        ValueError: 任一 ``*_top_k`` 不是正整数时。

    Example:
        >>> config = HybridSearchConfig(fusion_top_k=5)
        >>> config.enable_dense and config.enable_sparse
        True

    Note:
        ``dense_top_k`` / ``sparse_top_k`` 是"每路召回数"，通常大于 ``fusion_top_k``；
        多召回一些候选再融合，比两路各只取 5 条的召回质量更好。
    """

    dense_top_k: int = 20
    sparse_top_k: int = 20
    fusion_top_k: int = 10
    enable_dense: bool = True
    enable_sparse: bool = True
    parallel_retrieval: bool = True
    metadata_filter_post: bool = True

    def __post_init__(self) -> None:
        """校验三个 top_k 参数。

        Args:
            无。

        Returns:
            None。

        Raises:
            ValueError: 任一 top_k 不是正整数时。

        Note:
            bool 是 int 子类，True 作为 top_k 属于误用，一并拒绝。
        """
        for field_name in ("dense_top_k", "sparse_top_k", "fusion_top_k"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")


@dataclass
class HybridSearchResult:
    """``search(return_details=True)`` 时返回的详细结果。

    Attributes:
        results: 最终结果（融合 + 后置过滤 + 截断后）。
        dense_results: 稠密路原始结果（未融合）。
        sparse_results: 稀疏路原始结果（未融合）。
        dense_error: 稠密路错误消息；成功/未执行为 None。
        sparse_error: 稀疏路错误消息；成功/未执行为 None。
        used_fallback: 是否因单路失败而降级为"只用另一路"。
        processed_query: QueryProcessor 解析出的查询契约。

    Example:
        >>> detail = HybridSearchResult(
        ...     results=[], dense_results=[], sparse_results=[],
        ...     processed_query=ProcessedQuery(original_query="q", keywords=["q"]),
        ... )
        >>> detail.used_fallback
        False

    Note:
        调用方（CLI --verbose / Dashboard）依赖 ``dense_results`` / ``used_fallback``
        展示降级信息，因此这两组字段必须始终填充，即使对应路径未执行也保持空列表/False。
    """

    results: list[RetrievalResult]
    dense_results: list[RetrievalResult]
    sparse_results: list[RetrievalResult]
    dense_error: str | None = None
    sparse_error: str | None = None
    used_fallback: bool = False
    # 放到最后并给默认值：与规格 7.6 的字段顺序保持一致，同时允许测试用关键字构造。
    processed_query: ProcessedQuery = field(
        default_factory=lambda: ProcessedQuery(
            original_query="", keywords=[], filters={}, expanded_terms=[]
        )
    )


class HybridSearch:
    """混合检索编排器。

    职责：
    - 调用 QueryProcessor 解析查询；
    - 并行/串行执行稠密与稀疏检索；
    - 失败降级、RRF 融合、元数据后置过滤；
    - 按规格 6.3 写入四个 trace 阶段。

    设计原则：
    - 每个依赖都可为 None（对应能力关闭），但至少一路启用才能工作；
    - 所有异常都在方法边界被分类：参数错误 ValueError、系统性失败 RuntimeError；
    - 检索结果对象只读：后置过滤返回新列表，不修改原始对象。

    Attributes:
        _query_processor: 查询预处理器；None 时降级为空格分词。
        _dense_retriever: 稠密检索器；None 表示该路关闭。
        _sparse_retriever: 稀疏检索器；None 表示该路关闭。
        _fusion: 融合器；None 时降级为交错合并。
        _config: 运行参数。

    Example:
        >>> search = HybridSearch(query_processor=create_query_processor())
        >>> search.search("RAG 是什么")
        []

    Note:
        本类不负责重排：``CoreReranker`` 是独立阶段，由 MCP 工具在 search 之后调用；
        这样 CLI 可以 ``--no-rerank``，而 MCP 可以按配置启用。
    """

    def __init__(
        self,
        query_processor: QueryProcessor | None = None,
        dense_retriever: DenseRetriever | None = None,
        sparse_retriever: SparseRetriever | None = None,
        fusion: RRFFusion | None = None,
        config: HybridSearchConfig | None = None,
    ) -> None:
        """构造混合检索编排器。

        Args:
            query_processor: 查询预处理器；None 时 ``_process_query`` 退化为空格分词。
            dense_retriever: 稠密检索器；None 表示不跑稠密路。
            sparse_retriever: 稀疏检索器；None 表示不跑稀疏路。
            fusion: 融合器；None 时用 ``_interleave_results`` 交错合并。
            config: 运行参数；None 使用默认 :class:`HybridSearchConfig`。

        Returns:
            None。

        Raises:
            ValueError: ``fusion`` 不为 None 但缺少 ``fuse`` 方法时。

        Note:
            构造期不校验"至少一路可用"：允许先构造空壳再注入（测试/延迟初始化），
            真正的检索请求如果没有可用路径会返回空结果并 warning。
        """
        self._query_processor = query_processor
        self._dense_retriever = dense_retriever
        self._sparse_retriever = sparse_retriever
        # 融合器允许为 None（降级交错合并），但一旦注入必须实现 fuse 契约。
        if fusion is not None and not callable(getattr(fusion, "fuse", None)):
            raise ValueError("fusion must provide a callable fuse() method")
        self._fusion = fusion
        self._config = config if config is not None else HybridSearchConfig()

    @property
    def config(self) -> HybridSearchConfig:
        """返回当前运行参数（只读引用）。

        Args:
            无。
        Returns:
            :class:`HybridSearchConfig` 实例。

        Raises:
            无。

        Note:
            返回同一对象；运行期修改会立即影响后续查询（类似 QueryProcessor 的可变语义）。
        """
        return self._config

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
        return_details: bool = False,
    ) -> list[RetrievalResult] | HybridSearchResult:
        """执行一次混合检索（六步编排）。

        Args:
            query: 用户原始查询，可含 ``collection:papers`` 等过滤语法。
            top_k: 最终返回条数；None 表示使用 ``config.fusion_top_k``。
            filters: 显式过滤条件；会**覆盖**查询内解析出的同名过滤器。
            trace: 可选 TraceContext，用于记录四个阶段。
            return_details: True 时返回 :class:`HybridSearchResult`，否则只返回结果列表。

        Returns:
            默认返回 ``RetrievalResult`` 列表（已融合、后置过滤、截断）；``return_details``
            为 True 时返回包含两路原始结果与错误信息的 :class:`HybridSearchResult`。

        Raises:
            ValueError: ``query`` 非字符串/空白，``top_k`` 非正整数，或 ``filters`` 非 dict 时。
            RuntimeError: 稠密与稀疏两路都失败时（系统已无法召回任何内容）。

        Note:
            单路失败不抛错：另一路结果会被返回并置 ``used_fallback=True``。两路都成功
            但都为空时返回空列表——这是"正常无命中"，不是故障。
        """
        # Step 1: 参数校验 + 计算最终条数。top_k 用 `or` 语义：None/0 都回退默认值。
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")
        if filters is not None and not isinstance(filters, dict):
            raise ValueError("filters must be a dict or None")
        effective_top_k = top_k or self._config.fusion_top_k
        if isinstance(effective_top_k, bool) or not isinstance(effective_top_k, int):
            raise ValueError("top_k must be a positive integer")
        if effective_top_k < 1:
            raise ValueError("top_k must be a positive integer")

        # Step 2: 查询预处理 + trace 埋点。埋点必须在检索之前，这样即使检索全崩，
        # trace 里也能看到用户到底输入了什么、解析出了哪些关键词。
        processing_start = time.monotonic()
        processed_query = self._process_query(query)
        self._record_stage(
            trace,
            "query_processing",
            {
                "method": "query_processor" if self._query_processor is not None else "split",
                "original_query": processed_query.original_query,
                "keywords": list(processed_query.keywords),
                # filters 不是 6.3 的必含字段，但 Dashboard 展示解析结果时很有用。
                "filters": dict(processed_query.filters),
            },
            elapsed_ms=(time.monotonic() - processing_start) * 1000.0,
        )

        # Step 3: 合并过滤条件。显式 filters 覆盖查询内解析值——调用方（MCP 参数）的
        # 意图优先于查询串里的语法，这样工具层可以强制限定 collection。
        merged_filters = self._merge_filters(processed_query.filters, filters)

        # Step 4: 执行两路检索。每路内部已按 6.3 写好 trace；这里只拿结果与错误。
        dense_results, sparse_results, dense_error, sparse_error = self._run_retrievals(
            processed_query=processed_query,
            filters=merged_filters,
            trace=trace,
        )

        # Step 5: 降级决策。两条路同时失败意味着没有任何召回来源，必须让调用方知道。
        if dense_error and sparse_error:
            raise RuntimeError(
                f"Both dense and sparse retrieval failed: dense={dense_error}; "
                f"sparse={sparse_error}"
            )

        used_fallback = False
        if dense_error:
            # 稠密路失败：用稀疏结果兜底，打上降级标记并记录 warning。
            logger.warning("Dense retrieval failed, using sparse results only: %s", dense_error)
            used_fallback = True
            fused_results = list(sparse_results)
        elif sparse_error:
            # 稀疏路失败：用稠密结果兜底。BM25 索引缺失是常见场景（未摄取过）。
            logger.warning("Sparse retrieval failed, using dense results only: %s", sparse_error)
            used_fallback = True
            fused_results = list(dense_results)
        else:
            # 两路都成功：走 RRF 融合；全空时也必须记录 fusion 阶段（result_count=0）。
            fused_results = self._fuse_results(
                dense_results=dense_results,
                sparse_results=sparse_results,
                top_k=effective_top_k,
                trace=trace,
            )

        # Step 6: 融合后兜底过滤（BM25 路不认识 filters，必须在这里统一裁剪），再截断。
        if self._config.metadata_filter_post and merged_filters:
            fused_results = self._apply_metadata_filters(fused_results, merged_filters)
        final_results = fused_results[:effective_top_k]

        # Step 7: 按 return_details 决定返回形态；详细模式携带两路原始结果供 CLI 展示。
        if return_details:
            return HybridSearchResult(
                results=final_results,
                dense_results=dense_results,
                sparse_results=sparse_results,
                processed_query=processed_query,
                dense_error=dense_error,
                sparse_error=sparse_error,
                used_fallback=used_fallback,
            )
        return final_results

    def _process_query(self, query: str) -> ProcessedQuery:
        """调用 QueryProcessor；未注入时降级为空格分词。

        Args:
            query: 原始查询字符串。

        Returns:
            :class:`ProcessedQuery`；降级路径的 filters 为空、keywords 为 ``query.split()``。

        Raises:
            无。QueryProcessor 的解析异常不在这里捕获（它本身不抛业务异常）。

        Note:
            降级路径保留原始 query 与空格分词结果，至少让两路检索能跑起来；这比"没有
            QueryProcessor 就完全不检索"更符合优雅降级原则。
        """
        if self._query_processor is not None:
            return self._query_processor.process(query)
        # 降级：没有预处理器时，按空白切词，filters 为空（无法解析过滤语法）。
        return ProcessedQuery(
            original_query=query,
            keywords=query.split(),
            filters={},
            expanded_terms=[],
        )

    @staticmethod
    def _merge_filters(
        query_filters: dict[str, Any] | None,
        explicit_filters: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """合并查询内解析的过滤条件与显式传入的过滤条件。

        Args:
            query_filters: QueryProcessor 从查询串解析出的 filters；可为 None。
            explicit_filters: 调用方显式传入的 filters；可为 None。

        Returns:
            新 dict：先放 query_filters，再用 explicit_filters 覆盖同名键。

        Raises:
            无。

        Note:
            采用"覆盖"而非"合并列表"：``collection`` 这类单值键无法合并，覆盖语义最
            可预测；需要多值时请用 ``tags``（它本身就是列表）。
        """
        merged: dict[str, Any] = {}
        if query_filters:
            merged.update(query_filters)
        if explicit_filters:
            merged.update(explicit_filters)
        return merged

    def _run_retrievals(
        self,
        processed_query: ProcessedQuery,
        filters: dict[str, Any],
        trace: Any | None,
    ) -> tuple[list[RetrievalResult], list[RetrievalResult], str | None, str | None]:
        """根据开关决定跑哪些检索路，并选择并行或串行执行。

        Args:
            processed_query: 已解析的查询（稀疏路需要其中的 keywords）。
            filters: 合并后的过滤条件。
            trace: 可选 TraceContext。

        Returns:
            ``(dense_results, sparse_results, dense_error, sparse_error)``；未执行的路
            返回空列表 + None 错误（"未执行"不是"失败"）。

        Raises:
            无。单路异常被各 ``_run_*`` 方法捕获并转成错误字符串。

        Note:
            稠密路需要原始查询（语义完整），稀疏路需要关键词列表，因此两路消费的字段
            不同；这也是 ``ProcessedQuery`` 同时保留 ``original_query`` 与 ``keywords``
            的原因。
        """
        # 稀疏路没有关键词时不跑：BM25 无法用空查询工作，跑了也只会得到空结果。
        run_dense = self._config.enable_dense and self._dense_retriever is not None
        run_sparse = (
            self._config.enable_sparse
            and self._sparse_retriever is not None
            and bool(processed_query.keywords)
        )

        # 没有任何可执行的检索路：返回空结果，让上层决定如何提示（不抛错）。
        if not run_dense and not run_sparse:
            logger.warning("No retrieval path is enabled or configured; returning empty results")
            return [], [], None, None

        # 两路都要跑且开启并行：线程池并发，单路超时/异常只影响该路。
        if run_dense and run_sparse and self._config.parallel_retrieval:
            return self._run_parallel_retrievals(
                processed_query=processed_query,
                filters=filters,
                trace=trace,
            )

        # 串行路径：先稠密后稀疏；即使稠密失败也继续跑稀疏，否则无从降级。
        dense_results: list[RetrievalResult] = []
        sparse_results: list[RetrievalResult] = []
        dense_error: str | None = None
        sparse_error: str | None = None
        if run_dense:
            dense_results, dense_error = self._run_dense_retrieval(
                processed_query=processed_query,
                filters=filters,
                trace=trace,
            )
        if run_sparse:
            sparse_results, sparse_error = self._run_sparse_retrieval(
                processed_query=processed_query,
                filters=filters,
                trace=trace,
            )
        return dense_results, sparse_results, dense_error, sparse_error

    def _run_parallel_retrievals(
        self,
        processed_query: ProcessedQuery,
        filters: dict[str, Any],
        trace: Any | None,
    ) -> tuple[list[RetrievalResult], list[RetrievalResult], str | None, str | None]:
        """用线程池并行执行两路检索，逐路收集结果与错误。

        Args:
            processed_query: 已解析的查询。
            filters: 合并后的过滤条件。
            trace: 可选 TraceContext；两个线程会并发调用 ``record_stage``，该方法只做
                list.append，CPython 下是线程安全的。

        Returns:
            与 :meth:`_run_retrievals` 相同的四元组。

        Raises:
            无。``future.result`` 的超时/异常都被转成该路的错误字符串。

        Note:
            ``max_workers=2`` 是硬编码的：混合检索永远只有两路，更多线程没有收益，
            反而会放大 Embedding 网关的并发压力。
        """
        dense_results: list[RetrievalResult] = []
        sparse_results: list[RetrievalResult] = []
        dense_error: str | None = None
        sparse_error: str | None = None

        # 上下文管理器退出时会等待两个任务结束；单路超时只是不再等它的结果。
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="hybrid-search") as executor:
            futures: dict[Any, str] = {
                executor.submit(
                    self._run_dense_retrieval, processed_query, filters, trace
                ): "dense",
                executor.submit(
                    self._run_sparse_retrieval, processed_query, filters, trace
                ): "sparse",
            }

            for future, route in futures.items():
                # 逐路等待：某一路超时/抛错只标记该路，另一路的结果照常使用。
                try:
                    results, error = future.result(timeout=RETRIEVAL_TIMEOUT_SECONDS)
                except FuturesTimeoutError:
                    error = f"{route} retrieval timed out after {RETRIEVAL_TIMEOUT_SECONDS}s"
                    results = []
                    logger.warning(error)
                except Exception as exc:  # noqa: BLE001 - 线程内未捕获异常兜底
                    error = f"{route} retrieval raised an unexpected error: {exc}"
                    results = []
                    logger.warning(error)
                if route == "dense":
                    dense_results, dense_error = results, error
                else:
                    sparse_results, sparse_error = results, error
        return dense_results, sparse_results, dense_error, sparse_error

    def _run_dense_retrieval(
        self,
        processed_query: ProcessedQuery,
        filters: dict[str, Any],
        trace: Any | None,
    ) -> tuple[list[RetrievalResult], str | None]:
        """执行稠密路检索并写 ``dense_retrieval`` trace。

        Args:
            processed_query: 已解析的查询；使用 ``original_query`` 做语义检索。
            filters: 合并后的过滤条件，原样传给向量库。
            trace: 可选 TraceContext。

        Returns:
            ``(results, error)``：成功时 error 为 None；失败时 results 为空列表。

        Raises:
            无。这是"故障隔离边界"：任何后端异常都在此转成错误字符串，交给编排层决策。

        Note:
            失败时也要写 trace（含 ``error`` 与 ``result_count: 0``）：Dashboard 需要
            看到"这一路失败了"，而不是"这一路不存在"。
        """
        retriever = self._dense_retriever
        if retriever is None:  # 防御：调用方应保证 run_dense 为真才调用
            return [], "Dense retriever is not configured"
        provider = str(getattr(retriever, "provider_name", "unknown") or "unknown")
        top_k = self._config.dense_top_k
        started = time.monotonic()

        try:
            results = retriever.retrieve(
                query=processed_query.original_query,
                top_k=top_k,
                filters=filters,
                trace=trace,
            )
            # 契约要求 list；非 list 视为后端违约，按失败处理（避免后续迭代报错）。
            if not isinstance(results, list):
                raise TypeError(
                    f"dense retriever returned {type(results).__name__}, expected list"
                )
        except Exception as exc:  # noqa: BLE001 - 单路故障隔离
            elapsed_ms = (time.monotonic() - started) * 1000.0
            error_message = f"Dense retrieval failed: {exc}"
            logger.warning(error_message)
            self._record_stage(
                trace,
                "dense_retrieval",
                {
                    "method": "dense",
                    "provider": provider,
                    "top_k": top_k,
                    "result_count": 0,
                    "chunks": [],
                    "error": str(exc),
                },
                elapsed_ms=elapsed_ms,
            )
            return [], error_message

        # 成功路径：记录命中数与轻量快照，供 Dashboard 的 Dense Retrieval 标签页消费。
        elapsed_ms = (time.monotonic() - started) * 1000.0
        self._record_stage(
            trace,
            "dense_retrieval",
            {
                "method": "dense",
                "provider": provider,
                "top_k": top_k,
                "result_count": len(results),
                "chunks": _snapshot_results(results),
            },
            elapsed_ms=elapsed_ms,
        )
        return results, None

    def _run_sparse_retrieval(
        self,
        processed_query: ProcessedQuery,
        filters: dict[str, Any],
        trace: Any | None,
    ) -> tuple[list[RetrievalResult], str | None]:
        """执行稀疏路检索并写 ``sparse_retrieval`` trace。

        Args:
            processed_query: 已解析的查询；使用 ``keywords`` 做 BM25 打分。
            filters: 合并后的过滤条件；其中 ``collection`` 决定加载哪个 BM25 索引。
            trace: 可选 TraceContext。

        Returns:
            ``(results, error)``：成功时 error 为 None；失败时 results 为空列表。

        Raises:
            无。与稠密路一样，这里只做故障隔离，不做降级决策。

        Note:
            BM25 索引按 collection 分目录，因此必须从 filters 里取 collection；取不到时
            交给 SparseRetriever 的 ``default_collection``。
        """
        retriever = self._sparse_retriever
        if retriever is None:  # 防御：调用方应保证 run_sparse 为真才调用
            return [], "Sparse retriever is not configured"
        keywords = list(processed_query.keywords)
        if not keywords:
            # 没有关键词就不该走到这里；返回空结果而不是抛错，保持编排容错。
            return [], None
        provider = str(getattr(retriever, "provider_name", "unknown") or "unknown")
        top_k = self._config.sparse_top_k
        collection = self._resolve_collection(filters)
        started = time.monotonic()

        try:
            results = retriever.retrieve(
                keywords=keywords,
                top_k=top_k,
                collection=collection,
                trace=trace,
            )
            if not isinstance(results, list):
                raise TypeError(
                    f"sparse retriever returned {type(results).__name__}, expected list"
                )
        except Exception as exc:  # noqa: BLE001 - 单路故障隔离
            elapsed_ms = (time.monotonic() - started) * 1000.0
            error_message = f"Sparse retrieval failed: {exc}"
            logger.warning(error_message)
            self._record_stage(
                trace,
                "sparse_retrieval",
                {
                    "method": "bm25",
                    "provider": provider,
                    "keyword_count": len(keywords),
                    "top_k": top_k,
                    "result_count": 0,
                    "chunks": [],
                    "error": str(exc),
                },
                elapsed_ms=elapsed_ms,
            )
            return [], error_message

        # 成功路径：6.3 要求 keyword_count 而不是 provider，但也顺手带上 provider。
        elapsed_ms = (time.monotonic() - started) * 1000.0
        self._record_stage(
            trace,
            "sparse_retrieval",
            {
                "method": "bm25",
                "provider": provider,
                "keyword_count": len(keywords),
                "top_k": top_k,
                "result_count": len(results),
                "chunks": _snapshot_results(results),
            },
            elapsed_ms=elapsed_ms,
        )
        return results, None

    @staticmethod
    def _resolve_collection(filters: dict[str, Any] | None) -> str | None:
        """从过滤条件中提取 collection 名，供 BM25 索引加载使用。

        Args:
            filters: 合并后的过滤条件；可为 None。

        Returns:
            collection 字符串；不存在或类型不对时返回 None（由检索器用默认集合）。

        Raises:
            无。

        Note:
            只接受非空字符串：``collection:[a,b]`` 这类畸形值不能拿去拼路径，否则会
            在 BM25Indexer 内部产生难以理解的目录不存在错误。
        """
        if not isinstance(filters, dict):
            return None
        value = filters.get("collection")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    def _fuse_results(
        self,
        dense_results: list[RetrievalResult],
        sparse_results: list[RetrievalResult],
        top_k: int,
        trace: Any | None,
    ) -> list[RetrievalResult]:
        """融合两路结果并写 ``fusion`` trace。

        Args:
            dense_results: 稠密路结果。
            sparse_results: 稀疏路结果。
            top_k: 融合后保留条数。
            trace: 可选 TraceContext。

        Returns:
            融合后的 ``RetrievalResult`` 列表。

        Raises:
            ValueError: 注入的融合器内部抛 ValueError（如参数非法）时向上传播。

        Note:
            两路全空时**仍写 fusion trace**（``result_count: 0``），这样 Dashboard 能
            区分"融合后为空"与"根本没跑融合"；RRFFusion 对空列表会抛 ValueError，
            因此必须在调用前短路。
        """
        started = time.monotonic()
        input_sizes = [len(dense_results), len(sparse_results)]
        # 6.3 的 input_lists 是"参与融合的列表数量"（Dashboard 按数值渲染），列表长度另放
        # input_sizes：两者语义不同，混用会让 Dashboard 的 Input Lists 指标变成 0。
        input_list_count = len(input_sizes)

        if not dense_results and not sparse_results:
            # 双路都空：不调用融合器（RRF 拒收空列表），但 trace 仍要记录。
            fused: list[RetrievalResult] = []
            method = "rrf"
        elif self._fusion is None:
            # 未注入融合器：降级为交错合并，保证两路都有露出的机会。
            fused = self._interleave_results(dense_results, sparse_results)[:top_k]
            method = "interleave"
        else:
            fused = self._fusion.fuse(
                [dense_results, sparse_results],
                top_k=top_k,
                trace=trace,
            )
            method = "rrf"

        # 6.3 fusion 字段：method / input_lists / top_k / result_count / chunks。
        elapsed_ms = (time.monotonic() - started) * 1000.0
        self._record_stage(
            trace,
            "fusion",
            {
                "method": method,
                "input_lists": input_list_count,
                "input_sizes": input_sizes,
                "top_k": top_k,
                "result_count": len(fused),
                "chunks": _snapshot_results(fused),
            },
            elapsed_ms=elapsed_ms,
        )
        return fused

    @staticmethod
    def _interleave_results(
        dense_results: list[RetrievalResult],
        sparse_results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """交错合并两路结果（融合器缺省时的降级策略）。

        Args:
            dense_results: 稠密路结果（按相关性降序）。
            sparse_results: 稀疏路结果（按 BM25 分降序）。

        Returns:
            交错后的结果列表：``dense[0], sparse[0], dense[1], sparse[1], ...``，
            同一 ``chunk_id`` 只保留首次出现。

        Raises:
            无。

        Note:
            交错而非简单拼接，是为了让两路在最终 top_k 里都有代表；按 chunk_id 去重是
            因为同一 chunk 同时被两路命中时不应该在响应里出现两次。
        """
        merged: list[RetrievalResult] = []
        seen: set[str] = set()
        max_length = max(len(dense_results), len(sparse_results))
        for index in range(max_length):
            # 每一轮先稠密后稀疏，保持"稠密优先"的稳定偏好，同时给 BM25 一半曝光。
            for source in (dense_results, sparse_results):
                if index >= len(source):
                    continue
                result = source[index]
                if result.chunk_id in seen:
                    continue
                seen.add(result.chunk_id)
                merged.append(result)
        return merged

    def _apply_metadata_filters(
        self,
        results: list[RetrievalResult],
        filters: dict[str, Any],
    ) -> list[RetrievalResult]:
        """按过滤条件对融合结果做后置裁剪。

        Args:
            results: 融合后的结果列表。
            filters: 合并后的过滤条件；空 dict 时原样返回。

        Returns:
            满足全部条件的结果列表（保持原顺序）；单条结果异常按不匹配处理。

        Raises:
            无。过滤是"尽力而为"：metadata 缺失的字段视为不匹配，而不是抛错。

        Note:
            这是 BM25 路唯一的过滤机会：向量库查询支持 filters，但 BM25 索引只认关键词，
            因此必须在融合后统一裁剪，否则会漏出别的 collection 的文档。
        """
        if not filters:
            return results
        filtered: list[RetrievalResult] = []
        for result in results:
            # metadata 不是 dict 时视为空字典：宁可漏掉一条，也不要让过滤整体崩掉。
            metadata = result.metadata if isinstance(result.metadata, dict) else {}
            if self._matches_filters(metadata, filters):
                filtered.append(result)
        return filtered

    @staticmethod
    def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
        """判断单条结果的 metadata 是否满足全部过滤条件。

        Args:
            metadata: 结果元数据。
            filters: 过滤条件字典。

        Returns:
            True 表示全部条件命中；任一条件不满足返回 False。

        Raises:
            无。

        Note:
            各键的匹配语义（规格 7.6）：
            - ``collection``：精确匹配，metadata 缺该键时回退 ``source_collection``；
              **两个键都缺失时放行**（collection 由存储分区保证，见方法内注释）；
            - ``doc_type``：精确匹配；
            - ``tags``：集合交集非空（metadata 的 tags 兼容 list 与逗号串）；
            - ``source_path``：子串匹配（便于按目录/文件名前缀过滤）；
            - 其余键：精确相等。
        """
        for key, expected in filters.items():
            if key == "collection":
                # 兼容旧数据的 source_collection 键名；两个键都缺失时放行而不是拒绝：
                # 本项目的 collection 是**存储分区**（Chroma collection / BM25 目录），
                # 结果本身已经由绑定该分区的检索器限定过；chunk metadata 并不冗余
                # collection 字段（见 5.2 的必填项），若在这里按"缺失=不匹配"处理，
                # 会把评估/CLI 传入 filters 时的整批结果误杀。
                actual = metadata.get("collection")
                if actual is None:
                    actual = metadata.get("source_collection")
                if actual is None:
                    continue
                if str(actual) != str(expected):
                    return False
            elif key == "doc_type":
                # doc_type 精确匹配：大小写敏感（约定摄取侧统一小写）。
                if str(metadata.get("doc_type", "")) != str(expected):
                    return False
            elif key == "tags":
                # 标签用交集判定：查询要 a,b，文档有 b,c 也算命中（OR 语义）。
                actual_tags = HybridSearch._normalize_tags(metadata.get("tags"))
                expected_tags = HybridSearch._normalize_tags(expected)
                if not actual_tags or not expected_tags:
                    return False
                if not (actual_tags & expected_tags):
                    return False
            elif key == "source_path":
                # 子串匹配：支持 "documents/" 或 "demo.pdf" 这类前缀/片段过滤。
                if str(expected) not in str(metadata.get("source_path", "")):
                    return False
            else:
                # 自定义键走精确匹配；metadata 中不存在则自然不相等。
                if metadata.get(key) != expected:
                    return False
        return True

    @staticmethod
    def _normalize_tags(value: Any) -> set[str]:
        """把 tags 的各种存储形态归一化为字符串集合。

        Args:
            value: 可能是 None、逗号分隔字符串、list/tuple/set，或单个标量。

        Returns:
            去空白后的标签集合；无法解析时返回空集合。

        Raises:
            无。

        Note:
            摄取侧把 list 写入 Chroma 时会转成逗号串（``_sanitize_metadata``），
            而内存里的结果又可能是 list，因此两种形态都必须支持。
        """
        if value is None:
            return set()
        # 字符串按逗号拆分；空串拆分后得到空集合。
        if isinstance(value, str):
            return {item.strip() for item in value.split(",") if item.strip()}
        # 列表/元组/集合逐项转字符串并按逗号二次拆分（兼容 ["a,b"] 这种嵌套写法）。
        if isinstance(value, (list, tuple, set)):
            tags: set[str] = set()
            for item in value:
                if isinstance(item, str):
                    tags.update(part.strip() for part in item.split(",") if part.strip())
                elif item is not None:
                    tags.add(str(item))
            return tags
        return {str(value)}

    @staticmethod
    def _record_stage(
        trace: Any | None,
        stage_name: str,
        data: dict[str, Any],
        elapsed_ms: float | None = None,
    ) -> None:
        """安全地写一条 trace 阶段记录。

        Args:
            trace: TraceContext 或 None；为 None 时直接返回。
            stage_name: 阶段名（6.3 约定的枚举值）。
            data: 阶段负载；必须含 ``method`` 字段。
            elapsed_ms: 阶段耗时（毫秒），None 表示不记录耗时。

        Returns:
            None。

        Raises:
            无。trace 是旁路能力，任何异常都不应影响检索结果。

        Note:
            统一走这个方法而不是各处 ``trace.record_stage``，是为了在 trace 为 None 时
            少写一堆 if，同时给未来"trace 采样/过滤"留一个集中修改点。
        """
        if trace is None:
            return
        trace.record_stage(stage_name, data, elapsed_ms=elapsed_ms)


def create_hybrid_search(
    settings: Settings | None = None,
    query_processor: QueryProcessor | None = None,
    dense_retriever: DenseRetriever | None = None,
    sparse_retriever: SparseRetriever | None = None,
    fusion: RRFFusion | None = None,
) -> HybridSearch:
    """装配 HybridSearch；缺省依赖惰性创建。

    Args:
        settings: 全局配置；None 时通过 ``load_settings()`` 加载仓库默认配置。
        query_processor: 查询预处理器；None 时创建默认实例。
        dense_retriever: 稠密检索器；None 时用 ``create_dense_retriever(settings)``。
        sparse_retriever: 稀疏检索器；None 时用 ``create_sparse_retriever(settings)``。
        fusion: 融合器；None 时按 ``settings.retrieval.rrf_k`` 创建 ``RRFFusion``。

    Returns:
        装配完成的 :class:`HybridSearch`。

    Raises:
        SettingsError: ``settings`` 为 None 且默认配置文件缺失/非法时。
        RuntimeError: 默认检索器创建失败（Embedding/向量库未配置）时。

    Example:
        >>> search = create_hybrid_search(load_settings())
        >>> isinstance(search.config, HybridSearchConfig)
        True

    Note:
        **惰性 import 只发生在被缺省创建的子工厂里**（dense/sparse 模块内部），本函数
        自身位于 query_engine 包内，模块级 import 兄弟模块不会形成循环。
    """
    # settings 缺省且确实需要它时才加载：若调用方把 dense/sparse/fusion 全部注入，本函数
    # 不读磁盘配置也能用默认 HybridSearchConfig 工作（测试常用这种全注入形态）。
    if settings is None and (
        dense_retriever is None or sparse_retriever is None or fusion is None
    ):
        from src.core.settings import load_settings

        settings = load_settings()

    # 各依赖缺省时按配置创建；显式注入的实例永远优先，便于测试与插件替换。
    if query_processor is None:
        query_processor = create_query_processor()
    if dense_retriever is None:
        dense_retriever = create_dense_retriever(settings)  # type: ignore[arg-type]
    if sparse_retriever is None:
        sparse_retriever = create_sparse_retriever(settings)  # type: ignore[arg-type]
    if fusion is None:
        fusion = RRFFusion(k=settings.retrieval.rrf_k)  # type: ignore[union-attr]

    # 每路候选数/融合后条数全部来自 settings；无 settings（全注入场景）用 dataclass 默认值。
    if settings is not None:
        config = HybridSearchConfig(
            dense_top_k=settings.retrieval.dense_top_k,
            sparse_top_k=settings.retrieval.sparse_top_k,
            fusion_top_k=settings.retrieval.fusion_top_k,
        )
    else:
        config = HybridSearchConfig()
    return HybridSearch(
        query_processor=query_processor,
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        fusion=fusion,
        config=config,
    )
