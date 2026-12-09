"""CLI 查询入口：一次命令行调用跑通"预处理 → 双路召回 → RRF 融合 → 可选精排"。

为什么存在这个模块
------------------
MCP Server 的查询工具只能被 MCP 客户端调用，人工验证检索质量时既不方便、也看不到中间态。
本脚本把 7.x 的查询链路原样搬到一个独立进程里，并用 ``--verbose`` 展示 DENSE / SPARSE /
FUSION 三路原始结果与降级信息，让"召回不对"这类问题能在终端里直接定位，而不必去翻
Dashboard。它也是 17.1 操作序列里"第二步验证"的标准入口。

设计原则：
- **单一装配点**：``_build_components`` 是 CLI 唯一的组件装配处，顺序与 MCP 工具（10.4）
  完全一致：向量库 → Embedding → 稠密/稀疏检索 → HybridSearch → Reranker。任何一处
  装配差异都会造成"CLI 查得到、MCP 查不到"，所以必须共用同一套工厂。
- **优雅降级**：稠密路不可用（最常见的是没配 Embedding 密钥）时只降级为 BM25 单路并明确
  告警，而不是让整条命令失败——这样"没有密钥但想验证 BM25"的场景仍然可用。
- **只读**：本脚本不写任何业务数据，只追加一条 query trace 到 ``logs/traces.jsonl``。

注意事项：
- BM25 的 chunk_id 与 Chroma 向量 ID 同源（9.2 Step 2），因此稀疏路回查正文依赖向量库里
  仍有这些 ID；删除文档后必须重建 BM25（见 ``scripts/rebuild_bm25_index.py``）。
- ``--collection`` 缺省为字符串 ``"default"``（与 ``ingest.py`` 一致），而不是
  ``settings.vector_store.collection_name``：两者不一致时以摄取侧为准才查得到数据。
- ``SparseRetriever`` 必须显式传 ``default_collection=collection``。工厂
  ``create_sparse_retriever`` 把该值硬编码为 ``"default"``，而 BM25 文件是
  ``data/db/bm25/{collection}/{collection}_bm25.json``——传错就永远加载不到索引，
  稀疏召回会静默为空。
- 本脚本在 Windows 把 stdout/stderr 重包为 UTF-8，否则中文结果在 GBK 控制台会抛
  ``UnicodeEncodeError``。
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 仓库根：scripts/query.py 的上一级即仓库根。必须赶在 import src.* 之前插入 sys.path，
# 否则从任意 CWD 直接运行都会 ModuleNotFoundError: No module named 'src'。
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Windows 控制台默认 GBK：中文查询/结果 print 会抛 UnicodeEncodeError。
# errors="replace" 保证极端字符不会让查询结果丢在输出层。
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.core.network import (  # noqa: E402
    DISABLE_PROXY_ENV,
    disable_proxy_for_process,
    proxy_policy_summary,
)
from src.core.query_engine.dense_retriever import create_dense_retriever  # noqa: E402
from src.core.query_engine.hybrid_search import (  # noqa: E402
    HybridSearch,
    HybridSearchResult,
    create_hybrid_search,
)
from src.core.query_engine.query_processor import create_query_processor  # noqa: E402
from src.core.query_engine.reranker import (  # noqa: E402
    CoreReranker,
    create_core_reranker,
)
from src.core.query_engine.sparse_retriever import SparseRetriever  # noqa: E402
from src.core.settings import (  # noqa: E402
    Settings,
    SettingsError,
    load_settings,
    resolve_path,
)
from src.core.trace.trace_collector import TraceCollector  # noqa: E402
from src.core.trace.trace_context import TraceContext  # noqa: E402
from src.core.types import RetrievalResult  # noqa: E402
from src.ingestion.storage.bm25_indexer import BM25Indexer  # noqa: E402
from src.libs.embedding.embedding_factory import EmbeddingFactory  # noqa: E402
from src.libs.vector_store.vector_store_factory import VectorStoreFactory  # noqa: E402
from src.observability.logger import configure_cli_logging, get_logger  # noqa: E402

# 缺省集合名：与 ingest.py 保持一致，保证"摄取到哪、默认就查到哪"。
DEFAULT_COLLECTION = "default"

# 每条结果展示的正文长度：终端里只看前 200 字符，够判断相关性又不至于刷屏。
TEXT_PREVIEW_LENGTH = 200


class _UnavailableDenseRetriever:
    """稠密路装配失败时的占位检索器（把"不可用"显式化成单路降级）。

    职责：
        在 Embedding 客户端创建失败（最常见：没配 API Key）时充当稠密路。这样
        ``HybridSearch`` 会把它记为 ``dense_error`` 并降级到 BM25 单路；如果直接传
        ``dense_retriever=None``，``create_hybrid_search`` 会把它理解为"未注入"并再次
        调用工厂重建，于是查询会以装配异常失败——降级逻辑失效。

    设计原则：
        - 只实现契约的最小面：``provider_name`` + ``retrieve``。
        - 每次调用都抛 ``RuntimeError``：失败原因随异常消息进入 trace 与 ``--verbose``，
          用户看到的是"为什么没有稠密结果"，而不是一个空列表。

    Attributes:
        provider_name: 固定 ``"unavailable"``，写入 trace 的 provider 字段。
        reason: 装配失败的原始原因（异常类型 + 消息）。

    Example:
        >>> stub = _UnavailableDenseRetriever("missing API key")  # doctest: +SKIP
        >>> stub.retrieve(query="q", top_k=1, filters=None)  # doctest: +SKIP
        Traceback (most recent call last):
        RuntimeError: missing API key
    """

    # 固定 provider 标签：Dashboard 的 Dense 阶段会显示 "unavailable"，一眼看出是环境问题。
    provider_name = "unavailable"

    def __init__(self, reason: str) -> None:
        """保存装配失败原因。

        Args:
            reason: 失败的原始原因（通常是 ``f"{type(exc).__name__}: {exc}"``）。

        Returns:
            None。

        Raises:
            无。

        Note:
            这里不做任何校验：reason 只用于人读日志，空串也不会破坏任何逻辑。
        """
        self.reason = reason

    def retrieve(self, **kwargs: Any) -> list[RetrievalResult]:
        """模拟一次必然失败的稠密检索。

        Args:
            **kwargs: 与 ``DenseRetriever.retrieve`` 同名的关键字参数（本实现不使用）。

        Returns:
            从不返回（一定会抛异常）。

        Raises:
            RuntimeError: 永远抛出，消息里带装配失败原因。

        Note:
            不使用 ``NotImplementedError``：语义上这不是"未实现"，而是"本机环境不可用"，
            用 RuntimeError 才能与 HybridSearch 的降级分支对齐。
        """
        # 直接把原因抛给 HybridSearch 的故障隔离边界，由它转成 dense_error 字符串。
        raise RuntimeError(f"稠密检索不可用：{self.reason}")


@dataclass
class QueryComponents:
    """CLI 装配完成、可供一次查询使用的组件集合。

    职责：
        把"查一次"所需的依赖打包成一个不可变的小对象，让 ``_run_query`` 只依赖它而不是
        依赖全局状态——这样装配与执行可以分别测试。

    设计原则：
        - 只装必要项：向量库等只用于装配，不暴露给查询逻辑，避免 CLI 顺手写库。
        - 降级信息显式化：``dense_enabled`` / ``dense_error`` 记录稠密路是否装配成功，
          让输出层能解释"为什么只有 BM25 结果"。

    Attributes:
        hybrid_search: 混合检索编排器（必存在；可能是稀疏单路）。
        reranker: 精排调度器；``is_enabled=False`` 时调用 ``rerank`` 也只是原序直通。
        collection: 本次绑定的 collection 名（写 trace 与展示用）。
        dense_enabled: 稠密路是否装配成功。
        dense_error: 稠密路装配失败原因；成功时为 None。

    Example:
        >>> components = _build_components(load_settings(), "default")  # doctest: +SKIP
        >>> components.collection  # doctest: +SKIP
        'default'
    """

    hybrid_search: HybridSearch
    reranker: CoreReranker
    collection: str
    dense_enabled: bool
    dense_error: str | None = None
    # 多查询（RAG-Fusion）包装器；None 表示走单查询路径（默认）。
    multi_search: Any | None = None


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；None 表示取 ``sys.argv[1:]``。

    Returns:
        含 ``query`` / ``collection`` / ``top_k`` / ``config`` / ``no_rerank`` /
        ``verbose`` 六个属性的 Namespace。

    Raises:
        SystemExit: ``--help`` 或参数非法时由 argparse 抛出（退出码 2）。

    Note:
        ``--query`` 必填：空查询既没有检索价值，也会在 HybridSearch 里先抛 ValueError；
        让 argparse 直接拒绝能给出更清楚的用法提示。
    """
    parser = argparse.ArgumentParser(
        prog="query.py",
        description="对已摄取的知识库执行一次混合检索（可选精排）。",
    )
    # 查询串：既可以是自然语言，也可以带 `collection:papers` 这类过滤语法（由 QueryProcessor 解析）。
    parser.add_argument("--query", "-q", required=True, help="查询语句。")
    # 集合名决定 Chroma collection 与 BM25 索引目录两处落点，必须与摄取侧一致。
    parser.add_argument(
        "--collection",
        "-c",
        default=DEFAULT_COLLECTION,
        help=f"目标 collection 名（默认 {DEFAULT_COLLECTION}）。",
    )
    # 最终返回条数：None 会回退 fusion_top_k；这里给显式默认值让 CLI 行为可预期。
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="最终返回条数（默认 10）。",
    )
    # 备选配置文件：便于对比不同 provider 配置下的召回质量。
    parser.add_argument(
        "--config",
        default=None,
        help="配置文件路径（默认 <repo>/config/settings.yaml）。",
    )
    # 关闭精排：用于观察"纯混合检索"的原始排序，也是排查精排副作用的第一手段。
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="跳过精排，直接输出融合结果。",
    )
    # 展示中间态：预处理关键词、两路原始结果、融合结果与降级信息。
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="打印预处理结果与 DENSE/SPARSE/FUSION 三段中间结果。",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="仅本进程直连：忽略 HTTP(S)_PROXY 环境变量（不影响机器上其它应用）",
    )
    return parser.parse_args(argv)


def _print_results(results: Sequence[RetrievalResult], title: str) -> None:
    """按统一格式打印一组检索结果。

    Args:
        results: 待打印的 ``RetrievalResult`` 列表（保持传入顺序，不做任何重排）。
        title: 段落标题，如 ``"DENSE"`` / ``"SPARSE"`` / ``"FUSION"`` / ``"RERANK"``。

    Returns:
        None（只写 stdout）。

    Raises:
        无。metadata 缺字段时用 ``-`` 占位，单条坏数据不会中断整段输出。

    Note:
        字段顺序刻意固定为 score → id → source_path/chunk_index/page_num → text：
        前三个用来判断"是不是想要的那篇"，正文用来判断"这一段是否回答了问题"。
    """
    # Step 1: 段落头带上条数，空结果也能一眼看出是"没有命中"而不是"没打印"。
    print(f"\n--- {title} ({len(results)} 条) ---")
    if not results:
        print("  (无结果)")
        return

    # Step 2: 逐条输出。序号从 1 开始，与上面段落头的人读习惯一致。
    for index, result in enumerate(results, 1):
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        source_path = metadata.get("source_path", "-")
        chunk_index = metadata.get("chunk_index", "-")
        # page_num 是本项目约定的页码字段；老数据可能只写了 page，这里做一次兼容回退。
        page_num = metadata.get("page_num", metadata.get("page", "-"))

        # Step 3: 第一行是"排序依据"：分数与 ID 必须保留四位/原样，便于跨次运行对比。
        print(f"#{index} score={result.score:.4f} id={result.chunk_id}")
        # Step 4: 第二行是"出处"：这三项决定了引用能不能定位到原文。
        print(f"    source_path={source_path} chunk_index={chunk_index} page_num={page_num}")
        # Step 5: 第三行是正文预览——换行压成空格，避免一条结果占十几行。
        preview = " ".join(str(result.text or "").split())[:TEXT_PREVIEW_LENGTH]
        print(f"    text={preview}")


def _snapshot_results(results: Sequence[RetrievalResult]) -> list[dict[str, Any]]:
    """把结果列表压成可 JSON 序列化的轻量快照（写进 trace.metadata）。

    Args:
        results: 最终结果列表。

    Returns:
        ``[{"id", "score", "source_path", "chunk_index"}, ...]``；字段缺失时用 None，
        序列化永远不会失败。

    Raises:
        无。

    Note:
        Dashboard 的 Query Traces 页面直接读 ``metadata["final_results"]`` 渲染最终结果表
        （与 MCP 工具写入的字段名保持一致），因此这里不能塞 dataclass 或 Path 对象。
    """
    # Step 1: 逐条抽取展示所需的最小字段集；score 保留 4 位避免 JSONL 里出现超长浮点。
    snapshot: list[dict[str, Any]] = []
    for result in results:
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        snapshot.append(
            {
                "id": result.chunk_id,
                "score": round(float(result.score), 4),
                "source_path": metadata.get("source_path"),
                "chunk_index": metadata.get("chunk_index"),
            }
        )

    # Step 2: 返回新列表，调用方修改不会影响原始结果对象。
    return snapshot


def _build_components(settings: Settings, collection: str) -> QueryComponents:
    """装配一次查询所需的全部组件（与 MCP 工具 10.4 同一套顺序）。

    Args:
        settings: 已加载的全局配置。
        collection: 目标 collection 名；同时决定 Chroma binding 与 BM25 索引目录。

    Returns:
        :class:`QueryComponents`：HybridSearch + CoreReranker + 降级状态。

    Raises:
        RuntimeError: 向量库无法创建（目录不可写、collection 名非法）时。
        SettingsError: 配置在装配期被再次校验失败时。
        ValueError: 稀疏检索器参数非法（collection 为空）时。

    Note:
        稠密路的 ``RuntimeError``（多为缺 Embedding 密钥）被**有意吞掉**并降级：
        稀疏单路仍然能回答"关键词是否命中"这个问题，比整条命令失败有用得多。
        向量库自身失败则不吞——没有向量库连 BM25 回查正文都做不到。
    """
    # Step 1: 向量库——按 collection 绑定。ChromaStore 对同路径 client 做了进程级缓存，
    # 因此这里多次构造不会打开多个 Rust client（那是崩溃级问题）。
    vector_store = VectorStoreFactory.create(settings, collection_name=collection)

    # Step 2: 稠密路 = Embedding 客户端 + DenseRetriever。缺失密钥时只降级、不失败。
    dense_retriever: Any
    dense_error: str | None = None
    try:
        embedding_client = EmbeddingFactory.create(settings)
        dense_retriever = create_dense_retriever(
            settings,
            embedding_client=embedding_client,
            vector_store=vector_store,
        )
    except Exception as exc:  # noqa: BLE001 - 缺密钥/网络配置错误统一转成降级
        dense_error = f"{type(exc).__name__}: {exc}"
        get_logger("modular-rag.cli.query").warning(
            "稠密检索不可用，降级为 BM25 单路：%s", dense_error
        )
        # 用显式占位实现而非 None：create_hybrid_search 会把 None 当成"未注入"并重建。
        dense_retriever = _UnavailableDenseRetriever(dense_error)

    # Step 3: 稀疏路。索引目录必须与摄取侧一致（data/db/bm25/{collection}），
    # 且 default_collection 必须显式传入 collection——否则会去找 default_bm25.json。
    bm25_index_dir = resolve_path(f"data/db/bm25/{collection}")
    sparse_retriever = SparseRetriever(
        settings=settings,
        bm25_indexer=BM25Indexer(index_dir=bm25_index_dir),
        vector_store=vector_store,
        default_collection=collection,
    )

    # Step 4: 混合检索编排器。query_processor 由工厂按默认配置创建（与 MCP 工具一致），
    # 两路检索器显式注入，保证 CLI 与 MCP 的召回口径完全相同。
    hybrid_search = create_hybrid_search(
        settings,
        query_processor=create_query_processor(),
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
    )

    # Step 5: 精排调度器。是否真正重排由 settings.rerank 决定（is_enabled），
    # 工厂创建失败也只会降级为 no-op，不会阻断查询。
    reranker = create_core_reranker(settings)

    # Step 5b: 多查询（RAG-Fusion）——只有配置启用时才包装一层，否则保持单查询路径。
    # 包装后拿不到 HybridSearchResult（两路详情），--verbose 会相应提示，这是已知取舍。
    multi_search: MultiQuerySearch | None = None
    if bool((settings.retrieval.multi_query or {}).get("enabled", False)):
        from src.core.query_engine.multi_query import MultiQuerySearch
        from src.core.query_engine.query_rewriter import QueryRewriter

        multi_search = MultiQuerySearch(hybrid_search, QueryRewriter(settings))
        get_logger("modular-rag.cli.query").info(
            "multi-query enabled | mode=%s | max_variants=%d",
            multi_search.rewriter.mode,
            multi_search.rewriter.max_variants,
        )

    # Step 6: 打包返回；dense_enabled 让输出层能解释"为什么结果全来自 BM25"。
    return QueryComponents(
        hybrid_search=hybrid_search,
        reranker=reranker,
        collection=collection,
        dense_enabled=dense_error is None,
        dense_error=dense_error,
        multi_search=multi_search,
    )


def _run_query(
    components: QueryComponents,
    query: str,
    top_k: int,
    enable_rerank: bool,
    verbose: bool,
) -> list[RetrievalResult]:
    """执行一次查询：检索 → 可选精排 → 打印 → 落 trace。

    Args:
        components: 已装配的组件集合。
        query: 用户原始查询串。
        top_k: 最终返回条数（同时用作精排后保留数）。
        enable_rerank: 是否允许精排（``--no-rerank`` 时为 False）。
        verbose: 是否打印预处理结果与三段中间结果。

    Returns:
        最终结果列表（已融合、可选精排、最多 ``top_k`` 条）；无命中时为 ``[]``。

    Raises:
        ValueError: 查询为空或 ``top_k`` 非法时（由 HybridSearch / Reranker 校验抛出）。
        RuntimeError: 稠密与稀疏两路同时失败时（系统已无任何召回来源）。

    Note:
        trace 在 ``finally`` 里收集：即使检索抛错，用户仍然能在 Dashboard 看到这次失败查询
        的预处理阶段，从而区分"没数据"与"检索崩了"。
    """
    # Step 1: 建 trace 并写入 Dashboard 需要的元信息（query 截断到 200 字符防超长行）。
    trace = TraceContext(trace_type="query")
    trace.metadata.update(
        {
            "query": query[:200],
            "top_k": top_k,
            "collection": components.collection,
            "source": "cli",
        }
    )

    # Step 2: trace collector 允许构造失败（磁盘/权限），此时只跳过落盘，不影响查询。
    collector: TraceCollector | None
    try:
        collector = TraceCollector()
    except OSError as exc:  # pragma: no cover - 磁盘/权限问题
        get_logger("modular-rag.cli.query").warning("无法初始化 TraceCollector：%s", exc)
        collector = None

    try:
        # Step 3: 执行混合检索。return_details=True 才能拿到两路原始结果与失败信息，
        # 这是 --verbose 的全部信息来源；非 verbose 也不会因此多拷贝数据。
        search_started = time.perf_counter()
        if components.multi_search is not None:
            # 多查询路径：变体扩展 + 跨变体融合，返回裸列表（无两路详情）。
            fused_results = list(
                components.multi_search.search(query, top_k=top_k, trace=trace)
            )
            detail = None
        else:
            raw_result = components.hybrid_search.search(
                query,
                top_k=top_k,
                trace=trace,
                return_details=True,
            )

            # Step 4: 兼容"返回裸 list"的实现差异，统一取出结果与详情对象。
            if isinstance(raw_result, HybridSearchResult):
                detail: HybridSearchResult | None = raw_result
                fused_results = list(raw_result.results)
            else:
                detail = None
                fused_results = list(raw_result)
        # 两种路径共用同一段计时：多查询与单查询的耗时对比才有意义。
        search_elapsed_ms = (time.perf_counter() - search_started) * 1000.0

        # Step 5: 打印预处理与三段中间结果（只有 verbose 才做，普通模式保持一行结论）。
        if verbose:
            _print_verbose_detail(detail, fused_results)
        # Step 6: 单路失败属于"降级可用"，必须在普通模式下也提示，否则用户会误判召回质量。
        elif detail is not None and detail.used_fallback:
            print(
                "[WARN] 检索已降级为单路（dense_error="
                f"{detail.dense_error}, sparse_error={detail.sparse_error}）"
            )

        # Step 7: 可选精排。先取融合候选再精排到 top_k，是精排收益最大的用法。
        final_results = fused_results
        if enable_rerank and components.reranker.is_enabled and fused_results:
            rerank_started = time.perf_counter()
            rerank_result = components.reranker.rerank(
                query, fused_results, top_k=top_k, trace=trace
            )
            rerank_elapsed_ms = (time.perf_counter() - rerank_started) * 1000.0
            # Step 8: 精排降级不能静默——用户以为看到的是精排结果，实际是原序。
            if rerank_result.used_fallback:
                print(f"[WARN] 精排失败，已回退原序：{rerank_result.fallback_reason}")
            elif verbose:
                print(
                    f"[INFO] 精排完成：type={rerank_result.reranker_type} "
                    f"耗时={rerank_elapsed_ms:.1f} ms"
                )
            final_results = list(rerank_result.results)
            # Step 9: 精排结果单独打印，便于与 FUSION 段逐条对比"谁被提上来了"。
            if verbose:
                _print_results(final_results, "RERANK")
        elif enable_rerank and verbose:
            print("[INFO] 精排未启用（settings.rerank.enabled=false 或 provider=none）")

        # Step 10: 最终结果打印（规格 13.1 的顺序：三段中间结果 → 精排 → 最终结果）。
        _print_results(final_results, "FINAL")
        print(f"\n检索耗时 {search_elapsed_ms:.1f} ms，返回 {len(final_results)} 条。")

        # Step 11: 空结果给出可操作的下一步提示，而不是只显示 "(无结果)"。
        if not final_results:
            print(
                "[INFO] 未检索到任何内容：请先运行 ingest.py 摄取数据"
                f"（当前 collection='{components.collection}'）。"
            )

        # Step 12: 写最终结果快照，Dashboard 的 Query Traces 直接渲染这个字段。
        trace.metadata["final_results"] = _snapshot_results(final_results)
        trace.metadata["result_count"] = len(final_results)
        trace.metadata["empty"] = not final_results
        return final_results
    except Exception as exc:  # noqa: BLE001 - 记录失败上下文后原样上抛，交给 main 映射退出码
        trace.metadata["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # Step 13: 无论成功失败都落 trace；collect 内部已吞掉写盘异常。
        if collector is not None:
            collector.collect(trace)


def _print_verbose_detail(
    detail: HybridSearchResult | None,
    fused_results: Sequence[RetrievalResult],
) -> None:
    """打印 ``--verbose`` 的预处理与三段中间结果。

    Args:
        detail: HybridSearch 的详情对象；为 None 表示实现只返回了裸列表。
        fused_results: 融合后的结果（即 FUSION 段要展示的内容）。

    Returns:
        None（只写 stdout）。

    Raises:
        无。``detail`` 为 None 时降级为只打印 FUSION 段。

    Note:
        拆成独立函数是为了让 ``_run_query`` 的主干保持"检索 → 精排 → 打印"的线性可读性；
        这段输出只在人工排查时使用，不应影响任何控制流。
    """
    # Step 1: 预处理结果——关键词为空或 filters 解析错时，这里第一个暴露。
    if detail is None:
        print("\n[INFO] 当前 HybridSearch 未返回详情（return_details 未生效），仅展示融合结果。")
        _print_results(fused_results, "FUSION")
        return

    processed = detail.processed_query
    print("\n[PROCESSED QUERY]")
    print(f"  original : {processed.original_query}")
    print(f"  keywords : {', '.join(processed.keywords) if processed.keywords else '(空)'}")
    print(f"  filters  : {processed.filters if processed.filters else '(空)'}")

    # Step 2: 两路错误与降级标记——这是判断"结果少"到底是数据少还是链路坏的关键。
    if detail.dense_error:
        print(f"  [WARN] 稠密路失败：{detail.dense_error}")
    if detail.sparse_error:
        print(f"  [WARN] 稀疏路失败：{detail.sparse_error}")
    if detail.used_fallback:
        print("  [WARN] 检索发生降级：仅单路结果参与融合。")

    # Step 3: 三段结果按 6.3 的阶段顺序打印，方便与 trace 里的阶段名一一对照。
    _print_results(detail.dense_results, "DENSE")
    _print_results(detail.sparse_results, "SPARSE")
    _print_results(fused_results, "FUSION")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主流程：解析参数 → 加载配置 → 装配组件 → 查询 → 映射退出码。

    Args:
        argv: 参数列表；None 表示取 ``sys.argv[1:]``。

    Returns:
        进程退出码：``0`` 查询完成（含 0 条结果）；``1`` 检索过程抛错（两路全失败等）；
        ``2`` 配置/参数/组件装配失败（用户需要改配置或换参数）。

    Raises:
        无。所有异常都被翻译成 stderr 提示 + 退出码，避免把 traceback 甩给最终用户。

    Note:
        退出码语义与 ingest.py 对齐：2 永远是"输入/配置不对"，1 是"跑起来了但失败"，0 是
        "跑完了（有没有结果都算跑完）"。CI 里可以用 ``|| echo failed`` 区分这两类问题。
    """
    args = _parse_args(argv)
    if args.no_proxy:
        os.environ[DISABLE_PROXY_ENV] = "1"
    disable_proxy_for_process()
    level = "DEBUG" if args.verbose else "INFO"
    log_path = configure_cli_logging("query", level=level)
    log = get_logger("modular-rag.cli.query", level)
    print(f"[INFO] 运行日志：{log_path}")
    log.info("network | %s", proxy_policy_summary())

    # Step 1: 参数预检——top_k 非正会在 HybridSearch 里抛 ValueError，提前拒绝更友好。
    if args.top_k < 1:
        print(f"[ERROR] --top-k 必须是正整数，收到 {args.top_k}", file=sys.stderr)
        return 2

    # Step 2: 集合名归一化：空串回退默认值，避免拼出 "data/db/bm25/" 这种畸形路径。
    collection = (args.collection or DEFAULT_COLLECTION).strip() or DEFAULT_COLLECTION

    # Step 3: 打印本次查询的上下文，出问题时用户能直接复制命令复现。
    print(f"查询：{args.query}")
    print(f"collection={collection} top_k={args.top_k} rerank={not args.no_rerank}")

    # Step 4: 加载配置。配置错就没必要继续装配组件。
    try:
        settings: Settings = load_settings(args.config)
    except (SettingsError, OSError) as exc:
        print(f"[ERROR] 配置加载失败：{exc}", file=sys.stderr)
        return 2

    # Step 5: 装配组件。这里失败属于"环境/配置不可用"，退出码 2。
    try:
        components = _build_components(settings, collection)
    except Exception as exc:  # noqa: BLE001 - 装配失败统一转成可操作错误
        print(f"[ERROR] 检索组件装配失败：{exc}", file=sys.stderr)
        return 2

    # Step 6: verbose 先交代降级状态与精排可用性，避免用户误读后面的结果。
    if args.verbose:
        print(
            f"[INFO] 组件就绪：dense={components.dense_enabled} "
            f"reranker={components.reranker.reranker_type} "
            f"rerank_enabled={components.reranker.is_enabled}"
        )
        if components.dense_error:
            print(f"[WARN] 稠密路已降级：{components.dense_error}")

    # Step 7: 执行查询。ValueError 视为参数问题（2），其余运行期异常按"查询失败"（1）。
    try:
        _run_query(
            components,
            query=args.query,
            top_k=args.top_k,
            enable_rerank=not args.no_rerank,
            verbose=args.verbose,
        )
    except ValueError as exc:
        print(f"[ERROR] 查询参数非法：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - 运行期失败（两路全崩等）
        log.exception("Query failed")
        print(f"[ERROR] 查询失败：{exc}", file=sys.stderr)
        return 1

    # Step 8: 查询完成即成功——"0 条结果"是数据状态，不是命令失败。
    return 0


if __name__ == "__main__":
    # 用 SystemExit 携带退出码，便于 shell 与 CI 判定查询是否成功执行。
    raise SystemExit(main())
