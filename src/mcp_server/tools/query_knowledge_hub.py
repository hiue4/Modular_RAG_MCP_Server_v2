"""工具 1：``query_knowledge_hub``——混合检索（Dense + BM25 → RRF → Rerank）主入口。

为什么存在这个模块
------------------
这是 MCP 客户端最常调用的工具：把一句自然语言查询变成"带引用的 Markdown 答案块"。
它自己不实现任何检索算法，而是**组装** core 层组件（HybridSearch / CoreReranker /
ResponseBuilder）并把整条链路串起来：

    query ──> QueryProcessor ──> Dense + Sparse 双路召回 ──> RRF 融合
          ──> CoreReranker（可选精排）──> ResponseBuilder（Markdown + 引用 + 图片）

它在整条流水线中的位置见规格 1.4 的架构图：MCP 协议层（server/protocol_handler）之下、
core 查询引擎之上，是"业务编排"层，因此这里**只允许出现编排逻辑、缓存策略与埋点**，
任何检索算法细节都必须留在 core 层，否则 Dashboard / CLI（scripts/query.py）就会与
MCP 路径行为分叉。

设计原则：
- **全部阻塞 I/O 丢线程池**：Chroma 查询、BM25 磁盘 load、图片 base64 读取都是阻塞调用；
  在 asyncio 事件循环线程里直接做会卡住 stdio 传输，客户端表现为"工具调用超时"。
- **三层缓存**（见 ``_ensure_initialized`` 的完整注释）：无状态组件全缓存、集合相关组件
  换集合才重建、BM25 索引每次查询自动刷新。
- **优雅降级**：重排失败退回原序、检索降级由 HybridSearch 内部标记；工具层的职责是
  把降级信息写进 trace 与日志，绝不因为"锦上添花"的组件失败而让整个查询失败。
- **成功/失败都留痕**：无论检索成功还是抛异常，trace 都会落盘（失败链路恰恰是最需要
  Dashboard 展示的）。

注意事项：
- 本模块**顶层只 import 轻量依赖**（stdlib + settings/trace/mcp types）。core/response 与
  libs 的实现模块全部在函数内延迟导入：① 让 MCP 进程启动不被重依赖拖慢；② 并行开发期
  某个模块暂时缺失时，工具调用会走 ``_build_error_response`` 而不是让整个 Server 起不来。
- 工具返回的 ``MCPToolResponse`` 里，``metadata["error"]`` 是"本次调用失败"的唯一标记，
  handler 靠它决定 ``CallToolResult.isError``；错误响应必须带这个键。
- stdout 是 MCP 协议专线：本模块所有日志都走 ``get_logger``（stderr）。
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from mcp import types

from src.core.settings import Settings, load_settings
from src.core.trace.trace_collector import TraceCollector
from src.core.trace.trace_context import TraceContext
from src.core.types import RetrievalResult
from src.observability.logger import get_logger

if TYPE_CHECKING:  # 仅类型检查期导入：避免与 protocol_handler / response 层形成运行期循环
    from src.core.response.response_builder import MCPToolResponse
    from src.mcp_server.protocol_handler import ProtocolHandler

logger = get_logger("modular-rag.mcp.tools.query")

# ---------------------------------------------------------------------------
# 工具元信息：TOOL_DESCRIPTION 会被直接塞进 LLM 的上下文，是"模型是否调用本工具"的唯一依据
# ---------------------------------------------------------------------------
TOOL_NAME = "query_knowledge_hub"

TOOL_DESCRIPTION = (
    "Search the knowledge hub with hybrid retrieval (dense embeddings + BM25 keyword matching, "
    "fused with RRF and optionally reranked). Use this for any question that should be answered "
    "from the ingested documents. Returns Markdown search results with numbered citations, "
    "relevance scores, source paths and page numbers; relevant images are returned as image "
    "content blocks. Prefer a natural-language query; use `collection` to narrow the search to "
    "one knowledge base."
)

# JSON Schema：MCP SDK 会用它校验入参，客户端也用它生成参数表单。
TOOL_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Natural-language search query (Chinese or English).",
        },
        "top_k": {
            "type": "integer",
            "description": "Maximum number of results to return (1-20).",
            "default": 5,
            "minimum": 1,
            "maximum": 20,
        },
        "collection": {
            "type": "string",
            "description": (
                "Target collection name. Omit to use the tool default ('default'); "
                "pass the collection you ingested documents into (e.g. 'knowledge_hub')."
            ),
        },
    },
    "required": ["query"],
}

# 冷启动阈值（毫秒）：初始化耗时超过它就在 trace 里标记 cold_start=True。
# 500ms 是经验值——一次正常的缓存命中初始化（只做几个属性检查）远低于 10ms，
# 而首次建 Chroma 连接 / 加载 reranker 权重通常在数百毫秒到数秒量级。
_COLD_START_THRESHOLD_MS = 500.0

# 写进 trace metadata 的错误文本上限：异常信息可能包含超长响应体，截断后才适合落 JSONL。
_ERROR_TEXT_MAX_LENGTH = 500


@dataclass
class QueryKnowledgeHubConfig:
    """``query_knowledge_hub`` 工具的行为参数（与 settings.yaml 无关的工具级开关）。

    Attributes:
        default_top_k: 客户端未传 ``top_k`` 时的默认返回条数。
        max_top_k: 返回条数硬上限。客户端传 100 也只会拿到 20 条——多出来的结果只会
            撑爆 LLM 的上下文窗口，而不会提升回答质量。
        default_collection: 客户端未传 ``collection`` 时使用的集合名。
            **注意**：这是工具契约里的缺省值（规格 10.4），与 ``settings.vector_store.
            collection_name`` 是两回事；生产部署通常应让客户端显式传集合名，
            或者在这里注入 ``QueryKnowledgeHubConfig(default_collection="knowledge_hub")``。
        enable_rerank: 工具级重排开关。它只决定"要不要尝试精排"；是否真有可用的 reranker
            还取决于 ``settings.rerank.enabled`` 与 provider（见 ``_apply_rerank``）。

    Example:
        >>> config = QueryKnowledgeHubConfig(default_top_k=10, default_collection="papers")
        >>> config.max_top_k
        20
    """

    default_top_k: int = 5
    max_top_k: int = 20
    default_collection: str = "default"
    enable_rerank: bool = True


class QueryKnowledgeHubTool:
    """主检索工具：组装混合检索链路、维护组件缓存、产出带引用的 Markdown 响应。

    职责：
        1. 参数校验与归一化（空 query 直接 ValueError、top_k 夹紧到 [1, max_top_k]）；
        2. 按集合维护查询组件缓存（见 ``_ensure_initialized`` 的三层策略）；
        3. 串联 HybridSearch → CoreReranker → ResponseBuilder；
        4. 全程埋点，并把成功/失败都写进 ``logs/traces.jsonl``。

    设计原则：
        - **缓存而不是每次重建**：Embedding 客户端持有连接池，CrossEncoder 可能占几百 MB
          显存；每次查询重建会让单次延迟从几十毫秒涨到数秒。
        - **线程安全**：``asyncio.to_thread`` 会让多个请求在不同线程里同时触发初始化，
          因此初始化路径加锁（``_init_lock``），避免重复建 Chroma client（Rust 绑定在
          同进程重复打开同一 persist 目录会报错）。
        - **失败可解释**：所有异常最终变成 "## 查询失败" 的 Markdown + 排查建议，
          而不是让 MCP 客户端只看到 "Internal server error"。

    Attributes:
        _settings: 配置对象；构造时可传 None，首次初始化时用 ``load_settings()`` 补齐。
        _config: 工具行为参数（默认返回条数、上限、默认集合、是否重排）。
        _embedding_client: 第一层缓存——无状态重量级客户端，全生命周期复用。
        _reranker: 第一层缓存——CoreReranker（内部按 settings 路由到 None/CrossEncoder/LLM）。
        _response_builder: 第一层缓存——无状态，只做 Markdown 与图片组装。
        _vector_store: 第二层缓存——绑定具体集合，集合变化时必须重建。
        _dense_retriever: 第二层缓存——持有 vector_store 与 embedding_client 引用。
        _sparse_retriever: 第二层缓存——持有 bm25_indexer（每次查询自行 load 磁盘索引）。
        _hybrid_search: 第二层缓存——融合两路召回的编排器。
        _current_collection: 上述第二层缓存当前对应的集合名；None 表示尚未初始化。
        _init_lock: 初始化互斥锁（``threading.Lock``，因为初始化跑在线程池里）。

    Example:
        >>> tool = QueryKnowledgeHubTool()  # doctest: +SKIP
        >>> response = asyncio.run(tool.execute("RAG 的召回率怎么提升", top_k=3))  # doctest: +SKIP
        >>> response.metadata["result_count"]  # doctest: +SKIP
        3

    Note:
        构造本类**不做任何 I/O**：不读配置（settings 可注入）、不建连接、不加载模型。
        所有重量级动作都推迟到第一次 ``execute``，这样 ``create_mcp_server`` 能瞬间返回，
        客户端也不会因为"工具初始化"而超时。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        config: QueryKnowledgeHubConfig | None = None,
    ) -> None:
        """构造工具实例（无 I/O，只登记配置与空缓存）。

        Args:
            settings: 可选配置对象。None 表示首次初始化时调用 ``load_settings()``
                ——MCP 进程里 main 已经校验过配置，这里再加载只是为了让工具能独立使用
                （例如测试或 Dashboard）。
            config: 工具行为参数；None 表示使用 :class:`QueryKnowledgeHubConfig` 的默认值。

        Returns:
            None。

        Raises:
            无。构造期不读磁盘、不校验配置（配置错误会在首次 ``execute`` 时以
            "## 查询失败" 的形式暴露，避免 Server 启动即崩）。

        Note:
            这里不把 ``settings`` 转成默认实例：如果传入 None 就立刻 ``load_settings()``，
            ``create_mcp_server`` 就会变成一个重操作，任何一次 import 测试都会读盘。
        """
        # Step 1: 保存注入的依赖（可以是 None，初始化时再补齐）。
        self._settings: Settings | None = settings
        self._config: QueryKnowledgeHubConfig = config or QueryKnowledgeHubConfig()

        # Step 2: 第一层缓存（全缓存、无状态）。
        self._embedding_client: Any | None = None
        self._reranker: Any | None = None
        self._response_builder: Any | None = None

        # Step 3: 第二层缓存（集合相关，换集合才重建）。
        self._vector_store: Any | None = None
        self._dense_retriever: Any | None = None
        self._sparse_retriever: Any | None = None
        self._hybrid_search: Any | None = None
        self._current_collection: str | None = None

        # Step 4: 初始化锁——to_thread 让多个并发请求可能同时进入 _ensure_initialized。
        self._init_lock = threading.Lock()

    # ------------------------------------------------------------------
    # 只读属性：供测试与调试观察缓存状态（不提供 setter，避免外部破坏缓存一致性）
    # ------------------------------------------------------------------

    @property
    def config(self) -> QueryKnowledgeHubConfig:
        """工具行为参数（只读引用）。

        Args:
            无（property 无参数）。

        Returns:
            构造时使用的 :class:`QueryKnowledgeHubConfig` 实例。

        Raises:
            无。
        """
        return self._config

    @property
    def current_collection(self) -> str | None:
        """第二层缓存当前绑定的集合名。

        Args:
            无（property 无参数）。

        Returns:
            集合名；尚未初始化过时为 None。

        Raises:
            无。

        Note:
            仅用于观测/测试：集合名与缓存不一致意味着有人绕过 ``_ensure_initialized``
            直接改了下层组件，属于编程错误。
        """
        return self._current_collection

    @property
    def is_initialized(self) -> bool:
        """查询组件是否已就绪（第一层 + 第二层都已构建）。

        Args:
            无（property 无参数）。

        Returns:
            True 表示 ``_hybrid_search`` 可用。

        Raises:
            无。
        """
        return self._hybrid_search is not None

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------

    async def execute(
        self,
        query: str,
        top_k: int | None = None,
        collection: str | None = None,
    ) -> MCPToolResponse:
        """执行一次知识库检索，返回可直接转成 MCP 内容块的响应对象。

        Args:
            query: 用户查询（自然语言，中英文均可）。空白字符串属参数错误。
            top_k: 期望返回条数；None 表示用 ``config.default_top_k``。超过
                ``config.max_top_k`` 会被夹紧（不报错：客户端传大数字是常见行为，
                静默夹紧比让模型看到一整页结果更友好）。
            collection: 目标集合名；None 表示 ``config.default_collection``。

        Returns:
            ``MCPToolResponse``：``content`` 为 Markdown（含 ``[1][2]`` 引用标记），
            ``citations`` 为引用列表，``metadata`` 至少含 query/top_k/collection/
            result_count；失败时 ``metadata["error"]`` 非空、``is_empty=True``。

        Raises:
            ValueError: ``query`` 不是字符串或全为空白时（参数错误应由协议层回给客户端，
                而不是伪装成"没找到结果"）。

        Note:
            本方法只在**参数错误**时抛 ``ValueError``；检索/重排/渲染阶段的任何异常都被
            翻译成错误响应（见 Step 8）。这样"配置坏了一半"的部署仍然能连上，
            只是每次查询会返回带排查建议的失败说明。
        """
        # Step 1: 参数校验与归一化——空查询没有检索价值，且会污染 trace 统计。
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        # top_k 夹紧到 [1, max_top_k]：None → 默认值；0/负数 → 1；过大 → 上限。
        requested_top_k = top_k if top_k is not None else self._config.default_top_k
        effective_top_k = max(1, min(int(requested_top_k), self._config.max_top_k))
        # 集合名同样兜底：客户端偶尔会传空串（表单未填），空集合名在 Chroma 侧会报错。
        effective_collection = (collection or self._config.default_collection).strip()
        if not effective_collection:
            effective_collection = self._config.default_collection

        # Step 2: 建 trace 并写入 Dashboard 需要的元信息（query 截断到 200 字符防超长行）。
        trace = TraceContext(trace_type="query")
        trace.metadata.update(
            {
                "query": query[:200],
                "top_k": effective_top_k,
                "collection": effective_collection,
                "source": "mcp",
            }
        )

        try:
            # Step 3: 组件初始化丢线程池。首次可能建 Chroma 连接、加载 reranker 权重，
            # 在主线程（事件循环）里做会直接卡死 stdio 传输，客户端会表现为调用超时。
            init_started = time.monotonic()
            await asyncio.to_thread(self._ensure_initialized, effective_collection)
            init_elapsed_ms = (time.monotonic() - init_started) * 1000.0
            # 按规格 6.3：initialization 阶段必含 collection 与 cold_start（>500ms 视为冷启动）。
            trace.record_stage(
                "initialization",
                {
                    "method": "mcp_tool",
                    "collection": effective_collection,
                    "cold_start": init_elapsed_ms > _COLD_START_THRESHOLD_MS,
                },
                init_elapsed_ms,
            )

            # Step 4: 执行混合检索。query_processing / dense / sparse / fusion 四个阶段的
            # 埋点由 HybridSearch.search 内部按 6.3 契约完成，这里不再重复埋（重复会让
            # Dashboard 的时间线出现两份同名阶段）。
            search_started = time.monotonic()
            results = await asyncio.to_thread(
                self._perform_search, query, effective_top_k, trace
            )
            search_elapsed_ms = (time.monotonic() - search_started) * 1000.0
            logger.info(
                "Hybrid search finished: query=%r collection=%s candidates=%d elapsed=%.1fms",
                query[:60],
                effective_collection,
                len(results),
                search_elapsed_ms,
            )

            # Step 5: 可选精排。仅当"工具开关打开 + reranker 实际可用"时才执行；
            # 失败由 _apply_rerank 内部降级为原序，不影响后续渲染。
            final_results = results
            if self._config.enable_rerank and results:
                final_results = await asyncio.to_thread(
                    self._apply_rerank, query, results, effective_top_k, trace
                )

            # Step 6: 渲染响应。ResponseBuilder 会读图片文件做 base64（阻塞 I/O），
            # 因此同样丢线程池——图片多的集合上这一步可能耗时几十毫秒。
            response = await asyncio.to_thread(
                self._get_response_builder().build,
                final_results,
                query,
                effective_collection,
            )

            # Step 7: 写入最终结果快照（Dashboard 的"最终结果"表直接读这个字段）并落盘 trace。
            trace.metadata["final_results"] = _snapshot_results(final_results)
            trace.metadata["result_count"] = len(final_results)
            trace.metadata["empty"] = bool(getattr(response, "is_empty", not final_results))
            if not final_results:
                # 空结果不是错误：提示用户先去摄取数据，比抛异常更有指导性。
                logger.info(
                    "No results for query=%r in collection=%s "
                    "(check whether documents were ingested)",
                    query[:60],
                    effective_collection,
                )
            return cast("MCPToolResponse", response)

        except Exception as exc:  # noqa: BLE001 - 工具边界必须兜住一切，不能让会话断掉
            # Step 8: 任何阶段的失败都翻译成带排查建议的 Markdown 响应（isError 由 handler 判定）。
            logger.exception("query_knowledge_hub failed: %s", exc)
            trace.metadata["error"] = f"{type(exc).__name__}: {exc}"[:_ERROR_TEXT_MAX_LENGTH]
            return self._build_error_response(query, effective_collection, exc)

        finally:
            # Step 9: 成功与失败都要落 trace——失败链路恰恰是最需要 Dashboard 暴露的。
            # collect 内部已吞掉磁盘异常，但 TraceCollector 的**构造**会 mkdir，
            # 因此这里再包一层，确保日志盘不可写时也不会把成功的查询变成异常。
            try:
                trace.finish()
                TraceCollector().collect(trace)
            except OSError as trace_exc:  # pragma: no cover - 磁盘权限/满盘时的防御
                logger.warning("Failed to persist query trace: %s", trace_exc)

    # ------------------------------------------------------------------
    # 初始化与三层缓存
    # ------------------------------------------------------------------

    def _ensure_initialized(self, collection: str) -> None:
        """按需构建查询组件（三层缓存策略，线程安全）。

        Args:
            collection: 目标集合名。与 ``_current_collection`` 不同时会触发第二层重建。

        Returns:
            None。

        Raises:
            SettingsError: 配置缺失/非法且构造时未注入 settings 时（由 ``load_settings`` 抛）。
            RuntimeError: 各工厂在 provider 配置缺失或实例化失败时包装抛出的错误。
            ImportError: 某个 query_engine / libs 模块缺失时（并行开发期可能发生）。

        Note:
            **三层缓存策略（改这段之前请先读完）**

            ① **全缓存（无状态，永不过期）**：``embedding_client``、``reranker``、
               ``response_builder``。它们不绑定集合，且构建成本极高——Embedding 客户端
               持有 HTTP 连接池与模型元信息（重建 = 重新握手 + 重新读维度表）；
               CrossEncoder reranker 可能要加载几百 MB 权重（重建 = 数秒 + 显存抖动）。
               集合切换、进程内多次查询都复用同一份。

            ② **换集合才重建**：``vector_store``、``dense_retriever``、``sparse_retriever``、
               ``hybrid_search``。它们都以集合名为参数构造，集合一变语义就完全不同。
               注意 ChromaDB 的 PersistentClient 底层是 SQLite：**跨进程提交对本进程可见**
               （Dashboard 摄取新文档后，MCP Server 不必重启就能查到），所以"重建"只发生
               在集合名变化时，而不是每次查询——每次查询都重建 client 会踩到 Chroma 的
               "同路径多 client" Rust 绑定错误（见规格 8.5 的并发防护说明）。

            ③ **每次查询自动刷新**：BM25 索引。``SparseRetriever`` 每次 ``retrieve`` 都会让
               ``BM25Indexer`` 从磁盘重新 ``load`` 索引文件，因此这里**刻意不缓存索引内容**，
               只缓存持有 ``index_dir`` 的 retriever 实例。效果是：Dashboard 刚摄取完，
               下一次查询的 BM25 召回立刻包含新文档，无需重启 Server。

            加锁的必要性：``asyncio.to_thread`` 会把多个请求的初始化并发地丢到不同线程，
            两个线程同时走到 ``VectorStoreFactory.create`` 就会对同一 persist 目录建两个
            PersistentClient（Chroma 会报 Rust 绑定已销毁）。锁把它们串成一次初始化。
        """
        with self._init_lock:
            # Step 1: settings 缺省构建路径——构造时传 None 的部署在这里补齐（只加载一次）。
            if self._settings is None:
                self._settings = load_settings()

            # Step 2: 第一层缓存——无状态组件，全生命周期只建一次。
            if self._embedding_client is None:
                # 延迟导入：libs 的实现模块会拖入 openai/httpx 等重依赖，不该在 import 期加载。
                from src.libs.embedding import EmbeddingFactory

                self._embedding_client = EmbeddingFactory.create(self._settings)
                logger.info("Embedding client initialized (layer-1 cache)")

            if self._reranker is None:
                from src.core.query_engine.reranker import create_core_reranker

                # 工厂按 settings.rerank.provider 路由（none/cross_encoder/llm），
                # 是否真正启用由 reranker.is_enabled 决定，见 _apply_rerank。
                self._reranker = create_core_reranker(self._settings)
                logger.info(
                    "Reranker initialized (layer-1 cache): type=%s enabled=%s",
                    getattr(self._reranker, "reranker_type", "unknown"),
                    getattr(self._reranker, "is_enabled", False),
                )

            if self._response_builder is None:
                from src.core.response.response_builder import ResponseBuilder

                # 参数留默认（最多展示 5 条、snippet 300 字符、开多模态）：这些是"给人看"
                # 的渲染参数，与 top_k 的召回语义无关，改它们不该影响检索行为。
                self._response_builder = ResponseBuilder()
                logger.info("Response builder initialized (layer-1 cache)")

            # Step 3: 第二层缓存——集合相关组件，只有集合变化（或尚未初始化）时才重建。
            if self._hybrid_search is None or collection != self._current_collection:
                self._rebuild_collection_components(collection)

    def _rebuild_collection_components(self, collection: str) -> None:
        """重建与集合绑定的四件套（vector_store / dense / sparse / hybrid）。

        Args:
            collection: 目标集合名。

        Returns:
            None。

        Raises:
            RuntimeError: 工厂在配置缺失或 provider 实例化失败时抛出的错误（原样上抛，
                由 ``execute`` 转成错误响应）。
            ImportError: 相关实现模块缺失时。

        Note:
            调用方必须持有 ``_init_lock``（``_ensure_initialized`` 内部调用），
            否则并发重建会创建重复的 Chroma client。
            BM25 的 ``index_dir`` 按 ``data/db/bm25/{collection}`` 组织——与摄取侧
            （规格 9.2 Step 11）写入路径**必须完全一致**，否则稀疏召回永远为空。
        """
        # Step 0: 配置必须已加载（_ensure_initialized 负责），否则工厂无法路由实现。
        settings = self._settings
        if settings is None:  # pragma: no cover - 由 _ensure_initialized 保证
            raise RuntimeError("Settings not loaded before rebuilding collection components")

        # Step 1: 向量库——按集合名构造（ChromaStore 内部对同路径 client 做了进程级缓存）。
        from src.core.query_engine.dense_retriever import create_dense_retriever
        from src.core.query_engine.hybrid_search import create_hybrid_search
        from src.core.query_engine.sparse_retriever import create_sparse_retriever
        from src.core.settings import resolve_path
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        from src.libs.vector_store import VectorStoreFactory

        self._vector_store = VectorStoreFactory.create(
            settings, collection_name=collection
        )

        # Step 2: 稠密检索器——复用第一层缓存里的 embedding 客户端（不重复建连接）。
        self._dense_retriever = create_dense_retriever(
            settings,
            embedding_client=self._embedding_client,
            vector_store=self._vector_store,
        )

        # Step 3: 稀疏检索器——BM25 索引目录与摄取侧对齐到 `data/db/bm25/{collection}`。
        # 相对路径必须经 resolve_path，保证从任意 CWD 启动都指向同一份索引文件。
        bm25_index_dir = resolve_path(f"data/db/bm25/{collection}")
        sparse_retriever = create_sparse_retriever(
            settings,
            bm25_indexer=BM25Indexer(index_dir=bm25_index_dir),
            vector_store=self._vector_store,
            index_dir=str(bm25_index_dir),
            # 关键：default_collection 必须与索引目录里的集合名一致，否则 SparseRetriever
            # 会去 load `default_bm25.json`（不存在）→ 稀疏路静默为空，非 default 集合
            # 的 BM25 召回全部丢失。
            default_collection=collection,
        )
        self._sparse_retriever = sparse_retriever

        # Step 4: 混合检索编排器——query_processor / fusion 交给工厂按 settings 建默认实现，
        # 工具层不重复装配（scripts/query.py 的 _build_components 也走同一套工厂）。
        self._hybrid_search = create_hybrid_search(
            self._settings,
            dense_retriever=self._dense_retriever,
            sparse_retriever=self._sparse_retriever,
        )

        # Step 5: 更新"当前集合"标记——它是第二层缓存是否有效的唯一判据。
        self._current_collection = collection
        logger.info("Collection bound: %s (layer-2 cache rebuilt)", collection)

    # ------------------------------------------------------------------
    # 检索与重排
    # ------------------------------------------------------------------

    def _perform_search(self, query: str, top_k: int, trace: TraceContext) -> list[RetrievalResult]:
        """调用 HybridSearch 执行双路召回 + RRF 融合（阻塞，须在线程池里跑）。

        Args:
            query: 原始查询串。
            top_k: 期望返回条数（此处是"最终要几条"）。
            trace: 当前请求的 TraceContext，透传给 HybridSearch 内部埋点。

        Returns:
            ``RetrievalResult`` 列表，按融合分降序；无命中时为空列表。

        Raises:
            RuntimeError: 两路检索全部失败时（由 HybridSearch 抛出）。
            AssertionError: 未初始化就调用（编程错误；正常路径由 ``_ensure_initialized``
                保证）。

        Note:
            **为重排预留更大候选池**：开启重排时按 ``top_k * 2`` 召回。原因是重排模型的
            价值恰恰在于"把原本排在第 8 位的正确答案提到第 1 位"——如果只召回 5 条再重排，
            候选池太小，重排退化成了"重新排序已知的 5 条"，收益接近于零。
        """
        # Step 1: 防御性检查——这里是线程池入口，出错信息必须能指明"没初始化"。
        if self._hybrid_search is None:  # pragma: no cover - 由 _ensure_initialized 保证
            raise AssertionError("_perform_search called before _ensure_initialized()")

        # Step 2: 计算候选池大小：开启重排时翻倍，为重排留出"捞回被融合排名埋没的结果"的空间。
        initial_top_k = top_k * 2 if self._config.enable_rerank else top_k

        # Step 3: 执行混合检索。filters 传 None：集合维度已由 vector_store 绑定，
        # 额外的 metadata 过滤属于客户端语法（QueryProcessor 会解析 `key:value`）。
        # Step 3 补充：必须显式 return_details=True——HybridSearch.search 默认返回裸
        # list，只有 return_details=True 才返回 HybridSearchResult（带两路原始结果与
        # 降级标记），而本工具下面要用到 used_fallback/dense_error 做降级可见性告警。
        hybrid_result = self._hybrid_search.search(
            query,
            top_k=initial_top_k,
            trace=trace,
            return_details=True,
        )

        # Step 4: 取结果列表。正常情况下是 HybridSearchResult.results；同时兼容
        # "只返回裸列表"的实现，避免容器类型变化让工具整体返回空结果。
        if isinstance(hybrid_result, list):
            results = list(hybrid_result)
        else:
            results = list(getattr(hybrid_result, "results", []) or [])

        # Step 5: 降级可见性——任一路检索失败时 HybridSearch 会置 used_fallback，
        # 这里打 warning（stderr），让运维在日志里就能看出"检索质量下降的原因"。
        if getattr(hybrid_result, "used_fallback", False):
            logger.warning(
                "Hybrid search degraded to fallback (dense_error=%s, sparse_error=%s)",
                getattr(hybrid_result, "dense_error", None),
                getattr(hybrid_result, "sparse_error", None),
            )

        return results

    def _apply_rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int,
        trace: TraceContext,
    ) -> list[RetrievalResult]:
        """对候选结果做精排（阻塞，须在线程池里跑），失败时降级为原序。

        Args:
            query: 原始查询串（重排模型需要 query-passage 对）。
            results: 融合后的候选结果（通常是 top_k * 2 条）。
            top_k: 精排后要保留的条数。
            trace: 当前请求的 TraceContext，透传给 CoreReranker 埋点。

        Returns:
            精排后的 ``RetrievalResult`` 列表（最多 ``top_k`` 条）；降级时是原序前
            ``top_k`` 条。

        Raises:
            无。**本方法刻意不抛异常**：精排是"锦上添花"的一步，它失败不应该让用户
            连基础检索结果都拿不到。

        Note:
            - ``reranker.is_enabled`` 是配置级开关（provider=none 时为 False）；
              ``config.enable_rerank`` 是工具级开关。两者都开才会真正调用模型。
            - CoreReranker 内部已有一次降级（后端抛错 → 原序 + used_fallback），
              这里再兜一层是为了覆盖"reranker 对象本身不可用/接口不符"的极端情况。
        """
        # Step 1: 配置级开关关闭（provider=none / rerank.enabled=false）时直接原序截断。
        reranker = self._reranker
        if reranker is None or not bool(getattr(reranker, "is_enabled", False)):
            logger.debug("Rerank skipped: reranker is not enabled by settings")
            return results[:top_k]

        # Step 2: 调精排。成功时 CoreReranker 已在内部完成 trace 埋点与 top_k 截断。
        try:
            rerank_result = reranker.rerank(query, results, top_k=top_k, trace=trace)
            reranked = list(getattr(rerank_result, "results", []) or [])
            if getattr(rerank_result, "used_fallback", False):
                logger.warning(
                    "Rerank fell back to original order: %s",
                    getattr(rerank_result, "fallback_reason", "unknown"),
                )
            return reranked
        except Exception as exc:  # noqa: BLE001 - 精排失败必须降级而不是让查询失败
            logger.warning("Rerank failed, keeping fused order: %s", exc)
            # 补一条 rerank 阶段埋点：否则 Dashboard 的时间线会"凭空"少一段，看起来像
            # 重排根本没被调用过，掩盖了真实的失败原因。
            fallback = results[:top_k]
            trace.record_stage(
                "rerank",
                {
                    "method": "fallback",
                    "provider": getattr(self._reranker, "reranker_type", "unknown"),
                    "input_count": len(results),
                    "output_count": len(fallback),
                    "fallback_reason": str(exc),
                    "chunks": _snapshot_results(fallback),
                },
            )
            return fallback

    # ------------------------------------------------------------------
    # 渲染与错误响应
    # ------------------------------------------------------------------

    def _get_response_builder(self) -> Any:
        """取响应构建器（初始化期间已构建，这里只做兜底）。

        Args:
            无。

        Returns:
            ``ResponseBuilder`` 实例。

        Raises:
            AssertionError: 初始化流程被绕过时（编程错误）。
        """
        if self._response_builder is None:  # pragma: no cover - 由 _ensure_initialized 保证
            raise AssertionError("_get_response_builder called before _ensure_initialized()")
        return self._response_builder

    def _build_error_response(
        self, query: str, collection: str, error: BaseException
    ) -> MCPToolResponse:
        """把异常翻译成"## 查询失败"的 Markdown 响应（不泄露堆栈）。

        Args:
            query: 用户原始查询（回显，便于用户在 Dashboard 里对上号）。
            collection: 本次查询的目标集合名。
            error: 捕获到的异常对象。

        Returns:
            ``MCPToolResponse``：``content`` 为失败说明 + 三条排查建议，
            ``metadata["error"]`` 为 ``"<类型>: <信息>"``（截断到 500 字符），
            ``is_empty=True``（没有结果可展示）。

        Raises:
            ImportError: ``src.core.response.response_builder`` 不可用时（并行开发期/极简
                部署）。此时异常会冒泡到模块级 handler，由它返回通用内部错误块。

        Note:
            ``metadata["error"]`` 是工具与 handler 之间的约定：handler 据此把
            ``CallToolResult.isError`` 置 True。只在 content 里写"失败"二字是不够的，
            结构化字段才能让客户端/测试可靠判断。
        """
        # Step 1: 延迟导入响应契约（避免模块顶层 import 重依赖；见文件头注意事项）。
        from src.core.response.response_builder import MCPToolResponse

        # Step 2: 错误文本截断——异常信息可能塞进超长响应体（如 4xx body），落 trace 会很脏。
        error_text = f"{type(error).__name__}: {error}"[:_ERROR_TEXT_MAX_LENGTH]

        # Step 3: 组装"人话"排查建议。顺序按发生概率排：配置/密钥 → 数据未摄取 → 环境问题。
        content = "\n".join(
            [
                "## 查询失败",
                "",
                f"检索「{query}」时发生错误。",
                "",
                f"**集合**: `{collection}`",
                f"**错误**: `{error_text}`",
                "",
                "### 排查建议",
                "1. 检查 `config/settings.yaml` 中的 embedding / vector_store 配置，以及 "
                "`.env` 中的 API Key 是否已配置。",
                "2. 确认目标集合已有数据：先运行 `uv run python scripts/ingest.py <文件>`，"
                "或用 `list_collections` 工具查看集合与文档数。",
                "3. 检查 `data/db/chroma`、`data/db/bm25` 目录是否存在且可读写"
                "（权限 / 磁盘空间）。",
            ]
        )

        # Step 4: 构造结构化响应；image_contents 为空列表（失败链路不加载任何图片）。
        return MCPToolResponse(
            content=content,
            citations=[],
            metadata={
                "query": query,
                "collection": collection,
                "error": error_text,
                "source": "mcp",
            },
            is_empty=True,
            image_contents=[],
        )


def _snapshot_results(results: list[RetrievalResult]) -> list[dict[str, Any]]:
    """把检索结果转成适合落 JSONL 的精简快照（规格 6.3 的"快照辅助"）。

    Args:
        results: ``RetrievalResult`` 列表（可能是融合结果，也可能是重排结果）。

    Returns:
        字典列表，每项含 ``chunk_id`` / ``score``（保留 4 位小数）/ ``text``（全文）/
        ``source``（``metadata.source_path``，缺失时退回 ``metadata.source`` 或 "unknown"）。

    Raises:
        无。字段缺失一律兜底，trace 落盘不应该因为某条结果 metadata 不规范而失败。

    Note:
        ``text`` 存全文（不截断）：Dashboard 的"最终结果"详情要能展开看原文；
        单条 chunk 通常几百字符，对 JSONL 体积影响可控。
    """
    # Step 1: 逐条映射；用 .get 而不是下标，避免个别旧数据缺字段导致整条 trace 丢失。
    return [
        {
            "chunk_id": str(getattr(result, "chunk_id", "")),
            "score": round(float(getattr(result, "score", 0.0) or 0.0), 4),
            "text": getattr(result, "text", "") or "",
            "source": _result_source(result),
        }
        for result in results
    ]


def _result_source(result: RetrievalResult) -> str:
    """从结果 metadata 里取"来源"展示字段（多级兜底）。

    Args:
        result: 单条检索结果。

    Returns:
        来源字符串：优先 ``metadata["source_path"]``，其次 ``metadata["source"]``，
        都没有时返回 ``"unknown"``。

    Raises:
        无。

    Note:
        摄取侧保证 ``source_path`` 存在（Chunk/Document 的构造期校验），但 BM25 命中后
        回查 Chroma 失败时可能出现空 metadata，因此这里必须兜底。
    """
    metadata = getattr(result, "metadata", None) or {}
    # 两个键在不同实现里都可能承载来源，按优先级取第一个非空值。
    return str(metadata.get("source_path") or metadata.get("source") or "unknown")


# ---------------------------------------------------------------------------
# 模块级单例与 MCP handler
#
# 为什么需要单例：MCP Server 进程内只有一个客户端会话，但每个 tools/call 都会新建一次
# handler 调用栈。缓存（Embedding 客户端 / reranker 权重 / Chroma 连接）必须挂在进程级
# 对象上，否则"每次调用重建 = 每次查询数秒"。
# ---------------------------------------------------------------------------

# 进程级单例（模块级私有变量）；由 get_tool_instance 惰性创建。
_tool_instance: QueryKnowledgeHubTool | None = None

# 单例创建锁：并发首次调用时避免建出两个实例（两个 Chroma client 会互相踩）。
_instance_lock = threading.Lock()


def get_tool_instance(settings: Settings | None = None) -> QueryKnowledgeHubTool:
    """获取进程级工具单例（惰性创建，线程安全）。

    Args:
        settings: 仅在首次创建时生效的配置对象；None 表示用缺省加载路径。
            后续调用传入的 settings 会被忽略——单例的配置在创建时固定，避免同一进程里
            一半使用旧配置一半使用新配置（那是比"配置没生效"更难查的问题）。

    Returns:
        进程内唯一的 :class:`QueryKnowledgeHubTool` 实例。

    Raises:
        无。构造本身不做 I/O，配置错误会在首次 ``execute`` 时暴露。

    Note:
        测试需要干净实例时应直接构造 ``QueryKnowledgeHubTool(...)``，或显式重置
        ``_tool_instance``——本模块不提供公开的 reset 接口，避免生产路径误用。
    """
    global _tool_instance
    # Step 1: 双检锁：绝大多数调用走第一次判断就返回，不需要碰锁。
    if _tool_instance is None:
        with _instance_lock:
            # Step 2: 拿到锁后必须再判一次——可能在等锁期间已有线程建好了实例。
            if _tool_instance is None:
                _tool_instance = QueryKnowledgeHubTool(settings=settings)
    return _tool_instance


async def query_knowledge_hub_handler(
    query: str,
    top_k: int = 5,
    collection: str | None = None,
) -> types.CallToolResult:
    """``query_knowledge_hub`` 的模块级 MCP handler（协议层直接调用的入口）。

    Args:
        query: 用户查询（必填，由 JSON Schema 保证存在）。
        top_k: 期望返回条数，默认 5（与 TOOL_INPUT_SCHEMA 的 default 保持一致）。
        collection: 目标集合名；None 表示工具默认集合。

    Returns:
        ``types.CallToolResult``：内容块顺序为
        ① 一个 TextContent（Markdown 正文，最低兼容性）
        ② 若干 ImageContent（相关图片的 base64）
        ③ 一个 References JSON 的 TextContent（引用与元数据）。
        查询失败时 ``isError=True``，内容为错误说明块。

    Raises:
        无。所有异常都转成 ``isError=True`` 的结果——stdio 下未捕获异常会断会话。

    Note:
        ``str``/``list`` 两种形态在 protocol_handler 里都能归一化，但本工具刻意返回
        完整的 ``CallToolResult``：因为只有它能在携带多模态内容块的同时标记 ``isError``。
    """
    try:
        # Step 1: 取进程级单例（首次调用会创建实例，但真正的重活推迟到 execute 内部）。
        tool = get_tool_instance()

        # Step 2: 执行检索。execute 内部已把检索类失败转成"## 查询失败"响应，
        # 因此这里只需要处理参数错误与"连响应都构造不出来"的极端失败。
        response = await tool.execute(query=query, top_k=top_k, collection=collection)

        # Step 3: 转 MCP 内容块，并按 metadata["error"] 判定 isError（工具与 handler 的约定）。
        blocks = response.to_mcp_content()
        is_error = bool(response.metadata.get("error"))
        return types.CallToolResult(content=cast("list[Any]", blocks), isError=is_error)
    except ValueError as exc:
        # 参数错误（空 query / 类型不对）：回可操作信息，不打印堆栈。
        logger.warning("Invalid query_knowledge_hub parameters: %s", exc)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Invalid parameters: {exc}")],
            isError=True,
        )
    except Exception as exc:  # noqa: BLE001 - 协议边界必须兜住一切
        # 连错误响应都构造失败（例如 response_builder 模块不可用）：回通用内部错误，
        # 完整堆栈只进 stderr 日志，不泄露给客户端。
        logger.exception("query_knowledge_hub handler failed: %s", exc)
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text="Internal server error while querying the knowledge hub. "
                    "Check the server logs (stderr) for details.",
                )
            ],
            isError=True,
        )


def register_tool(protocol_handler: ProtocolHandler) -> None:
    """把本工具注册进协议处理层（由 ``_register_default_tools`` 调用）。

    Args:
        protocol_handler: 目标注册表。

    Returns:
        None。

    Raises:
        ValueError: 同名工具已注册时（由 ``register_tool`` 的重名检查抛出）。

    Note:
        这里只传函数对象，不传实例：handler 内部通过 ``get_tool_instance()`` 取单例，
        保证"注册阶段"不触发任何初始化（否则 Server 启动就会去建 Chroma 连接）。
    """
    # Step 1: schema 与 description 都是模块级常量，注册是纯内存操作，无副作用。
    protocol_handler.register_tool(
        TOOL_NAME,
        TOOL_DESCRIPTION,
        TOOL_INPUT_SCHEMA,
        query_knowledge_hub_handler,
    )
