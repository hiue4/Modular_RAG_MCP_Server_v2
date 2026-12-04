"""稀疏关键词检索路：基于 BM25 倒排索引做字面匹配。

为什么存在这个模块
------------------
混合检索的另一条腿。BM25 擅长"精确词项/专有名词/编号"的召回（如错误码 ``E1024``、
论文标题里的 ``machine-learning``），这是稠密向量容易模糊掉的信息。本模块把
``BM25Indexer`` 与向量库粘合起来，把"只有 ID + 分数"的 BM25 命中补齐成完整正文。

它在流水线中的位置
------------------
    QueryProcessor.keywords（**注意：输入是关键词列表，不是原始查询**）
        └── SparseRetriever.retrieve()
              ├── BM25Indexer.load(collection)        → 每次查询重新读盘
              ├── BM25Indexer.query(keywords, top_k)  → [{"chunk_id","score"}]
              ├── VectorStore.get_by_ids(chunk_ids)   → 正文 + metadata
              └── _merge_results()                    → List[RetrievalResult]
        └── HybridSearch（与 DenseRetriever 融合）

设计原则：
- **索引每次查询都重新 load**：BM25 索引是 JSON 单文件，读取成本低；这样 Dashboard
  或别的进程刚摄取完，MCP Server 无需重启就能搜到新数据。load 失败返回空结果而不是抛错，
  把"索引还没建"降级成"这一路没召回"，让稠密路仍可独立工作。
- **chunk_id 对齐不变量**：BM25 索引只存 ID + 分数，正文与 metadata 必须以同一个
  ``chunk_id`` 从向量库回查，两侧 ID 完全一致（摄取侧 9.5.2 保证）。
- **可注入依赖**：BM25Indexer / VectorStore 均可注入，测试完全离线。

注意事项：
- ``retrieve`` 的第一个参数是 ``list[str]`` 关键词；传原始查询字符串会被 ``ValueError``
  拒绝（字符串也是可迭代对象，若不显式校验会静默按字符检索，极难排查）。
- 单条回查缺失（``get_by_ids`` 返回 ``{}``）只 warning 跳过：索引与向量库短暂不同步
  时，其余命中仍然可用。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.core.settings import Settings, resolve_path
from src.core.types import RetrievalResult
from src.observability.logger import get_logger

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查期存在
    from src.ingestion.storage.bm25_indexer import BM25Indexer
    from src.libs.vector_store.base_vector_store import BaseVectorStore

logger = get_logger("modular-rag.query_engine.sparse_retriever")

# 工厂的默认索引目录（相对仓库根，经 resolve_path 解析）。按 collection 分库时，
# BM25Indexer 会在该目录下再建 ``<collection>/`` 子目录（见 9.6.2）。
DEFAULT_BM25_INDEX_DIR = "data/db/bm25"


class SparseRetriever:
    """BM25 稀疏检索器：索引打分 + 向量库回查正文。

    职责：
    - 校验关键词列表与依赖；
    - 每次查询重新加载磁盘上的 BM25 索引（跨进程可见性）；
    - 用 chunk_id 从向量库回查正文与元数据，合并成 ``RetrievalResult``。

    设计原则：
    - 索引加载失败只降级为空结果，不向上抛错；
    - 回查缺失逐条跳过，不让一条脏数据拖垮整批；
    - collection 通过参数显式传入（缺省用构造期的 ``default_collection``）。

    Attributes:
        _bm25_indexer: BM25 索引器；未注入时 ``retrieve`` 会拒绝服务。
        _vector_store: 用于按 ID 回查正文的向量库。
        _default_top_k: 默认召回条数。
        _default_collection: 未显式传 collection 时使用的集合名。
        _settings: 可选配置对象。

    Example:
        >>> retriever = SparseRetriever(settings=None)
        >>> retriever.retrieve(["rag", "retrieval"])
        Traceback (most recent call last):
        ...
        RuntimeError: SparseRetriever requires both a BM25 indexer and a vector store

    Note:
        ``provider_name`` 固定为 ``"bm25"``，供 trace 的 ``sparse_retrieval.provider``
        （若需要）与 Dashboard 展示使用。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        bm25_indexer: BM25Indexer | None = None,
        vector_store: BaseVectorStore | None = None,
        default_top_k: int = 10,
        default_collection: str = "default",
    ) -> None:
        """构造稀疏检索器。

        Args:
            settings: 可选配置；提供时用 ``settings.retrieval.sparse_top_k`` 覆盖默认值。
            bm25_indexer: 可注入的 BM25 索引器；None 表示未配置。
            vector_store: 可注入的向量库，用于按 chunk_id 回查正文。
            default_top_k: 默认召回条数；必须为正整数。
            default_collection: 默认集合名；必须是非空字符串。

        Returns:
            None。

        Raises:
            ValueError: ``default_top_k`` 不是正整数，或 ``default_collection`` 为空时。

        Note:
            构造期不校验依赖非空：与 DenseRetriever 一致，把装配错误留到 ``retrieve``，
            便于"先构造、后注入"的测试写法。
        """
        self._settings = settings
        # 配置优先级：settings > 构造参数；sparse_top_k 与 dense_top_k 各自独立配置。
        if settings is not None:
            self._default_top_k = int(settings.retrieval.sparse_top_k)
        else:
            self._default_top_k = int(default_top_k)
        if self._default_top_k < 1:
            raise ValueError("default_top_k must be a positive integer")
        # collection 会用于拼 BM25 索引目录，空字符串会退化成根目录，必须拦住。
        if not isinstance(default_collection, str) or not default_collection.strip():
            raise ValueError("default_collection must be a non-empty string")
        self._default_collection = default_collection.strip()
        self._bm25_indexer = bm25_indexer
        self._vector_store = vector_store
        # 记录索引是否加载成功仅用于日志可读性；retrieve 每次都重新 load，不依赖缓存。
        self._index_loaded = False

    @property
    def provider_name(self) -> str:
        """返回 trace 用的 provider 标识。

        Args:
            无。
        Returns:
            固定字符串 ``"bm25"``（若注入的索引器带 backend 属性则拼接该值）。

        Raises:
            无。

        Note:
            BM25 是算法名而非 provider；这里优先展示实际后端（如 ``"bm25/json"``），
            方便 Dashboard 区分未来的倒排索引实现。
        """
        backend = getattr(self._bm25_indexer, "backend", None)
        return f"bm25/{backend}" if backend else "bm25"

    def retrieve(
        self,
        keywords: list[str],
        top_k: int | None = None,
        collection: str | None = None,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """执行一次 BM25 检索，并用向量库补齐正文。

        Args:
            keywords: 关键词列表（来自 QueryProcessor）；不能为空列表。
            top_k: 返回条数上限；None 表示使用默认值。
            collection: 集合名；None 表示使用构造期的 ``default_collection``。
            trace: 可选 TraceContext，会透传给 BM25Indexer 与 VectorStore。

        Returns:
            ``RetrievalResult`` 列表，按 BM25 分数降序；索引不存在/无命中时返回空列表，
            回查缺失的单条记录被跳过。

        Raises:
            ValueError: ``keywords`` 不是非空列表，或 ``top_k`` 非正整数时。
            RuntimeError: 依赖缺失，或 BM25 查询 / 向量库回查抛异常时。

        Note:
            ``keywords`` 会做 strip 与去重前的清洗；空字符串项被丢弃。如果清洗后为空，
            仍按"空关键词"抛 ``ValueError``，因为 BM25 无法用空查询工作。
        """
        # Step 1: 参数校验。先清洗关键词再判空，避免 ["  "] 这类假非空通过检查。
        cleaned_keywords = self._validate_keywords(keywords)
        self._validate_dependencies()

        # Step 2: 计算实际召回数与集合名；collection 为空时回退默认集合。
        effective_top_k = self._default_top_k if top_k is None else top_k
        if not isinstance(effective_top_k, int) or isinstance(effective_top_k, bool):
            raise ValueError("top_k must be a positive integer")
        if effective_top_k < 1:
            raise ValueError("top_k must be a positive integer")
        active_collection = collection or self._default_collection

        # Step 3: 每次查询都重新 load 磁盘索引。这样其他进程（Dashboard/CLI）刚写入的
        # 索引立即可见；load 失败时只返回空结果，让稠密路继续承担召回。
        if not self._ensure_index_loaded(active_collection):
            return []

        # Step 4: BM25 打分。输入是关键词列表而非原始查询，这是与 QueryProcessor 的契约。
        bm25_indexer = self._bm25_indexer
        if bm25_indexer is None:  # 类型收窄；理论上已被依赖校验拦截
            raise RuntimeError("SparseRetriever requires both a BM25 indexer and a vector store")
        try:
            raw_hits = bm25_indexer.query(
                query_terms=cleaned_keywords,
                top_k=effective_top_k,
                trace=trace,
            )
        except Exception as exc:  # noqa: BLE001 - 统一后端错误边界
            logger.warning("Failed to query BM25 index: %s", exc)
            raise RuntimeError(f"Failed to query BM25 index: {exc}") from exc

        # Step 5: 无命中提前返回，避免一次无意义的向量库往返。
        if not raw_hits:
            return []

        # Step 6: 抽出 chunk_id（BM25 索引只存 ID + 分数），并保持 BM25 的排序不变。
        hits, chunk_ids = self._collect_hits(raw_hits)
        if not chunk_ids:
            return []

        # Step 7: 向量库回查正文。契约：返回顺序与输入 ids 对齐，未命中位置是 {}。
        vector_store = self._vector_store
        if vector_store is None:  # 类型收窄
            raise RuntimeError("SparseRetriever requires both a BM25 indexer and a vector store")
        try:
            records = vector_store.get_by_ids(chunk_ids, trace=trace)
        except Exception as exc:  # noqa: BLE001 - 统一后端错误边界
            logger.warning("Failed to fetch chunk contents from vector store: %s", exc)
            raise RuntimeError(f"Failed to fetch chunk contents from vector store: {exc}") from exc

        # Step 8: 合并 BM25 分数与回查内容；单条缺失只警告跳过。
        return self._merge_results(hits, records)

    @staticmethod
    def _validate_keywords(keywords: list[str]) -> list[str]:
        """校验并清洗关键词列表。

        Args:
            keywords: 调用方传入的关键词列表。

        Returns:
            去除首尾空白、丢弃空项后的关键词列表。

        Raises:
            ValueError: 输入不是 list，或清洗后为空时。

        Note:
            字符串也是 ``Iterable``，若不显式要求 ``list``，传原始 query 会退化成"按字符
            检索"，索引里永远命中不到，且日志看起来一切正常——这是本函数存在的主因。
        """
        if not isinstance(keywords, list):
            raise ValueError("keywords must be a non-empty list of strings")
        cleaned: list[str] = []
        for keyword in keywords:
            # 非字符串项（None/数字）直接丢弃：宁可少一个词，也不要让 BM25 崩掉。
            if not isinstance(keyword, str):
                continue
            stripped = keyword.strip()
            if stripped:
                cleaned.append(stripped)
        if not cleaned:
            raise ValueError("keywords must be a non-empty list of strings")
        return cleaned

    def _validate_dependencies(self) -> None:
        """校验 BM25 索引器与向量库都已注入。

        Args:
            无。
        Returns:
            None。

        Raises:
            RuntimeError: 任一依赖为 None 时。

        Note:
            依赖缺失是装配错误，用 RuntimeError 让 MCP 层归为内部错误。
        """
        if self._bm25_indexer is None or self._vector_store is None:
            raise RuntimeError(
                "SparseRetriever requires both a BM25 indexer and a vector store"
            )

    def _ensure_index_loaded(self, collection: str) -> bool:
        """重新从磁盘加载指定 collection 的 BM25 索引。

        Args:
            collection: 集合名，对应 BM25Indexer 的 ``<index_dir>/<collection>/`` 目录。

        Returns:
            True 表示索引可用（load 返回真值）；False 表示索引缺失/加载失败，调用方
            应直接返回空结果。

        Raises:
            无。任何加载异常都被捕获并降级为 False——索引没建好不应该让查询报错。

        Note:
            **不要缓存加载结果**：本函数的设计目标就是让跨进程写入立即可见。JSON 单文件
            的读取成本远低于一次向量检索，这个开销值得。
        """
        bm25_indexer = self._bm25_indexer
        if bm25_indexer is None:
            return False
        try:
            loaded = bm25_indexer.load(collection)
        except Exception as exc:  # noqa: BLE001 - 加载失败按"索引不可用"降级
            logger.warning("Failed to load BM25 index for collection '%s': %s", collection, exc)
            self._index_loaded = False
            return False
        # 某些实现返回 None 表示成功但不返回布尔值；这里要求显式真值，避免误判。
        if not loaded:
            logger.warning(
                "BM25 index for collection '%s' is unavailable or empty; "
                "sparse retrieval returns no results",
                collection,
            )
            self._index_loaded = False
            return False
        self._index_loaded = True
        return True

    @staticmethod
    def _collect_hits(raw_hits: Any) -> tuple[list[dict[str, Any]], list[str]]:
        """从 BM25 原始结果中抽取 chunk_id 与分数，过滤非法条目。

        Args:
            raw_hits: BM25Indexer.query 的返回值，约定为 ``[{"chunk_id","score"}]``。

        Returns:
            ``(hits, chunk_ids)``：hits 是清洗后的原始 dict 列表（保持顺序）；chunk_ids
            是供向量库回查的 ID 列表（顺序与 hits 一致）。

        Raises:
            无。非列表输入返回空结果；单条缺 ID 的记录被 warning 跳过。

        Note:
            必须保持顺序：``get_by_ids`` 按输入顺序返回，后续 ``_merge_results`` 依赖
            下标配对；任何重排都会把 A 的正文挂到 B 的分数上。
        """
        if not isinstance(raw_hits, list):
            logger.warning("BM25 indexer returned non-list results: %s", type(raw_hits).__name__)
            return [], []
        hits: list[dict[str, Any]] = []
        chunk_ids: list[str] = []
        for item in raw_hits:
            # 单条坏数据不中断整批：BM25 索引是外部文件，可能被手工改坏。
            if not isinstance(item, dict):
                logger.warning("Skipping malformed BM25 hit: %r", item)
                continue
            chunk_id = item.get("chunk_id") or item.get("id")
            if not chunk_id:
                logger.warning("Skipping BM25 hit without chunk_id: %r", item)
                continue
            hits.append(item)
            chunk_ids.append(str(chunk_id))
        return hits, chunk_ids

    def _merge_results(
        self,
        hits: list[dict[str, Any]],
        records: Any,
    ) -> list[RetrievalResult]:
        """把 BM25 分数与向量库回查内容合并为 ``RetrievalResult``。

        Args:
            hits: 已清洗的 BM25 命中列表，与 ``records`` 下标一一对应。
            records: ``VectorStore.get_by_ids`` 的返回；顺序对齐输入 ids，未命中为 ``{}``。

        Returns:
            ``RetrievalResult`` 列表；正文回查失败的单条被 warning 跳过。

        Raises:
            无。单条合并失败不会中断整批——这是查询链路的硬性容错要求。

        Note:
            正文优先取 record["text"]，其次 metadata["text"]；两者都缺失时视为无效命中，
            因为 Citation / Markdown 响应需要可展示的文本。
        """
        if not isinstance(records, list):
            logger.warning("Vector store get_by_ids returned non-list: %s", type(records).__name__)
            return []

        results: list[RetrievalResult] = []
        for index, hit in enumerate(hits):
            # 逐条 try：字段缺失、分数非数值、record 为空都只影响这一条。
            try:
                record = records[index] if index < len(records) else {}
                if not isinstance(record, dict) or not record:
                    logger.warning(
                        "Chunk %s exists in BM25 index but not in vector store; skipping",
                        hit.get("chunk_id") or hit.get("id"),
                    )
                    continue
                metadata = record.get("metadata")
                if not isinstance(metadata, dict):
                    metadata = {}
                text = record.get("text")
                if not isinstance(text, str) or not text:
                    text = metadata.get("text", "")
                if not text:
                    logger.warning(
                        "Chunk %s has no text in vector store; skipping",
                        hit.get("chunk_id") or hit.get("id"),
                    )
                    continue
                results.append(
                    RetrievalResult(
                        chunk_id=str(hit.get("chunk_id") or hit.get("id")),
                        score=float(hit.get("score", 0.0)),
                        text=str(text),
                        metadata=dict(metadata),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - 单条合并失败按契约跳过
                logger.warning("Skipping malformed sparse result at index %d: %s", index, exc)
        return results


def create_sparse_retriever(
    settings: Settings,
    bm25_indexer: BM25Indexer | None = None,
    vector_store: BaseVectorStore | None = None,
    index_dir: str = DEFAULT_BM25_INDEX_DIR,
    default_collection: str = "default",
) -> SparseRetriever:
    """构造 SparseRetriever；未注入的依赖用工厂/约定路径创建。

    Args:
        settings: 全局配置，用于读取 ``retrieval.sparse_top_k`` 与向量库路由。
        bm25_indexer: 可注入的 BM25 索引器；None 时按 ``index_dir`` 构造。
        vector_store: 可注入的向量库；None 时调用 ``VectorStoreFactory.create``。
        index_dir: BM25 索引根目录（相对仓库根，经 ``resolve_path`` 解析）。
        default_collection: 查询时若未显式传 collection 使用的集合名。
            **必须与摄取时的 collection 一致**，否则会去读
            ``{index_dir}/default_bm25.json`` 而不是 ``{collection}_bm25.json``，
            结果表现为"稀疏路永远召回为空"（静默缺陷，规格 7.4 未显式列出该参数，
            这是为修正该缺陷补充的向后兼容可选参数）。

    Returns:
        装配完成的 :class:`SparseRetriever`。

    Raises:
        RuntimeError: 向量库工厂实例化失败时。
        ValueError: ``settings.retrieval.sparse_top_k`` 非法时。

    Example:
        >>> retriever = create_sparse_retriever(load_settings())
        >>> retriever.provider_name.startswith("bm25")
        True

    Note:
        **惰性 import 是硬性要求**：``src.ingestion.storage.bm25_indexer`` 依赖 core 类型，
        模块级 import 会形成循环；``VectorStoreFactory`` 同理会拖入 chromadb 重依赖。
    """
    # 只在缺索引器时 import BM25Indexer；测试注入假索引器时不会触碰 ingestion 包。
    if bm25_indexer is None:
        from src.ingestion.storage.bm25_indexer import BM25Indexer

        bm25_indexer = BM25Indexer(index_dir=resolve_path(index_dir))
    if vector_store is None:
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        vector_store = VectorStoreFactory.create(settings)

    return SparseRetriever(
        settings=settings,
        bm25_indexer=bm25_indexer,
        vector_store=vector_store,
        default_collection=default_collection,
    )
