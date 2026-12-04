"""ChromaDB 后端实现：向量库契约的默认落地（cosine 度量 + 持久化目录）。

为什么存在这个模块
------------------
Chroma 是本项目唯一落地的向量库后端（``settings.vector_store.provider == "chroma"``）。
它承担两件事：摄取侧把 ``ChunkRecord`` 的稠密向量与正文写进持久化 collection；
检索侧把查询向量换成"越高越相似"的分数列表。所有 Chroma 特有的坑——
元数据只收标量、where 语法只允许单操作符、共享 client 非线程安全——
都被收敛在这个文件里，上层 DenseRetriever / SparseRetriever 完全无感。

它在流水线中的位置
------------------
    VectorUpserter ──upsert()──> ChromaStore ──> data/db/chroma（持久化）
    DenseRetriever ──query()───> ChromaStore ──> [{'id','score','text','metadata'}]
    SparseRetriever ──get_by_ids()──> ChromaStore ──> 按 BM25 顺序回填正文
    DataService / tools ──.collection.get(where=...)──> 全量/条件读取（本类不提供 get_all）

设计原则：
- **度量固定 cosine**：collection 以 ``metadata={"hnsw:space": "cosine"}`` 创建，分数换算
  ``max(0, 1 - distance/2)`` 才有意义；换度量会让所有阈值判断一起失效。
- **连接路径级共享**：同一持久化目录只允许一个 ``PersistentClient``（见下方的长注释）；
  这是运行期正确性问题，不是性能优化。
- **元数据清洗前置**：Chroma 只接受 str/int/float/bool，本模块在写库前统一清洗，
  避免"某个 chunk 的 tags 是 list"导致整批 upsert 失败。
- **只读契约外的能力最小化**：不提供 ``get_all`` / ``get_by_metadata``（规格 8.9 第 8 条），
  全量读取由上层直接使用 ``store.collection.get(...)``。

注意事项：
- Chroma collection 名有硬约束：3–512 字符、只允许 ``[a-zA-Z0-9._-]``、首尾须为字母数字。
  传入非法名时底层会抛 ``InvalidArgumentError``，本类包装成 ``RuntimeError`` 并附上下文。
- ``collection.get(ids=[...])`` **不保证返回顺序与传入顺序一致**（实测 Chroma 1.5.x
  按内部存储顺序返回），因此 :meth:`ChromaStore.get_by_ids` 必须自行做 id → 行 的映射重排。
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.core.settings import Settings, resolve_path
from src.libs.vector_store.base_vector_store import BaseVectorStore
from src.observability.logger import get_logger

logger = get_logger("modular-rag.vector_store.chroma")

# 默认值：与 config/settings.yaml 的 vector_store 段保持一致，供 settings=None 的降级路径使用。
DEFAULT_COLLECTION_NAME = "knowledge_hub"
DEFAULT_PERSIST_DIRECTORY = "./data/db/chroma"

# 向量空间的度量方式。固定 cosine（规格 8.5）：只有 cosine 距离才能用 1 - d/2 换算成 [0,1] 分。
_COLLECTION_METADATA: dict[str, str] = {"hnsw:space": "cosine"}

# 空 metadata 的占位值：Chroma 不接受空 metadata dict，用下划线前缀表明它是占位而非业务字段。
_PLACEHOLDER_METADATA: dict[str, str] = {"_placeholder": "true"}

# ---------------------------------------------------------------------------
# 模块级并发防护（规格 8.5 的硬性要求，也是本文件最重要的一段代码）
#
# 为什么需要这把锁 + 这份缓存？
# 1. ChromaDB 的 Rust 绑定内部持有单例式的状态；**同一个持久化目录**上创建多个
#    ``PersistentClient`` 时，两个 client 的销毁顺序稍有交错就会触发 Rust 侧的
#    "Cannot destroy a Rust binding while it is still in use" 类错误（进程直接崩溃，
#    Python 层无法捕获）。这不是"偶发警告"，而是会让 MCP Server 整个进程退出的硬故障。
# 2. MCP Server 的工具 handler 通过 ``asyncio.to_thread`` 把同步管道丢进线程池执行，
#    多个客户端并发调用 search/ingest 时，``ChromaStore.__init__`` 会在线程池的不同线程里
#    被并发执行。如果每个实例都自己 ``chromadb.PersistentClient(path=...)``，就正好命中
#    上面那条"同路径多 client"的崩溃路径。
# 3. 因此这里用 **进程级路径缓存 + 一把模块级锁**：首次访问某路径时持锁创建 client 并缓存，
#    后续同路径直接复用同一个 client 对象。锁只保护"查缓存 / 建 client"这一小段临界区，
#    collection 的读写（chroma 自身对单 client 的调用是线程安全的）不在锁内，不会串行化检索。
#
# 为什么用模块级变量而不是类属性？
# 因为缓存必须跨实例、跨 collection、跨线程共享——它描述的是"路径 → client"这一进程级事实，
# 挂在类上容易被 subclass 各自复制一份，反而重新引入多 client 问题。
# ---------------------------------------------------------------------------
_CHROMA_CLIENT_LOCK = threading.Lock()
_CHROMA_CLIENTS: dict[str, Any] = {}


def _get_or_create_client(persist_directory: Path) -> Any:
    """获取（或首次创建）某个持久化目录对应的共享 Chroma client。

    Args:
        persist_directory: 已 resolve 且已创建好的绝对目录路径。

    Returns:
        ``chromadb.PersistentClient`` 实例（同路径复用同一对象）。

    Raises:
        RuntimeError: 底层 client 创建失败时（权限、目录被占用、Rust 绑定初始化失败等）。

    Note:
        本函数是**唯一**允许创建 client 的地方；任何绕过它的 ``PersistentClient(...)``
        调用都会重新引入"同路径多 client"的崩溃风险。
    """
    # Step 1: 用 resolve 后的字符串做缓存键——不同写法的同一路径（含 ".."）必须命中同一条目。
    cache_key = str(persist_directory)

    # Step 2: 持锁查缓存。先查后建放在同一个临界区里，否则两个线程会同时 miss 并各建一个 client。
    with _CHROMA_CLIENT_LOCK:
        cached = _CHROMA_CLIENTS.get(cache_key)
        if cached is not None:
            # 命中缓存直接返回：这是绝大多数调用的路径（MCP Server 一次启动只会 miss 一次）。
            return cached

        # Step 3: 未命中才真正创建。telemetry 显式关闭（内网环境不应有外发请求）；
        # allow_reset 打开是为了让 clear()/测试可以重置库。
        try:
            client = chromadb.PersistentClient(
                path=cache_key,
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
            )
        except Exception as exc:  # noqa: BLE001 - 底层异常类型随版本变化，统一包装
            raise RuntimeError(
                f"Failed to create Chroma client for '{cache_key}': {exc}"
            ) from exc

        # Step 4: 建好立刻写回缓存，保证后续线程（含正在等锁的线程）复用同一对象。
        _CHROMA_CLIENTS[cache_key] = client
        logger.debug("Created shared Chroma client for %s", cache_key)
        return client


def _sanitize_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """把任意 metadata 清洗成 Chroma 可接受的"纯标量字典"。

    Args:
        metadata: 原始元数据；None 视为空 dict。

    Returns:
        新字典：原生标量直通；None 值跳过；list/tuple 拼成逗号串；其余类型 ``str()`` 兜底；
        清洗后为空时返回 ``{"_placeholder": "true"}``。

    Raises:
        无。本函数刻意永不抛错——元数据形态不可控（上游 Transform 会塞 list/dict），
        入库失败比"某个字段被字符串化"代价高得多。

    Note:
        Chroma 只接受 ``str`` / ``int`` / ``float`` / ``bool`` 作为元数据值，
        传 list 会在 Rust 侧抛 ``ValueError: Expected metadata value to be a str, int,
        float or bool``。填充 ``_placeholder`` 是因为 Chroma 拒绝空 metadata dict；
        用下划线前缀表明它是占位而不是业务字段。
    """
    if metadata is None:
        return dict(_PLACEHOLDER_METADATA)

    sanitized: dict[str, Any] = {}
    for key, value in metadata.items():
        # Step 1: 键必须是字符串（Chroma 也要求 key 为 str），非 str 键统一强转。
        field = key if isinstance(key, str) else str(key)

        # Step 2: None 直接跳过——Chroma 没有 null 语义，写 "" 会污染过滤结果。
        if value is None:
            continue

        # Step 3: 原生标量直通。bool 必须在 int 之前判断，但这里两者都直通，顺序不影响结果。
        if isinstance(value, (str, bool, int, float)):
            sanitized[field] = value
        # Step 4: list/tuple 拼成逗号串（tags 这类字段最常出现），保持可读且可做子串过滤。
        elif isinstance(value, (list, tuple)):
            sanitized[field] = ",".join(str(item) for item in value)
        # Step 5: 其余类型（dict / Path / datetime……）一律 str() 兜底，绝不因元数据形态失败。
        else:
            sanitized[field] = str(value)

    # Step 6: 空 metadata 会让 Chroma 报错，填一个固定占位键。
    if not sanitized:
        return dict(_PLACEHOLDER_METADATA)
    return sanitized


def _build_where_clause(filters: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """把宽松的 filters 字典翻译成 Chroma 的 ``where`` 子句。

    Args:
        filters: ``{字段: 值}``；值本身是 dict（如 ``{"$in": [...]}``）时视为操作符格式原样透传。

    Returns:
        Chroma ``where`` 子句；``filters`` 为 None/空时返回 None（表示不过滤）。

    Raises:
        ValueError: ``filters`` 既不是 mapping 也不是 None 时。

    Note:
        规格 8.5 只要求"精确等值"，但 Chroma 的 ``where`` **同一层只允许一个操作符**：
        多字段等值必须包成 ``{"$and": [{"a": 1}, {"b": 2}]}``，否则底层直接
        ``ValueError: Expected where to have exactly one operator``。因此这里做的是
        "结构适配"而非能力扩展：单字段输出裸等值，多字段用 ``$and`` 组合。
    """
    # Step 1: 无过滤是最常见的情况，直接返回 None 让调用方省略 where 参数。
    if not filters:
        return None
    # Step 2: filters 必须是 mapping；列表/字符串都是上游拼装错误的信号。
    if not isinstance(filters, Mapping):
        raise ValueError(
            f"filters must be a mapping, got {type(filters).__name__}"
        )

    clauses: list[dict[str, Any]] = []
    # Step 3: 逐字段构造子句。值本身是 dict 时按项目约定视为操作符格式（$eq/$in/$and...）。
    for key, value in filters.items():
        field = key if isinstance(key, str) else str(key)
        # 深一层的拷贝：避免把 Chroma 内部可能补写的键写回调用方的 filters。
        clauses.append({field: dict(value) if isinstance(value, Mapping) else value})

    # Step 4: 单字段直接用裸子句，语义最清晰，也便于日志里阅读。
    if len(clauses) == 1:
        return clauses[0]

    # Step 5: 多字段必须用 $and 组合（Chroma 的硬约束，见 docstring 的 Note）。
    return {"$and": clauses}


class ChromaStore(BaseVectorStore):
    """基于 ChromaDB PersistentClient 的向量库后端。

    职责：
        把 ``{id, vector, metadata}`` 记录幂等写入持久化 collection，并提供按向量检索、
        按 ID 回查、按元数据删除、清空与统计能力。

    设计原则：
        - **单一 client**：所有实例共享进程内同路径 client（模块级缓存 + 锁），规避 Rust 绑定崩溃。
        - **documents 冗余正文**：正文写进 Chroma 的 documents 列，检索时无需二次回表；
          同时 ``metadata['text']`` 保留原文，兼容上层按 metadata 读取的代码路径。
        - **异常包装**：底层 ``chromadb.errors.*`` / Rust 异常统一包成 ``RuntimeError``，
          并在消息里带 collection 名与操作名，便于 MCP 工具层转化为友好错误。

    Attributes:
        collection: 底层 ``chromadb.api.models.Collection.Collection`` 对象。
            **上层 DataService / tools 直接用它做 ``collection.get(where=...)``**，
            本类刻意不封装 get_all / get_by_metadata（规格 8.9 第 8 条）。
        collection_name: 当前绑定的 collection 名（解析链见 ``__init__``）。
        persist_directory: 持久化目录的绝对路径（已经 ``resolve_path`` + ``mkdir``）。

    Example:
        >>> store = ChromaStore(settings, collection_name="knowledge_hub")  # doctest: +SKIP
        >>> store.upsert([{"id": "c1", "vector": [0.1, 0.2],
        ...                "metadata": {"text": "RAG 简介", "tags": ["rag", "mcp"]}}])
        >>> hits = store.query([0.1, 0.2], top_k=1)
        >>> hits[0]["id"]
        'c1'

    Note:
        构造本类会**创建目录并可能创建新 collection**（``get_or_create_collection``），
        属于有副作用的初始化；无持久化需求的单元测试请把 ``persist_directory`` 指到 tmp 目录。
    """

    def __init__(self, settings: Settings | None = None, **kwargs: Any) -> None:
        """解析配置、准备目录并绑定 collection。

        Args:
            settings: 完整 ``Settings`` 对象；None 时回退到模块内默认值（依赖注入降级路径）。
            **kwargs: 支持 ``collection_name``（覆盖配置）、``persist_directory``（覆盖配置，
                主要给测试与多知识库场景用）。其余键被忽略。

        Returns:
            无（构造器）。

        Raises:
            RuntimeError: Chroma client 创建失败、collection 名非法、目录不可写时。
            OSError: ``persist_directory`` 的 mkdir 失败时（权限/磁盘满）。

        Note:
            collection 名解析链严格按规格 8.5：``kwargs['collection_name']`` →
            ``settings.vector_store.collection_name`` → ``"knowledge_hub"``。
        """
        # Step 1: 保存 settings 供后续可能的扩展使用（当前只在构造期消费）。
        self._settings = settings

        # Step 2: collection 名解析——显式 kwarg 优先，其次配置，最后兜底常量。
        configured_name = (
            settings.vector_store.collection_name
            if settings is not None and getattr(settings, "vector_store", None) is not None
            else None
        )
        collection_name = kwargs.get("collection_name") or configured_name or DEFAULT_COLLECTION_NAME
        self._collection_name: str = str(collection_name)

        # Step 3: 持久化目录解析——相对路径必须经 resolve_path 锚定仓库根，保证 CWD 无关。
        configured_directory = (
            settings.vector_store.persist_directory
            if settings is not None and getattr(settings, "vector_store", None) is not None
            else None
        )
        raw_directory = (
            kwargs.get("persist_directory") or configured_directory or DEFAULT_PERSIST_DIRECTORY
        )
        self._persist_directory: Path = resolve_path(raw_directory)

        # Step 4: 目录先行创建：Chroma 的 PersistentClient 不会替我们建父目录，Windows 下会直接报错。
        self._persist_directory.mkdir(parents=True, exist_ok=True)

        # Step 5: 取（或建）共享 client；这里的行为受模块级锁保护，可安全被线程池并发调用。
        self._client = _get_or_create_client(self._persist_directory)

        # Step 6: 绑定 collection。度量固定 cosine（见 _COLLECTION_METADATA 的说明）。
        try:
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata=dict(_COLLECTION_METADATA),
            )
        except Exception as exc:  # noqa: BLE001 - 非法名/磁盘/绑定错误统一包成 RuntimeError
            raise RuntimeError(
                f"Failed to open Chroma collection '{self._collection_name}' "
                f"at '{self._persist_directory}': {exc}"
            ) from exc

        logger.debug(
            "ChromaStore ready: collection=%s path=%s",
            self._collection_name,
            self._persist_directory,
        )

    # ------------------------------------------------------------------
    # 属性暴露
    # ------------------------------------------------------------------

    @property
    def collection(self) -> Any:
        """底层 Chroma collection 对象（上层直接调 ``get`` / ``count`` 等原生 API）。

        Args:
            无（属性访问）。

        Returns:
            ``chromadb`` 的 Collection 实例。

        Raises:
            无。访问属性本身不做任何 IO。

        Note:
            规格 8.5 要求本类**暴露** ``.collection``：DataService 的全量读取、
            Dashboard 的统计都直接用它，避免我们在 libs 层复制一份 Chroma 的能力。
        """
        # 直接返回持有对象：每次访问返回同一个引用，上层可放心缓存。
        return self._collection

    @property
    def collection_name(self) -> str:
        """当前绑定的 collection 名。

        Args:
            无（属性访问）。

        Returns:
            collection 名字符串。

        Raises:
            无。
        """
        return self._collection_name

    @property
    def persist_directory(self) -> Path:
        """持久化目录的绝对路径。

        Args:
            无（属性访问）。

        Returns:
            已 resolve 的 ``Path``。

        Raises:
            无。
        """
        return self._persist_directory

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def upsert(
        self,
        records: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """把一批记录幂等写入 collection（同 id 覆盖写）。

        Args:
            records: 记录列表，每项 ``{"id": str, "vector": List[float], "metadata": dict}``。
            trace: 可选 ``TraceContext``；本层不埋点（阶段埋点由 VectorUpserter 负责）。
            **kwargs: 预留，当前未使用。

        Returns:
            None。

        Raises:
            ValueError: 记录为空或字段非法时（由 :meth:`validate_records` 抛出）。
            RuntimeError: Chroma 写入失败时（维度不符、元数据非法、磁盘错误……）。

        Note:
            documents 列写入 ``metadata['text']``，缺失时退化为 ``id``：这保证检索结果
            一定能拿到非空 ``text``，而不必区分"有没有 documents"。
        """
        # Step 1: 统一校验/规范化。返回的是新 dict，下面按列拆解不会污染调用方数据。
        validated = self.validate_records(records)

        # Step 2: 四列并行组装——Chroma 的 upsert 要求 ids/embeddings/metadatas/documents 等长且对齐。
        ids: list[str] = []
        embeddings: list[list[float]] = []
        metadatas: list[dict[str, Any]] = []
        documents: list[str] = []

        for record in validated:
            record_id = record["id"]
            metadata = record["metadata"]

            ids.append(record_id)
            embeddings.append(record["vector"])
            # 元数据先清洗再入列：Chroma 只收标量，这里是唯一的"形态归一化"入口。
            metadatas.append(_sanitize_metadata(metadata))

            # Step 3: documents 存 metadata['text']；非字符串/空串时退化用 id，保证非空。
            text = metadata.get("text")
            documents.append(text if isinstance(text, str) and text else record_id)

        # Step 4: 一次性批量 upsert。按 id 覆盖写是 Chroma 的原生语义，因此天然幂等。
        try:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents,
            )
        except Exception as exc:  # noqa: BLE001 - 底层异常类型不稳定，统一包装
            raise RuntimeError(
                f"Chroma upsert failed for collection '{self._collection_name}': {exc}"
            ) from exc

        logger.debug(
            "Upserted %d records into '%s'", len(ids), self._collection_name
        )

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------

    def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """按向量相似度检索 top_k 条记录（cosine 距离换算成 [0,1] 分数）。

        Args:
            vector: 查询向量，维度必须与库内向量一致。
            top_k: 返回条数上限，正整数，默认 10。
            filters: 元数据过滤条件；None/空表示不过滤。
            trace: 可选 ``TraceContext``；本层不埋点。
            **kwargs: 预留，当前未使用。

        Returns:
            记录列表，每项 ``{"id": str, "score": float, "metadata": dict, "text": str}``，
            按 ``score`` 降序。空库返回 ``[]``。

        Raises:
            ValueError: 查询向量非法或 ``top_k`` 非正整数时。
            RuntimeError: Chroma 检索失败时（维度不匹配、where 语法非法……）。

        Note:
            分数换算 ``score = max(0.0, 1.0 - distance / 2.0)``：cosine 距离 0 表示完全相同
            → 1.0 分；距离 2 表示完全相反 → 0.0 分。distance 为 None（理论上不会发生）
            时保守取 0.0 分，宁可排序靠后也不要伪造高分。
        """
        # Step 1: 入参校验。top_k 一并校验，避免 n_results=0 让 Chroma 抛底层错误。
        self.validate_query_vector(vector, top_k)

        # Step 2: filters → where 子句。空过滤返回 None，Chroma 视作不过滤。
        where = _build_where_clause(filters)

        # Step 3: 执行检索。query_embeddings 必须是"批量"形态，所以用 [vector] 包一层。
        try:
            raw = self._collection.query(
                query_embeddings=[list(vector)],
                n_results=top_k,
                where=where,
                include=["metadatas", "distances", "documents"],
            )
        except Exception as exc:  # noqa: BLE001 - 维度/语法/存储异常统一包装
            raise RuntimeError(
                f"Chroma query failed for collection '{self._collection_name}': {exc}"
            ) from exc

        # Step 4: 展平嵌套结果并换算分数。
        results = self._format_query_result(raw)

        logger.debug(
            "Queried '%s': top_k=%s filters=%s -> %d hits",
            self._collection_name,
            top_k,
            filters,
            len(results),
        )
        return results

    def _format_query_result(self, raw: Mapping[str, Any]) -> list[dict[str, Any]]:
        """把 Chroma 的嵌套查询结果展平成统一记录列表。

        Args:
            raw: ``collection.query(...)`` 的原始返回，各列外层都套了一层"每个查询向量一组"。

        Returns:
            ``[{"id", "score", "metadata", "text"}]``，按 score 降序。

        Raises:
            无。缺失的列/元素一律按空值处理（空库时 Chroma 返回 ``[[]]``）。

        Note:
            取 ``[0]`` 是因为本项目每次只查一个向量；``documents`` 可能为 None（老版本
            或 include 行为差异），因此文本回退链是 documents → metadata['text'] → ""。
        """
        # Step 1: 逐列取第 0 组，并对 None 做兜底（空库/异常版本都可能返回 None）。
        ids_group = (raw.get("ids") or [[]])[0] or []
        metadata_group = (raw.get("metadatas") or [[]])[0] or []
        document_group = (raw.get("documents") or [[]])[0] or []
        distance_group = (raw.get("distances") or [[]])[0] or []

        results: list[dict[str, Any]] = []
        # Step 2: 以 ids 为主轴遍历（其余列理论上等长，但仍逐个做越界保护）。
        for position, record_id in enumerate(ids_group):
            metadata = (
                dict(metadata_group[position])
                if position < len(metadata_group) and metadata_group[position]
                else {}
            )

            # Step 3: 文本回退链：documents 优先 → metadata['text'] → 空串。
            document = document_group[position] if position < len(document_group) else None
            if isinstance(document, str) and document:
                text = document
            else:
                fallback_text = metadata.get("text")
                text = fallback_text if isinstance(fallback_text, str) else ""

            # Step 4: 距离换算成分数。distance 缺失时保守取 0.0。
            distance = distance_group[position] if position < len(distance_group) else None
            if isinstance(distance, bool) or not isinstance(distance, (int, float)):
                score = 0.0
            else:
                score = max(0.0, 1.0 - float(distance) / 2.0)

            results.append(
                {
                    "id": record_id,
                    "score": score,
                    "metadata": metadata,
                    "text": text,
                }
            )

        # Step 5: 显式按分数降序排序。Chroma 已按距离升序返回，这里只是把契约钉死，
        # 防止不同版本/不同度量下顺序语义漂移。
        results.sort(key=lambda item: item["score"], reverse=True)
        return results

    # ------------------------------------------------------------------
    # 删除 / 清空 / 回查 / 统计
    # ------------------------------------------------------------------

    def delete(self, ids: list[str], trace: Any | None = None, **kwargs: Any) -> None:
        """按 ID 删除记录。

        Args:
            ids: 待删除主键列表；空列表视为调用错误。
            trace: 可选 ``TraceContext``；本层不埋点。
            **kwargs: 预留，当前未使用。

        Returns:
            None。

        Raises:
            ValueError: ``ids`` 不是列表或为空列表时。
            RuntimeError: Chroma 删除失败时。

        Note:
            删除不存在的 id 是幂等的（Chroma 不报错），因此本方法不区分"删掉了 0 条"。
        """
        # Step 1: 空列表一律视为错误——静默成功会让"按文件删除"的上层以为已经清干净。
        if not isinstance(ids, list):
            raise ValueError(f"ids must be a list, got {type(ids).__name__}")
        if not ids:
            raise ValueError("ids must not be empty")

        # Step 2: 统一转 str，Chroma 的 id 列只接受字符串。
        str_ids = [str(record_id) for record_id in ids]

        # Step 3: 执行删除并包装异常。
        try:
            self._collection.delete(ids=str_ids)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Chroma delete failed for collection '{self._collection_name}': {exc}"
            ) from exc

        logger.debug("Deleted %d ids from '%s'", len(str_ids), self._collection_name)

    def delete_by_metadata(self, filter_dict: dict[str, Any]) -> int:
        """删除所有匹配元数据条件的记录，并返回删除条数。

        Args:
            filter_dict: 元数据过滤条件，``{字段: 值}``；值可以是操作符 dict。

        Returns:
            实际删除的记录条数（0 表示没有匹配项）。

        Raises:
            ValueError: ``filter_dict`` 不是 mapping 或为空（空条件会删光整个 collection）。
            RuntimeError: Chroma 读/删失败时。

        Note:
            先 ``get`` 拿 id 再 ``delete``：Chroma 的 ``delete(where=...)`` 在不同版本上
            支持度不一致，两步走能稳定返回"删了几条"，也是规格 8.5 指定的实现方式。
        """
        # Step 1: 空过滤是"删库"级别的误操作，必须显式拒绝而不是当作"删全部"。
        if not isinstance(filter_dict, Mapping):
            raise ValueError(
                f"filter_dict must be a mapping, got {type(filter_dict).__name__}"
            )
        if not filter_dict:
            raise ValueError("filter_dict must not be empty")

        # Step 2: 复用同一套 where 构造逻辑，保证与 query 的过滤语义完全一致。
        where = _build_where_clause(filter_dict)

        try:
            # Step 3: include=[] 只要 id，不拉取正文与元数据（大 collection 上差别很明显）。
            matched = self._collection.get(where=where, include=[])
            matched_ids = list(matched.get("ids") or [])
            if not matched_ids:
                # 没有命中就提前返回 0，省掉一次空的 delete 调用。
                return 0

            # Step 4: 按 id 精确删除，返回条数以 get 的结果为准（避免依赖底层返回值语义）。
            self._collection.delete(ids=matched_ids)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Chroma delete_by_metadata failed for collection "
                f"'{self._collection_name}': {exc}"
            ) from exc

        logger.debug(
            "Deleted %d records by metadata %s from '%s'",
            len(matched_ids),
            filter_dict,
            self._collection_name,
        )
        return len(matched_ids)

    def clear(self, collection_name: str | None = None, **kwargs: Any) -> None:
        """清空 collection（删表后按同名重建）。

        Args:
            collection_name: 目标 collection；None 表示当前实例绑定的那个。
            **kwargs: 预留，当前未使用。

        Returns:
            None。

        Raises:
            RuntimeError: 删除或重建失败时。

        Note:
            ``delete_collection`` + ``get_or_create_collection`` 是 Chroma 上最高效的清空方式
            （逐条 delete 在万级数据上会非常慢）。目标等于当前绑定的 collection 时，
            会顺手刷新 ``self._collection``，否则旧对象指向已删除的表，后续调用全部报错。
        """
        target_name = collection_name or self._collection_name

        try:
            # Step 1: 先删。collection 不存在时不应该让 clear 失败（幂等语义），因此只记 debug。
            try:
                self._client.delete_collection(target_name)
            except Exception as exc:  # noqa: BLE001 - NotFound 等在这里都属于"已清空"
                logger.debug(
                    "delete_collection('%s') raised %s; continuing",
                    target_name,
                    exc,
                )

            # Step 2: 立刻按同名重建空 collection，恢复 cosine 度量。
            recreated = self._client.get_or_create_collection(
                name=target_name,
                metadata=dict(_COLLECTION_METADATA),
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Chroma clear failed for collection '{target_name}': {exc}"
            ) from exc

        # Step 3: 仅当清的就是当前绑定的表时才替换引用——清别的表不该偷偷改本实例的绑定。
        if target_name == self._collection_name:
            self._collection = recreated

        logger.info("Cleared Chroma collection '%s'", target_name)

    def get_by_ids(
        self, ids: list[str], trace: Any | None = None, **kwargs: Any
    ) -> list[dict[str, Any]]:
        """按 ID 批量回查记录，输出顺序与输入严格一致。

        Args:
            ids: 待回查主键列表（允许重复）。
            trace: 可选 ``TraceContext``；本层不埋点。
            **kwargs: 预留，当前未使用。

        Returns:
            与 ``ids`` 等长的列表，每项 ``{"id", "text", "metadata"}``；
            **未命中的位置是空 dict ``{}``**。

        Raises:
            ValueError: ``ids`` 不是列表时。
            RuntimeError: Chroma 读取失败时。

        Note:
            这是 SparseRetriever 的核心依赖（规格 8.5 / 9.5.2）：BM25 命中后按分数顺序
            把 chunk_id 交给本方法回查正文，任何顺序偏差都会让正文与分数错配。
            Chroma 的 ``get(ids=...)`` 实测**不保证返回顺序**，因此这里必须自行建映射重排。
        """
        # Step 1: 容器校验；空列表直接返回空列表（"什么都不用查"是合法请求）。
        if not isinstance(ids, list):
            raise ValueError(f"ids must be a list, got {type(ids).__name__}")
        if not ids:
            return []

        # Step 2: 统一转 str 后查询；documents 与 metadatas 一次拿全，避免 N 次往返。
        str_ids = [str(record_id) for record_id in ids]
        try:
            raw = self._collection.get(
                ids=str_ids, include=["metadatas", "documents"]
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Chroma get_by_ids failed for collection "
                f"'{self._collection_name}': {exc}"
            ) from exc

        # Step 3: 建立 id → 记录 的 O(1) 映射（这也是"顺序无关"的关键一步）。
        metadata_group = raw.get("metadatas") or []
        document_group = raw.get("documents") or []
        found: dict[str, dict[str, Any]] = {}
        for position, record_id in enumerate(raw.get("ids") or []):
            metadata = (
                dict(metadata_group[position])
                if position < len(metadata_group) and metadata_group[position]
                else {}
            )
            document = document_group[position] if position < len(document_group) else None
            if isinstance(document, str) and document:
                text = document
            else:
                fallback_text = metadata.get("text")
                text = fallback_text if isinstance(fallback_text, str) else ""

            found[record_id] = {"id": record_id, "text": text, "metadata": metadata}

        # Step 4: 按输入顺序重排；未命中的位置返回空 dict，长度与顺序都和输入对齐。
        return [found.get(str(record_id), {}) for record_id in ids]

    def get_collection_stats(self) -> dict[str, Any]:
        """返回 collection 的统计信息。

        Args:
            无。

        Returns:
            ``{"count": int, "name": str, "metadata": dict}``。
            ``metadata`` 在 Chroma 返回 None 时降级为空 dict。

        Raises:
            RuntimeError: 读取 count / metadata 失败时。

        Note:
            Dashboard 的"知识库规模"卡片与工具层的健康检查都消费本方法，
            因此这里刻意只做轻量读取，不触发任何向量扫描。
        """
        try:
            # Step 1: count 是唯一需要实时计算的字段（Chroma 内部走元数据统计，开销很小）。
            count = int(self._collection.count())
            # Step 2: name/metadata 直接取 collection 自带属性。
            metadata = dict(self._collection.metadata or {})
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Chroma get_collection_stats failed for collection "
                f"'{self._collection_name}': {exc}"
            ) from exc

        return {
            "count": count,
            "name": self._collection_name,
            "metadata": metadata,
        }

    # ------------------------------------------------------------------
    # 兼容别名：让 "_sanitize_metadata" / "_build_where_clause" 既能模块级 import，
    # 也能通过实例访问（测试与子类常按其中一种方式调用）。两者指向同一函数对象。
    # ------------------------------------------------------------------
    _sanitize_metadata = staticmethod(_sanitize_metadata)
    _build_where_clause = staticmethod(_build_where_clause)
