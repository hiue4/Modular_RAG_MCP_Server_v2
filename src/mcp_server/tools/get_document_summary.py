"""工具 3：``get_document_summary``——按文档 ID 汇总一份文档的元信息与摘要。

为什么存在这个模块
------------------
检索返回的是一条条 chunk，模型看到的是"片段"，很容易答得断章取义。当用户问"这篇文档讲
什么 / 有哪些文档提到 X"时，需要的是**文档级**视图：标题、来源、chunk 数、摘要、标签。
本工具把散落在 ChromaDB 里的同一文档的全部 chunk 聚合成一份 Markdown 摘要。

它在整条流水线中的位置：属于 MCP 工具层（协议层之下），只读 ChromaDB；不参与检索排序，
也不调用 LLM（摘要来自摄取阶段 Transform 写入的 ``metadata["summary"]``，缺失时才回退到
正文预览）。

设计原则：
- **两级查找**：先按 ``where={"source_ref": doc_id}`` 精确查（摄取侧写入的文档 ID），
  未命中再全量 ``get()`` 后按 ``chunk_id`` 前缀/包含匹配——兼容早期未写 ``source_ref``
  的数据，也兼容用户直接传 chunk_id 的场景。
- **四级标题回退**：``metadata["title"]`` → 正文首个 ``# `` 标题 → 源文件名 Title Case
  → "Untitled Document"。任何一条数据都能给出一个像样的标题。
- **只读、不建集合**：集合不存在时抛 ``DocumentNotFoundError``（友好提示），
  绝不用 ``get_or_create_collection`` 在磁盘上凭空造集合。
- **阻塞 I/O 丢线程池**：Chroma 的 ``get()`` 是同步调用，且全量匹配可能扫很多行。

注意事项：
- **性能**：策略 2 会 ``get()`` 整个集合。数据量大时应让客户端传真实 ``doc_id``
  （策略 1 命中即可），这里的全量扫描是"找不到就兜底"的最后手段，日志里会记 debug。
- 内部 metadata 字段必须从展示中剔除（``source_ref`` / ``chunk_index`` / ``text`` 等），
  否则输出里会出现一坨对用户无意义的内部键。
- 本模块顶层不 import chromadb：依赖缺失不影响 Server 启动，调用时才 import。
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp import types

from src.core.settings import Settings, load_settings, resolve_path
from src.observability.logger import get_logger

if TYPE_CHECKING:  # 仅类型检查期导入，避免与协议层形成运行期循环
    from src.mcp_server.protocol_handler import ProtocolHandler

logger = get_logger("modular-rag.mcp.tools.document_summary")

TOOL_NAME = "get_document_summary"

TOOL_DESCRIPTION = (
    "Get a document-level summary for one ingested document: title, source path, chunk count, "
    "summary text, tags and additional metadata. Use it when the user asks what a specific "
    "document is about, or after `query_knowledge_hub` returned chunks and you need the whole "
    "document's context. `doc_id` is the document id (the `source_ref` of its chunks); a chunk "
    "id prefix also works."
)

TOOL_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "doc_id": {
            "type": "string",
            "description": (
                "Document id to summarize (e.g. 'doc_ab12cd34ef56gh78'). "
                "A chunk id or a chunk-id prefix is also accepted."
            ),
        },
        "collection": {
            "type": "string",
            "description": (
                "Collection to search in. Omit to use the default collection from "
                "config/settings.yaml (`vector_store.collection_name`)."
            ),
        },
    },
    "required": ["doc_id"],
}

# 展示时必须剔除的内部 metadata 键：这些字段要么是我们自己的寻址信息，要么是正文/摘要的
# 重复副本，展示出来只会让"Additional Metadata"变成一坨噪音。
_INTERNAL_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "source_ref",
        "chunk_index",
        "start_offset",
        "end_offset",
        "offsets",
        "text",
        "title",
        "summary",
        "tags",
        "source_path",
        "source",
        "chunk_id",
        "doc_id",
        "images",
        "image_captions",
    }
)

# 标题回退的第二级：只看正文前 10 行找 Markdown 一级标题（再往后通常是正文，不该当标题）。
_TITLE_SCAN_LINES = 10


@dataclass
class DocumentSummary:
    """一份文档的聚合摘要（供 ``format_response`` 渲染与测试断言）。

    Attributes:
        doc_id: 调用方传入的文档 ID（回显，便于对上号）。
        title: 文档标题（四级回退后的结果，永远非空）。
        summary: 摘要文本；无 ``metadata["summary"]`` 时是正文预览。
        tags: 标签列表（``metadata["tags"]`` + 大写 ``doc_type``），去重保序。
        source_path: 源文件路径（``metadata["source_path"]``）；缺失时为 None。
        chunk_count: 命中的 chunk 条数。
        metadata: 过滤掉内部键后的附加 metadata（可能为空 dict）。

    Example:
        >>> summary = DocumentSummary(
        ...     doc_id="doc_ab12", title="Demo", summary="A demo document.",
        ...     tags=["PDF"], source_path="documents/demo.pdf", chunk_count=3,
        ... )
        >>> summary.chunk_count
        3
    """

    doc_id: str
    title: str
    summary: str
    tags: list[str] = field(default_factory=list)
    source_path: str | None = None
    chunk_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict（供测试与潜在的结构化输出使用）。

        Args:
            无。

        Returns:
            含全部字段的 dict；``tags`` / ``metadata`` 为浅拷贝。

        Raises:
            无。
        """
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "summary": self.summary,
            "tags": list(self.tags),
            "source_path": self.source_path,
            "chunk_count": self.chunk_count,
            "metadata": dict(self.metadata),
        }


class DocumentNotFoundError(LookupError):
    """按 ``doc_id`` 找不到文档时抛出。

    为什么继承 ``LookupError``：这是"查不到东西"的语义（与 ``KeyError``/``IndexError``
    同族），调用方可以用一个 ``except LookupError`` 兜住所有"没找到"的场景；
    而参数格式错误仍然是 ``ValueError``，两者不应混为一谈。
    """


@dataclass
class _ChunkRow:
    """内部使用的 chunk 扁平记录（把 Chroma 的列式返回转成行式）。

    Attributes:
        chunk_id: 向量 ID（即 chunk_id；BM25 侧已对齐同一 ID）。
        text: 正文（Chroma ``documents`` 列）。
        metadata: chunk metadata（可能为空 dict）。

    Note:
        Chroma 的 ``get()`` 返回 ``{"ids": [...], "documents": [...], "metadatas": [...]}``
        三列，逐行 zip 后处理才不容易因缺列而错位；本类就是这个中间形态。
    """

    chunk_id: str
    text: str
    metadata: dict[str, Any]


class GetDocumentSummaryTool:
    """按文档 ID 汇总元信息与摘要的工具实现（持有惰性创建的 Chroma client）。

    职责：
        1. 定位文档的全部 chunk（两级策略：``source_ref`` 精确查 → 全量前缀匹配）；
        2. 按 ``chunk_index`` 排序，取首 chunk 作为主要信息来源；
        3. 提取标题 / 摘要 / 标签，过滤内部 metadata；
        4. 渲染成 Markdown。

    设计原则：
        - **client 惰性缓存**：``_chroma_client`` 进程内只建一次（SQLite 文件句柄昂贵）。
        - **失败可解释**：找不到文档/集合都抛 ``DocumentNotFoundError``，消息里带
          doc_id、集合名与可用集合列表。
        - **纯只读**：只调用 ``list_collections`` / ``get_collection`` / ``get``。

    Attributes:
        _settings: 配置对象；None 表示首次使用时加载。
        _summary_max_length: 摘要预览的最大字符数（默认 500，规格 10.6）。
        _chroma_client: Chroma PersistentClient 缓存。
        _client_lock: client 创建锁（``asyncio.to_thread`` 可能并发进入）。

    Example:
        >>> tool = GetDocumentSummaryTool()  # doctest: +SKIP
        >>> summary = tool.get_document_summary("doc_ab12cd34ef56gh78")  # doctest: +SKIP
        >>> summary.title  # doctest: +SKIP
        'Demo Document'

    Note:
        构造本类不做 I/O；配置/连接都在首次调用时按需建立。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        summary_max_length: int = 500,
    ) -> None:
        """构造工具实例（不读盘、不建连接）。

        Args:
            settings: 可选配置对象；None 表示首次需要时 ``load_settings()``。
            summary_max_length: 摘要预览截断长度；必须为正数，否则回退到 500。

        Returns:
            None。

        Raises:
            无。非法长度不抛异常（工具不该因为一个展示参数而不可用），
            而是静默回退到默认值并记 warning。

        Note:
            默认 500 与规格 10.6 一致：太短读不出主题，太长会挤占模型上下文。
        """
        # Step 1: 保存配置引用（延迟加载，构造零 I/O）。
        self._settings: Settings | None = settings

        # Step 2: 展示参数做下限保护——0 或负数会让摘要永远为空，属于无意义配置。
        if summary_max_length <= 0:
            logger.warning(
                "summary_max_length=%s is invalid, falling back to 500", summary_max_length
            )
            summary_max_length = 500
        self._summary_max_length: int = summary_max_length

        # Step 3: Chroma client 缓存与创建锁。
        self._chroma_client: Any | None = None
        self._client_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Chroma 访问
    # ------------------------------------------------------------------

    def _get_chroma_client(self) -> Any:
        """取（或惰性创建）Chroma PersistentClient。

        Args:
            无。

        Returns:
            ``chromadb.PersistentClient`` 实例。

        Raises:
            ImportError: 未安装 chromadb 时。
            OSError: 持久化目录不可创建时。
            SettingsError: 配置非法且构造时未注入 settings 时。

        Note:
            与 ``list_collections`` 保持同一套参数（``anonymized_telemetry=False`` /
            ``allow_reset=True``）：同一进程里不同组件的 Chroma 配置不一致会导致
            "有的地方能建集合、有的地方不能"的诡异行为。
        """
        with self._client_lock:
            # Step 1: 双检——已建则复用，避免重复打开同一个 SQLite 文件。
            if self._chroma_client is not None:
                return self._chroma_client

            # Step 2: 延迟 import 重依赖（chromadb 只在真正查询时加载）。
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            # Step 3: 配置缺省加载。
            if self._settings is None:
                self._settings = load_settings()

            # Step 4: 目录必须存在，否则 PersistentClient 会抛底层 SQLite 错误。
            persist_dir = resolve_path(self._settings.vector_store.persist_directory)
            persist_dir.mkdir(parents=True, exist_ok=True)

            # Step 5: 建 client 并缓存。
            self._chroma_client = chromadb.PersistentClient(
                path=str(persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
            )
            logger.info("Chroma client initialized for document summary: %s", persist_dir)
            return self._chroma_client

    def _default_collection(self) -> str:
        """返回缺省集合名（``settings.vector_store.collection_name``）。

        Args:
            无。

        Returns:
            集合名。

        Raises:
            SettingsError: 配置非法时（由 ``load_settings`` 抛出）。

        Note:
            本工具的缺省集合刻意取**配置值**而不是字面量 "default"：摘要工具必须指向
            真实有数据的集合，否则每次调用都是"找不到"。这与 ``query_knowledge_hub``
            的工具契约（``default_collection="default"``，规格 10.4）不同，是刻意的。
        """
        if self._settings is None:
            self._settings = load_settings()
        return self._settings.vector_store.collection_name

    def _get_collection(self, collection: str) -> Any:
        """按名字取集合对象（不存在时给出可操作错误）。

        Args:
            collection: 集合名。

        Returns:
            Chroma ``Collection`` 对象。

        Raises:
            DocumentNotFoundError: 集合不存在时；消息里带可用集合列表。

        Note:
            先用 ``list_collections()`` 判存在性，再 ``get_collection``：直接
            ``get_collection`` 在集合缺失时抛的是底层 ``InvalidCollectionException``，
            错误信息对用户不友好；而 ``get_or_create_collection`` 会**在磁盘上建空集合**，
            对纯读工具是不可接受的副作用。
        """
        client = self._get_chroma_client()

        # Step 1: 列出全部集合名（兼容 list_collections 返回对象或字符串的两种版本）。
        available = [getattr(item, "name", None) or str(item) for item in client.list_collections()]

        # Step 2: 不存在就直接报错，并告诉用户有哪些可用集合。
        if collection not in available:
            hint = ", ".join(sorted(available)) or "<none>"
            raise DocumentNotFoundError(
                f"Collection '{collection}' does not exist. Available collections: {hint}. "
                "Ingest documents first (scripts/ingest.py) or pass a valid collection name."
            )

        # Step 3: 存在则取对象（此时不会抛"集合不存在"类错误）。
        return client.get_collection(name=collection)

    # ------------------------------------------------------------------
    # 文档定位与字段提取
    # ------------------------------------------------------------------

    def get_document_summary(
        self, doc_id: str, collection: str | None = None
    ) -> DocumentSummary:
        """聚合一份文档的摘要（同步阻塞，调用方负责丢线程池）。

        Args:
            doc_id: 文档 ID；也接受 chunk_id 或其前缀（见两级查找）。
            collection: 目标集合名；None 表示 ``settings.vector_store.collection_name``。

        Returns:
            :class:`DocumentSummary`，``chunk_count`` 为命中的 chunk 数。

        Raises:
            ValueError: ``doc_id`` 为空/全空白/非字符串时。
            DocumentNotFoundError: 集合不存在，或集合里没有任何 chunk 属于该文档时。

        Note:
            本方法是"纯同步"的：不做任何 ``await``，因此可以被 ``asyncio.to_thread``
            直接调用，也可以被脚本/测试直接调用（无需事件循环）。
        """
        # Step 1: 参数校验——空 ID 会匹配到"所有 chunk"，必须拦住。
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("doc_id must be a non-empty string")
        normalized_doc_id = doc_id.strip()

        # Step 2: 解析集合并取集合对象（不存在时抛 DocumentNotFoundError）。
        effective_collection = collection or self._default_collection()
        chroma_collection = self._get_collection(effective_collection)

        # Step 3: 两级查找定位该文档的全部 chunk。
        rows = self._find_document_chunks(normalized_doc_id, chroma_collection, effective_collection)

        # Step 4: 按 chunk_index 排序——"首 chunk" 是标题/摘要回退的主要来源，顺序必须稳定。
        rows.sort(key=_chunk_order_key)

        # Step 5: 逐字段提取并组装（每个字段都有自己的回退链）。
        merged_metadata = self._merge_metadata(rows)
        summary = DocumentSummary(
            doc_id=normalized_doc_id,
            title=self._extract_title(rows, merged_metadata),
            summary=self._extract_summary(rows),
            tags=self._extract_tags(rows, merged_metadata),
            source_path=_first_non_empty(merged_metadata.get("source_path")),
            chunk_count=len(rows),
            metadata=self._filter_metadata(merged_metadata),
        )
        logger.info(
            "Document summary built: doc_id=%s collection=%s chunks=%d title=%r",
            normalized_doc_id,
            effective_collection,
            summary.chunk_count,
            summary.title,
        )
        return summary

    def _find_document_chunks(
        self, doc_id: str, chroma_collection: Any, collection_name: str
    ) -> list[_ChunkRow]:
        """定位文档的全部 chunk（策略 1 精确查 → 策略 2 全量前缀匹配）。

        Args:
            doc_id: 已规范化的文档 ID（非空、已 strip）。
            chroma_collection: Chroma Collection 对象。
            collection_name: 集合名（仅用于错误信息）。

        Returns:
            该文档的 chunk 行列表（未排序）——至少一条，否则抛异常。

        Raises:
            DocumentNotFoundError: 两种策略都未命中时；消息含 doc_id、集合名与提示。

        Note:
            策略 2 会全量读取集合（内存与耗时随集合规模线性增长），因此只在策略 1 未命中
            时执行，并记 debug 日志便于发现"客户端总是传错 ID"的模式。
        """
        # Step 1（策略 1）：按 source_ref 精确查——摄取侧把父文档 ID 写进了每个 chunk。
        rows: list[_ChunkRow] = []
        try:
            raw = chroma_collection.get(
                where={"source_ref": doc_id},
                include=["documents", "metadatas"],
            )
            rows = self._normalize_get_result(raw)
        except Exception as exc:  # noqa: BLE001 - 旧数据/旧版本可能不支持 where 过滤
            # 过滤条件不合法（例如集合里根本没有 source_ref 字段）时不让查询失败，
            # 直接进入策略 2 的全量兜底。
            logger.debug("source_ref lookup failed for doc_id=%s: %s", doc_id, exc)
            rows = []

        if rows:
            return rows

        # Step 2（策略 2）：全量读取后按 chunk_id 前缀/包含匹配。
        logger.debug(
            "source_ref lookup missed for doc_id=%s in collection=%s, falling back to full scan",
            doc_id,
            collection_name,
        )
        raw_all = chroma_collection.get(include=["documents", "metadatas"])
        all_rows = self._normalize_get_result(raw_all)

        # chunk_id 形如 "{doc_id}_{index:04d}_{hash8}"：前缀匹配即"属于该文档"，
        # 包含匹配则兼容用户直接粘贴了完整 chunk_id（或中间截图丢字）的情况。
        matched = [
            row
            for row in all_rows
            if row.chunk_id.startswith(doc_id) or doc_id in row.chunk_id
        ]

        # Step 3: 仍然没有 → 文档不存在（或数据没摄取成功），给出可操作的错误。
        if not matched:
            raise DocumentNotFoundError(
                f"Document '{doc_id}' was not found in collection '{collection_name}'. "
                "Check the doc_id (or chunk_id), or run scripts/ingest.py to ingest the "
                "document first."
            )
        return matched

    @staticmethod
    def _normalize_get_result(raw: Any) -> list[_ChunkRow]:
        """把 Chroma ``get()`` 的列式返回转成行式记录列表。

        Args:
            raw: ``collection.get(...)`` 的返回值（dict，可能缺列或为 None）。

        Returns:
            :class:`_ChunkRow` 列表；``ids`` 为空时返回空列表。

        Raises:
            无。缺列按空值补齐——宁可摘要少一两个字段，也不要因为某列缺失整个工具崩掉。

        Note:
            三列必须按 **index** 对齐而不是按值配对：Chroma 保证同一 index 属于同一行，
            但 documents/metadatas 里可能有 None（部分 upsert 没带正文）。
        """
        if not isinstance(raw, dict):
            return []

        ids = raw.get("ids") or []
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []

        # Step 1: 以 ids 为主轴逐行组装（ids 是唯一一定存在的列）。
        rows: list[_ChunkRow] = []
        for index, chunk_id in enumerate(ids):
            text = documents[index] if index < len(documents) else ""
            metadata = metadatas[index] if index < len(metadatas) else {}
            rows.append(
                _ChunkRow(
                    chunk_id=str(chunk_id),
                    text=text or "",
                    metadata=dict(metadata) if isinstance(metadata, dict) else {},
                )
            )
        return rows

    @staticmethod
    def _merge_metadata(rows: list[_ChunkRow]) -> dict[str, Any]:
        """合并全部 chunk 的 metadata（先到先得，后续只补充缺失键）。

        Args:
            rows: 已排序的 chunk 行。

        Returns:
            合并后的 dict（新对象，不与任何 row 共享引用）。

        Raises:
            无。

        Note:
            为什么先到先得：首 chunk 的 metadata 最完整（Transform 通常只在首块写 title /
            summary）；后续 chunk 只可能带来额外字段（如自定义 tags），用它补齐即可，
            不能让后面的值覆盖首块。
        """
        merged: dict[str, Any] = {}
        for row in rows:
            for key, value in row.metadata.items():
                # 已存在且非空时不覆盖：保留首 chunk 的权威值。
                if key not in merged or merged[key] in (None, "", [], {}):
                    merged[key] = value
        return merged

    def _extract_title(self, rows: list[_ChunkRow], merged_metadata: dict[str, Any]) -> str:
        """按四级优先链提取文档标题。

        Args:
            rows: 已排序的 chunk 行（至少一条）。
            merged_metadata: 合并后的 metadata（避免再逐行找 title）。

        Returns:
            非空标题字符串。四级顺序：``metadata["title"]`` → 正文前 10 行的首个
            ``# `` 标题 → 源文件名 Title Case → ``"Untitled Document"``。

        Raises:
            无。

        Note:
            第三级用文件名而不是正文第一行：没有 title 也没有 Markdown 标题的文档，
            文件名（``rag_survey_2024.pdf`` → "Rag Survey 2024"）通常仍是最有用的标识。
        """
        # 第 1 级：摄取阶段 Transform 写入的 title（最权威）。
        title = _first_non_empty(merged_metadata.get("title"))
        if title:
            return title

        # 第 2 级：正文前 10 行里的第一个 Markdown 一级标题。
        if rows:
            for line in rows[0].text.splitlines()[:_TITLE_SCAN_LINES]:
                stripped = line.strip()
                if stripped.startswith("# "):
                    heading = stripped[2:].strip()
                    if heading:
                        return heading

        # 第 3 级：源文件名 → Title Case（下划线/连字符转空格后逐词首字母大写）。
        source_path = _first_non_empty(merged_metadata.get("source_path"))
        if source_path:
            stem = Path(source_path).stem
            pretty = stem.replace("_", " ").replace("-", " ").strip()
            if pretty:
                return pretty.title()

        # 第 4 级：实在没有可用信息。
        return "Untitled Document"

    def _extract_summary(self, rows: list[_ChunkRow]) -> str:
        """按两级优先链提取摘要文本。

        Args:
            rows: 已排序的 chunk 行。

        Returns:
            摘要字符串；两级都为空时返回 ``"No summary available."``。

        Raises:
            无。

        Note:
            优先用 ``metadata["summary"]``（Transform 阶段的 LLM/规则摘要，质量最高）；
            缺失时退化为"首 chunk 跳过标题行后的正文预览"，并截断到
            ``summary_max_length``——预览只是权宜之计，不应把整篇文档塞进上下文。
        """
        # 第 1 级：任一 chunk 的 metadata["summary"]（按 chunk_index 顺序取第一个非空）。
        for row in rows:
            summary = _first_non_empty(row.metadata.get("summary"))
            if summary:
                return self._truncate(summary)

        # 第 2 级：首 chunk 正文去掉开头的标题行/空行后做预览。
        if rows:
            preview = _strip_leading_headings(rows[0].text)
            if preview:
                return self._truncate(preview)

        return "No summary available."

    def _extract_tags(
        self, rows: list[_ChunkRow], merged_metadata: dict[str, Any]
    ) -> list[str]:
        """提取标签列表（``metadata["tags"]`` + 大写 ``doc_type``）。

        Args:
            rows: 已排序的 chunk 行（用于补齐后续 chunk 带来的额外 tags）。
            merged_metadata: 合并后的 metadata。

        Returns:
            去重且保序的标签列表；没有标签时返回空列表。

        Raises:
            无。

        Note:
            ``tags`` 在摄取侧可能是 list，也可能被 Chroma 的标量清洗逻辑转成逗号串
            （Chroma 只接受标量 metadata），因此这里两种形态都要解析。
            ``doc_type`` 作为附加 tag 大写追加（如 ``PDF``），方便用户快速识别来源类型。
        """
        tags: list[str] = []

        # Step 1: 先解析合并 metadata 里的 tags（覆盖绝大多数情况）。
        tags.extend(_coerce_tags(merged_metadata.get("tags")))

        # Step 2: 再扫一遍各 chunk，补齐合并时可能被首块空值掩盖的额外 tags。
        for row in rows:
            for tag in _coerce_tags(row.metadata.get("tags")):
                if tag not in tags:
                    tags.append(tag)

        # Step 3: doc_type 大写作附加 tag（去重：同一类型只出现一次）。
        doc_type = _first_non_empty(merged_metadata.get("doc_type"))
        if doc_type and doc_type.upper() not in tags:
            tags.append(doc_type.upper())

        # Step 4: 去重保序（list(dict.fromkeys(...)) 是 Python 里最便宜的稳定去重写法）。
        return list(dict.fromkeys(tags))

    def _filter_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """剔除内部 metadata 键，只保留对用户有信息量的附加字段。

        Args:
            metadata: 合并后的 metadata。

        Returns:
            过滤后的新 dict（按 key 排序，输出稳定）。

        Raises:
            无。

        Note:
            过滤规则：命中 ``_INTERNAL_METADATA_KEYS`` 白名单黑名单，或以 ``_`` 开头
            （我们约定的私有键）。值不做类型转换——Chroma 里存的都是标量。
        """
        # Step 1: 逐键过滤，同时丢弃 None（展示 "key: None" 没有意义）。
        visible = {
            str(key): value
            for key, value in metadata.items()
            if str(key) not in _INTERNAL_METADATA_KEYS
            and not str(key).startswith("_")
            and value is not None
        }

        # Step 2: 排序输出，保证同一份文档每次渲染结果一致（便于 diff 与测试）。
        return dict(sorted(visible.items()))

    def _truncate(self, text: str) -> str:
        """把文本压成单段并截断到 ``summary_max_length``。

        Args:
            text: 原始文本（可能含多行与多余空白）。

        Returns:
            空白折叠、长度受控的单段文本；超长时以 ``…`` 结尾。

        Raises:
            无。

        Note:
            折叠空白（``" ".join(text.split())``）是刻意的：Markdown 里多行预览会破坏
            "### Summary" 段落的排版，而摘要本身不需要保留原始换行。
        """
        collapsed = " ".join(str(text).split())
        if len(collapsed) <= self._summary_max_length:
            return collapsed
        # rstrip 避免出现 "…… ." 这种标点前的空格。
        return collapsed[: self._summary_max_length].rstrip() + "…"

    # ------------------------------------------------------------------
    # 渲染与异步入口
    # ------------------------------------------------------------------

    def format_response(self, summary: DocumentSummary) -> str:
        """把摘要渲染成 Markdown。

        Args:
            summary: 已构建的文档摘要。

        Returns:
            Markdown 文本，结构为：``## Document: {title}`` → 基础信息列表 →
            ``### Summary`` → ``### Additional Metadata``（无附加字段时省略该段）。

        Raises:
            无。

        Note:
            基础信息用列表而不是表格：表格在窄屏 MCP 客户端里会折行，列表更稳。
        """
        # Step 1: 基础信息（Document ID / Source / Chunks / Tags），缺失值用 "—" 占位。
        lines: list[str] = [
            f"## Document: {summary.title}",
            "",
            f"- **Document ID**: `{summary.doc_id}`",
            f"- **Source**: `{summary.source_path or 'unknown'}`",
            f"- **Chunks**: {summary.chunk_count}",
            f"- **Tags**: {', '.join(f'`{tag}`' for tag in summary.tags) or '—'}",
            "",
            "### Summary",
            "",
            summary.summary or "No summary available.",
        ]

        # Step 2: 附加 metadata 段——只在与用户相关时出现（空则不写标题，避免空段落）。
        if summary.metadata:
            lines.extend(["", "### Additional Metadata", ""])
            for key, value in summary.metadata.items():
                lines.append(f"- **{key}**: {value}")

        return "\n".join(lines)

    async def execute(
        self, doc_id: str, collection: str | None = None
    ) -> types.CallToolResult:
        """异步入口：查摘要并直接返回 MCP ``CallToolResult``。

        Args:
            doc_id: 文档 ID（必填，由 JSON Schema 保证存在）。
            collection: 目标集合名；None 表示配置里的默认集合。

        Returns:
            ``CallToolResult``：成功时单块 TextContent（Markdown 摘要）；
            文档不存在时 ``isError=True`` 且正文以 ``## Document Not Found`` 开头。

        Raises:
            无。所有异常都转成内容块——stdio 下未捕获异常会中断会话。

        Note:
            ``DocumentNotFoundError`` 与 ``ValueError`` 分开处理：前者是"查不到"（用户应
            检查 ID / 集合），后者是"参数格式不对"（用户应改调用方式），文案不同。
        """
        try:
            # Step 1: 阻塞的 Chroma 读取丢线程池（全量兜底可能扫很多行）。
            summary = await asyncio.to_thread(self.get_document_summary, doc_id, collection)
            # Step 2: 渲染为 Markdown 并包成协议结果。
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=self.format_response(summary))],
                isError=False,
            )
        except DocumentNotFoundError as exc:
            # Step 3: 查不到——用专门的标题 + 下一步建议，而不是抛异常。
            logger.info("Document lookup failed: %s", exc)
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=(
                            "## Document Not Found\n\n"
                            f"{exc}\n\n"
                            "**Tips**\n"
                            "1. Use `list_collections` to confirm the collection name.\n"
                            "2. `doc_id` is the document id stored as the chunk's "
                            "`source_ref`; a chunk id or its prefix also works.\n"
                            "3. If the document was never ingested, run "
                            "`uv run python scripts/ingest.py <file>` first."
                        ),
                    )
                ],
                isError=True,
            )
        except ValueError as exc:
            # Step 4: 参数错误（空 doc_id）——可操作，不带堆栈。
            logger.warning("Invalid get_document_summary parameters: %s", exc)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"Invalid parameters: {exc}")],
                isError=True,
            )
        except Exception as exc:  # noqa: BLE001 - 协议边界必须兜住一切
            # Step 5: 环境类失败（未装 chromadb / 目录不可写 / 配置非法）——通用内部错误，
            # 细节只进 stderr 日志。
            logger.exception("get_document_summary failed: %s", exc)
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=(
                            "Internal server error while building the document summary. "
                            "Check the server logs (stderr) for details."
                        ),
                    )
                ],
                isError=True,
            )


def _chunk_order_key(row: _ChunkRow) -> tuple[int, str]:
    """chunk 排序键：优先 ``metadata["chunk_index"]``，缺失的排到最后。

    Args:
        row: 待排序的 chunk 行。

    Returns:
        元组 ``(chunk_index, chunk_id)``：index 缺失/非法时用 ``10**9`` 兜底，
        同级再按 chunk_id 升序保证顺序确定（不依赖 Chroma 返回顺序）。

    Raises:
        无。

    Note:
        ``chunk_index`` 在 Chroma 里可能被存成 int、字符串甚至浮点（标量清洗），
        因此这里统一 ``int()`` 转换并吞掉转换失败。
    """
    raw_index = row.metadata.get("chunk_index")
    try:
        index = int(raw_index)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        index = 10**9
    return index, row.chunk_id


def _first_non_empty(value: Any) -> str | None:
    """把任意 metadata 值转成"非空字符串或 None"。

    Args:
        value: 待检查的值（None / str / list / 数字等）。

    Returns:
        去空白后的字符串；None、空串、纯空白、空容器一律返回 None。

    Raises:
        无。非字符串值用 ``str()`` 转换（Chroma 里可能存数字型 ID）。

    Note:
        list/tuple 会被 ``str()`` 成 "['a', 'b']"，不适合当标题——因此空容器先判空，
        非空容器交给调用方用 ``_coerce_tags`` 之类专门函数处理。
    """
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, (list, tuple, dict)) and not value:
        return None
    text = str(value).strip()
    return text or None


def _coerce_tags(value: Any) -> list[str]:
    """把 metadata 里的 tags 归一化成字符串列表。

    Args:
        value: 原始值：list/tuple（各元素转 str）、逗号分隔字符串、None、其它标量。

    Returns:
        去空白后的标签列表；无法解析时返回空列表。

    Raises:
        无。

    Note:
        Chroma 的 metadata 只接受标量，摄取侧因此把 list 压成了逗号串；这里两种形态
        都要能读——这是"存储层限制"与"业务语义"之间的适配点。
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        # 列表形态：逐项转字符串并去空白，丢掉空项。
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        # 逗号串形态：按中英文逗号都切（用户手写的 tags 常混用）。
        return [part.strip() for part in value.replace("，", ",").split(",") if part.strip()]
    # 其它标量（数字/bool）：当作单个 tag。
    text = str(value).strip()
    return [text] if text else []


def _strip_leading_headings(text: str) -> str:
    """去掉正文开头的标题行与空行，返回可当预览的第一段。

    Args:
        text: chunk 正文。

    Returns:
        去掉前导 ``#`` 标题行/空行后的剩余文本（保持内部换行）；全空时返回空串。

    Raises:
        无。

    Note:
        只跳过**开头连续的**标题与空行：正文中间的标题是内容结构，必须保留，
        否则预览会失去上下文。
    """
    lines = text.splitlines()
    start = 0
    # 从头开始跳过空行与 Markdown 标题行，直到遇到第一行真正的正文。
    while start < len(lines):
        stripped = lines[start].strip()
        if not stripped or stripped.startswith("#"):
            start += 1
            continue
        break
    return "\n".join(lines[start:]).strip()


# ---------------------------------------------------------------------------
# 进程级单例与 MCP handler
# ---------------------------------------------------------------------------

_tool_instance: GetDocumentSummaryTool | None = None
_instance_lock = threading.Lock()


def get_tool_instance(settings: Settings | None = None) -> GetDocumentSummaryTool:
    """获取进程级工具单例（惰性创建，线程安全）。

    Args:
        settings: 仅在首次创建时生效的配置对象；None 表示走缺省加载路径。

    Returns:
        进程内唯一的 :class:`GetDocumentSummaryTool`。

    Raises:
        无。构造不做 I/O。
    """
    global _tool_instance
    # Step 1: 双检锁——热路径不碰锁，首次创建才互斥。
    if _tool_instance is None:
        with _instance_lock:
            if _tool_instance is None:
                _tool_instance = GetDocumentSummaryTool(settings=settings)
    return _tool_instance


def register_tool(protocol_handler: ProtocolHandler) -> None:
    """把本工具注册进协议处理层（闭包 handler 负责取单例与错误归一化）。

    Args:
        protocol_handler: 目标注册表。

    Returns:
        None。

    Raises:
        ValueError: 同名工具已注册时（由 ``register_tool`` 的重名检查抛出）。

    Note:
        注册阶段不创建实例：handler 被调用时才 ``get_tool_instance()``，
        保证 Server 启动不为任何工具付初始化成本。
    """

    async def _handler(doc_id: str, collection: str | None = None) -> types.CallToolResult:
        """``get_document_summary`` 的 MCP handler。

        Args:
            doc_id: 文档 ID（必填）。
            collection: 集合名；None 表示配置里的默认集合。

        Returns:
            ``CallToolResult``：摘要 Markdown 或 ``isError=True`` 的失败说明。

        Raises:
            无。``execute`` 内部已把一切异常转成内容块。
        """
        # 唯一职责：取单例并委托（业务失败语义都在 execute 里，避免两处判定 isError）。
        return await get_tool_instance().execute(doc_id=doc_id, collection=collection)

    # Step 1: 注册到协议层（description / schema 均为模块级常量）。
    protocol_handler.register_tool(
        TOOL_NAME,
        TOOL_DESCRIPTION,
        TOOL_INPUT_SCHEMA,
        _handler,
    )
