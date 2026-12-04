"""工具 2：``list_collections``——枚举知识库里的集合、文档数与集合元数据。

为什么存在这个模块
------------------
模型在"提问"之前需要先知道"有哪些知识库可问"。这个工具回答的就是这个问题：它直接读
ChromaDB 的集合清单，返回一份人能读、模型也能读的 Markdown 清单（集合名 + 文档数 + 集合
级 metadata）。同时也是用户排查"为什么查询没结果"的第一步——集合为空、集合名拼错、
数据摄取到了别的集合，都靠它一眼看出来。

设计原则：
- **只读**：整条路径不会创建/修改任何集合。因此这里**不使用** ``VectorStoreFactory``：
  ``ChromaStore`` 初始化时会 ``get_or_create_collection``，用它列集合会在磁盘上凭空造出
  一个空集合——对一个"查看"工具来说这是不可接受的副作用。
- **统计可关闭**：``include_stats=False`` 时跳过 ``count()``。大集合上 ``count()`` 需要
  扫描索引元数据，客户端只想看名字时没必要付这个成本。
- **单点失败不扩散**：某个集合 ``count()`` 失败只把该集合的 ``count`` 置 None（显示为
  unknown），绝不让整个列表调用失败。
- **阻塞 I/O 丢线程池**：ChromaDB 的 ``list_collections`` / ``count`` 是同步阻塞调用，
  在事件循环线程里做会卡住 stdio 传输。

注意事项：
- 内部 metadata 键必须过滤：Chroma 会在集合 metadata 里塞 ``hnsw:space``、``hnsw:...``
  这类索引参数，以及我们自己约定的 ``_`` 前缀私有键。把它们展示给用户只会造成困惑。
- 集合不存在时返回"空列表提示"而不是异常：一个新部署的仓库本来就该没有集合。
- 本模块顶层**不** import chromadb：依赖缺失或并行开发期不影响 Server 启动，
  真正调用时才 import（与 query_knowledge_hub 的策略一致）。
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mcp import types

from src.core.settings import Settings, load_settings, resolve_path
from src.observability.logger import get_logger

if TYPE_CHECKING:  # 仅类型检查期导入，避免与协议层形成运行期循环
    from src.mcp_server.protocol_handler import ProtocolHandler

logger = get_logger("modular-rag.mcp.tools.collections")

TOOL_NAME = "list_collections"

TOOL_DESCRIPTION = (
    "List all knowledge-base collections available in the RAG server, with the number of "
    "indexed chunks and collection-level metadata for each. Use this to discover valid "
    "`collection` values before calling `query_knowledge_hub`, or to check whether documents "
    "have been ingested at all. The result is a Markdown table-like list."
)

TOOL_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "include_stats": {
            "type": "boolean",
            "description": (
                "When true (default), also report each collection's document count. "
                "Counting can be slow on very large collections; set false for a quick listing."
            ),
            "default": True,
        }
    },
    "required": [],
}

# Chroma 写进集合 metadata 的索引参数前缀（hnsw:space / hnsw:construction_ef ...），
# 对使用者没有意义，展示前必须剔除。
_INTERNAL_METADATA_PREFIXES: tuple[str, ...] = ("hnsw:", "_")


@dataclass
class CollectionInfo:
    """一个 Chroma 集合的展示快照。

    Attributes:
        name: 集合名（客户端调用 ``query_knowledge_hub`` 时填进 ``collection`` 的值）。
        count: 集合内向量（chunk）条数；``include_stats=False`` 或 ``count()`` 失败时为
            None，展示层据此输出 "unknown" 而不是 0（0 与"不知道"是两件不同的事）。
        metadata: 集合级 metadata（可能含 ``hnsw:space`` 等内部键，展示前需过滤）。

    Example:
        >>> info = CollectionInfo(name="knowledge_hub", count=42, metadata={"hnsw:space": "cosine"})
        >>> info.name
        'knowledge_hub'
    """

    name: str
    count: int | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict（供结构化输出/测试断言使用）。

        Args:
            无。

        Returns:
            ``{"name", "count", "metadata"}``；count 为 None 时保留 None。

        Raises:
            无。
        """
        return {"name": self.name, "count": self.count, "metadata": dict(self.metadata or {})}


class ListCollectionsTool:
    """列出 ChromaDB 集合的工具实现（持有惰性创建的 Chroma client）。

    职责：
        1. 惰性建立 Chroma ``PersistentClient``（持久化目录缺失时自动创建）；
        2. 枚举集合，可选统计文档数（单集合失败不影响整体）；
        3. 渲染成 Markdown 清单（过滤内部 metadata 键）。

    设计原则：
        - **client 惰性缓存**：PersistentClient 打开一个 SQLite 文件，重复创建会与其它
          进程（Dashboard / 摄取脚本）争抢文件句柄，因此进程内只建一次。
        - **统计容错**：``count()`` 失败只降级为 unknown。
        - **不做业务判断**：本工具不关心"哪个集合更重要"，只如实汇报。

    Attributes:
        _settings: 配置对象；构造时可传 None，首次使用时加载。
        _chroma_client: Chroma PersistentClient 缓存（惰性创建）。
        _client_lock: client 创建锁（``_get_chroma_client`` 可能被线程池并发调用）。

    Example:
        >>> tool = ListCollectionsTool()  # doctest: +SKIP
        >>> asyncio.run(tool.execute(include_stats=False))  # doctest: +SKIP
        'No collections found...'

    Note:
        构造本类不做 I/O；所有磁盘动作都推迟到第一次 ``execute``。
    """

    def __init__(self, settings: Settings | None = None) -> None:
        """构造工具实例（不读盘、不建连接）。

        Args:
            settings: 可选配置对象；None 表示首次 ``_get_chroma_client`` 时
                ``load_settings()``。

        Returns:
            None。

        Raises:
            无。
        """
        # Step 1: 保存配置引用；真正的加载推迟到首次需要持久化目录时（构造零 I/O）。
        self._settings: Settings | None = settings

        # Step 2: Chroma client 缓存与创建锁（线程池里可能并发调用）。
        self._chroma_client: Any | None = None
        self._client_lock = threading.Lock()

    def _get_chroma_client(self) -> Any:
        """取（或惰性创建）Chroma PersistentClient。

        Args:
            无。

        Returns:
            ``chromadb.PersistentClient`` 实例。

        Raises:
            ImportError: 环境未安装 chromadb 时（由 import 语句抛出，信息可操作）。
            OSError: 持久化目录无法创建时（权限/磁盘问题）。
            SettingsError: 配置非法且构造时未注入 settings 时。

        Note:
            ``anonymized_telemetry=False`` 必须显式传：Chroma 默认会尝试上报匿名统计，
            在无外网环境会拖慢启动并打印连接错误到 stderr。
            ``allow_reset=True`` 与项目其它组件（Dashboard 的 Danger Zone）保持一致，
            避免同一份数据在不同入口里能力不一致。
        """
        with self._client_lock:
            # Step 1: 双检—已创建则直接返回（重复建 client 会重复占用 SQLite 文件句柄）。
            if self._chroma_client is not None:
                return self._chroma_client

            # Step 2: 延迟 import——chromadb 是最重的依赖之一，不该在模块导入期付成本。
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            # Step 3: 配置缺省加载（构造时传 None 的部署路径）。
            if self._settings is None:
                self._settings = load_settings()

            # Step 4: 相对路径必须经 resolve_path 锚定仓库根；目录缺失时先建出来，
            # 否则 PersistentClient 会直接抛 SQLite "unable to open database file"。
            persist_dir = resolve_path(self._settings.vector_store.persist_directory)
            persist_dir.mkdir(parents=True, exist_ok=True)

            # Step 5: 建 client 并缓存。这里用 str(path)：新版 chromadb 对 Path 支持不一致。
            self._chroma_client = chromadb.PersistentClient(
                path=str(persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
            )
            logger.info("Chroma client initialized for listing: %s", persist_dir)
            return self._chroma_client

    def list_collections(self, include_stats: bool = True) -> list[CollectionInfo]:
        """枚举全部集合（阻塞调用，调用方负责丢线程池）。

        Args:
            include_stats: 是否统计每个集合的文档数；False 时 ``count`` 一律为 None。

        Returns:
            :class:`CollectionInfo` 列表，按集合名排序（顺序稳定，便于人眼与测试比对）；
            没有任何集合时返回空列表。

        Raises:
            ImportError: 未安装 chromadb 时。
            OSError: 持久化目录不可用时。

        Note:
            ``client.list_collections()`` 在 chromadb 不同版本返回 ``Collection`` 对象或
            纯字符串名，这里用 ``getattr`` 兼容两种形态；``count()`` 的异常被逐集合吞掉，
            因为"某个集合索引损坏"不应该让用户看不到其它集合。
        """
        # Step 1: 拿 client（可能触发首次建连与建目录）。
        client = self._get_chroma_client()

        # Step 2: 取原始集合列表。空库返回 []，不是错误。
        raw_collections = client.list_collections()

        # Step 3: 逐个转成展示快照；单集合的统计失败只降级为 None。
        infos: list[CollectionInfo] = []
        for entry in raw_collections:
            # 版本兼容：新版返回 Collection 对象（有 .name / .metadata / .count()），
            # 旧版返回字符串集合名。两种都归一化成同一个结构。
            name = getattr(entry, "name", None) or str(entry)
            raw_metadata = getattr(entry, "metadata", None)
            metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else None

            count: int | None = None
            if include_stats:
                count = self._count_collection(entry, name)

            infos.append(CollectionInfo(name=name, count=count, metadata=metadata))

        # Step 4: 按名字排序——Chroma 的返回顺序不保证稳定，排序让输出可复现。
        infos.sort(key=lambda info: info.name)
        return infos

    @staticmethod
    def _count_collection(entry: Any, name: str) -> int | None:
        """统计单个集合的文档数（失败返回 None，不抛异常）。

        Args:
            entry: ``list_collections()`` 返回的集合对象（可能是字符串）。
            name: 集合名，仅用于日志。

        Returns:
            文档数；集合对象没有 ``count()`` 或调用失败时返回 None。

        Raises:
            无。所有异常都被捕获并记 warning——单个集合统计失败属可恢复问题。

        Note:
            ``count()`` 走的是 Chroma 的元数据统计，集合损坏时会抛底层异常；
            这类错误对用户的意义只有"这个集合有问题"，因此降级为 unknown 即可。
        """
        counter = getattr(entry, "count", None)
        if not callable(counter):
            # 旧版 API 返回字符串名，没有 count()——只能放弃统计（显示 unknown）。
            return None
        try:
            return int(counter())
        except Exception as exc:  # noqa: BLE001 - 单集合统计失败不能中断整个列表
            logger.warning("Failed to count collection '%s': %s", name, exc)
            return None

    def format_response(
        self, collections: list[CollectionInfo], include_stats: bool = True
    ) -> str:
        """把集合快照渲染成 Markdown 清单。

        Args:
            collections: 已排序的集合快照列表。
            include_stats: 本次调用是否请求了统计（决定"unknown"的措辞：是失败还是未请求）。

        Returns:
            Markdown 文本。格式::

                ## Available Collections (2 total)

                1. **knowledge_hub** - 42 documents (metadata=hnsw:space: cosine)
                2. **papers** - document count unavailable

            空列表时返回带操作指引的提示文本。

        Raises:
            无。

        Note:
            逐行格式刻意保持"编号. **名字** - 数量 documents (metadata=...)"，
            既方便人读，也方便模型解析出可用的集合名。
        """
        # Step 1: 空列表不是错误——新仓库第一次运行必然是空的，给出下一步动作即可。
        if not collections:
            data_hint = "data/db/chroma"
            return (
                "## No collections found\n\n"
                "The knowledge hub is empty. Collections are created automatically when "
                "documents are ingested.\n\n"
                "**Next steps**\n"
                "1. Run `uv run python scripts/ingest.py <path-to-file>` to ingest a document.\n"
                f"2. Re-run this tool to confirm the collection appears under `{data_hint}`."
            )

        # Step 2: 标题带上总数，Dashboard/模型都能第一时间知道规模。
        lines: list[str] = [f"## Available Collections ({len(collections)} total)", ""]

        # Step 3: 逐集合渲染一行；metadata 只保留对外可见的键。
        for index, info in enumerate(collections, start=1):
            if info.count is None:
                # 区分"没请求统计"与"统计失败"：前者不是问题，后者值得用户注意。
                count_text = "document count not requested" if not include_stats else (
                    "document count unavailable"
                )
            else:
                count_text = f"{info.count} documents"

            line = f"{index}. **{info.name}** - {count_text}"
            visible_metadata = self._filter_metadata(info.metadata)
            if visible_metadata:
                # metadata 用 k: v 的紧凑形式，单行不换行，保证"一行一个集合"。
                rendered = ", ".join(
                    f"{key}: {value}" for key, value in sorted(visible_metadata.items())
                )
                line += f" (metadata={rendered})"
            lines.append(line)

        # Step 4: 末尾留空行（Markdown 规范）并提示用法。
        lines.append("")
        lines.append(
            "Pass one of these names as the `collection` argument of `query_knowledge_hub`."
        )
        return "\n".join(lines)

    @staticmethod
    def _filter_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
        """过滤集合 metadata 里的内部键（``hnsw:`` 与 ``_`` 前缀）。

        Args:
            metadata: 原始集合 metadata（可能为 None）。

        Returns:
            仅含对外可见键的新 dict；全部被过滤时返回空 dict。

        Raises:
            无。值的类型不做转换（Chroma 只允许标量）。

        Note:
            用 startswith 元组匹配而不是正则：规则简单、执行快，也不会误伤含冒号的普通键
            （如 ``created:at`` 这类自定义键不会被过滤）。
        """
        if not metadata:
            return {}
        # Step 1: 只保留"不以内部前缀开头"的键，避免把索引参数暴露给用户。
        return {
            str(key): value
            for key, value in metadata.items()
            if not str(key).startswith(_INTERNAL_METADATA_PREFIXES)
        }

    async def execute(self, include_stats: bool = True) -> str:
        """执行列表查询并返回 Markdown 文本（异步入口）。

        Args:
            include_stats: 是否统计文档数，默认 True。

        Returns:
            Markdown 清单文本。

        Raises:
            无。异常向上抛给模块级 handler，由它统一转成 ``isError=True`` 的内容块
            （本工具没有"可恢复的业务失败"，所有失败都是环境问题）。

        Note:
            ``asyncio.to_thread`` 是必须的：``list_collections`` / ``count()`` 都是同步
            阻塞调用，直接在事件循环里跑会阻塞 stdio 的读写任务。
        """
        # Step 1: 阻塞的 Chroma 调用丢线程池。
        collections = await asyncio.to_thread(self.list_collections, include_stats)

        # Step 2: 纯字符串渲染，无需再进线程池。
        text = self.format_response(collections, include_stats=include_stats)
        logger.info("list_collections: %d collection(s) reported", len(collections))
        return text


# ---------------------------------------------------------------------------
# 进程级单例与 MCP handler
# ---------------------------------------------------------------------------

_tool_instance: ListCollectionsTool | None = None
_instance_lock = threading.Lock()


def get_tool_instance(settings: Settings | None = None) -> ListCollectionsTool:
    """获取进程级工具单例（惰性创建，线程安全）。

    Args:
        settings: 仅在首次创建时生效的配置对象；None 表示走缺省加载路径。

    Returns:
        进程内唯一的 :class:`ListCollectionsTool`。

    Raises:
        无。构造不做 I/O。
    """
    global _tool_instance
    # Step 1: 双检锁——热路径不碰锁，首次创建才互斥。
    if _tool_instance is None:
        with _instance_lock:
            if _tool_instance is None:
                _tool_instance = ListCollectionsTool(settings=settings)
    return _tool_instance


def register_tool(protocol_handler: ProtocolHandler) -> None:
    """把本工具注册进协议处理层（闭包 handler 负责参数与错误归一化）。

    Args:
        protocol_handler: 目标注册表。

    Returns:
        None。

    Raises:
        ValueError: 同名工具已注册时（由 ``register_tool`` 的重名检查抛出）。

    Note:
        用闭包而不是模块级 handler：本工具只有一个布尔参数，闭包把"取单例 → 执行 →
        包装内容块"三步收在一处，避免再多一个仅被注册使用的公开函数名。
    """

    async def _handler(include_stats: bool = True) -> types.CallToolResult:
        """``list_collections`` 的 MCP handler。

        Args:
            include_stats: 是否统计文档数（JSON Schema 已保证类型为 bool）。

        Returns:
            ``CallToolResult``：单块 TextContent（Markdown 清单）；失败时 ``isError=True``。

        Raises:
            无。所有异常都转成内容块——stdio 下未捕获异常会中断会话。
        """
        try:
            # Step 1: 取单例并执行（execute 内部把 Chroma I/O 丢线程池）。
            text = await get_tool_instance().execute(include_stats=bool(include_stats))
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=text)],
                isError=False,
            )
        except Exception as exc:  # noqa: BLE001 - 协议边界必须兜住一切
            # Step 2: 环境类失败（未装 chromadb / 目录不可写）不泄露堆栈给客户端，
            # 完整堆栈留在 stderr 日志里。这里保留异常摘要，方便用户自助修复配置。
            logger.exception("list_collections failed: %s", exc)
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=(
                            "## Failed to list collections\n\n"
                            f"**Error**: `{type(exc).__name__}: {exc}`\n\n"
                            "**Suggestions**\n"
                            "1. Make sure `chromadb` is installed (`uv sync`).\n"
                            "2. Check that `vector_store.persist_directory` in "
                            "`config/settings.yaml` is writable.\n"
                            "3. Check the server logs (stderr) for the full traceback."
                        ),
                    )
                ],
                isError=True,
            )

    # Step 1: 注册到协议层（description / schema 均为模块级常量）。
    protocol_handler.register_tool(
        TOOL_NAME,
        TOOL_DESCRIPTION,
        TOOL_INPUT_SCHEMA,
        _handler,
    )
