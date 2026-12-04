"""ListCollectionsTool（src/mcp_server/tools/list_collections.py）的单元测试。

覆盖点（对应 PROJECT_SPEC 10.5）：

- 集合枚举的排序、``include_stats`` 开关与单集合 ``count()`` 失败降级为 None；
- ``format_response`` 的标题/行格式、内部 metadata 键过滤、空列表提示；
- ``execute`` 的异步入口与 ``register_tool`` 注册的 handler（成功 / 失败两种形态）。

Chroma client 全部为本地假对象：不 import chromadb、不读磁盘、不访问网络。
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.mcp_server.protocol_handler import ProtocolHandler
from src.mcp_server.tools import list_collections as list_collections_module
from src.mcp_server.tools.list_collections import (
    TOOL_NAME,
    CollectionInfo,
    ListCollectionsTool,
)

pytestmark = pytest.mark.unit


class FakeCollection:
    """模拟新版 Chroma 的 Collection（带 name / metadata / count）。"""

    def __init__(
        self,
        name: str,
        count: int | None = 0,
        metadata: dict[str, Any] | None = None,
        count_error: Exception | None = None,
    ) -> None:
        """保存集合属性与统计行为。

        Args:
            name: 集合名。
            count: ``count()`` 的返回值。
            metadata: 集合 metadata。
            count_error: 非 None 时 ``count()`` 抛出该异常。
        """
        self.name = name
        self._count = count
        self.metadata = metadata
        self.count_error = count_error
        self.count_calls = 0

    def count(self) -> int | None:
        """返回预设文档数。

        Returns:
            构造时传入的 ``count``。

        Raises:
            Exception: 构造时传入了 ``count_error`` 时原样抛出。
        """
        self.count_calls += 1
        if self.count_error is not None:
            raise self.count_error
        return self._count


class FakeClient:
    """只实现 ``list_collections`` 的假 Chroma client。"""

    def __init__(self, collections: list[Any], error: Exception | None = None) -> None:
        """保存集合列表与可选异常。

        Args:
            collections: ``list_collections`` 的返回值。
            error: 非 None 时 ``list_collections`` 抛出该异常。
        """
        self.collections = collections
        self.error = error
        self.calls = 0

    def list_collections(self) -> list[Any]:
        """返回预设集合列表。

        Returns:
            集合对象或字符串列表。

        Raises:
            Exception: 构造时传入了 ``error`` 时原样抛出。
        """
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.collections


def _tool(collections: list[Any], error: Exception | None = None) -> ListCollectionsTool:
    """构造注入了假 client 的工具实例（绕过真实 Chroma 连接）。

    Args:
        collections: 假 client 返回的集合列表。
        error: 假 client 的可选异常。

    Returns:
        工具实例。
    """
    tool = ListCollectionsTool()
    tool._chroma_client = FakeClient(collections, error=error)
    return tool


# ---------------------------------------------------------------------------
# list_collections
# ---------------------------------------------------------------------------


def test_collections_are_sorted_by_name() -> None:
    """Chroma 返回顺序不稳定，工具必须按集合名排序后再展示。"""
    tool = _tool([FakeCollection("zeta"), FakeCollection("alpha")])

    infos = tool.list_collections(include_stats=True)

    assert [info.name for info in infos] == ["alpha", "zeta"]


def test_include_stats_counts_each_collection() -> None:
    """``include_stats=True`` 时每个集合都调用 ``count()``。"""
    first = FakeCollection("a", count=3)
    second = FakeCollection("b", count=7)
    tool = _tool([first, second])

    infos = tool.list_collections(include_stats=True)

    assert [info.count for info in infos] == [3, 7]
    assert first.count_calls == 1
    assert second.count_calls == 1


def test_count_failure_sets_none_without_breaking_list() -> None:
    """单集合统计失败只把该集合 count 置 None，其它集合照常返回。"""
    broken = FakeCollection("broken", count_error=RuntimeError("index corrupt"))
    healthy = FakeCollection("healthy", count=5)
    tool = _tool([broken, healthy])

    infos = tool.list_collections(include_stats=True)

    by_name = {info.name: info for info in infos}
    assert by_name["broken"].count is None
    assert by_name["healthy"].count == 5


def test_include_stats_false_skips_count_calls() -> None:
    """``include_stats=False`` 时完全不调用 ``count()``，count 一律为 None。"""
    collection = FakeCollection("a", count=3)
    tool = _tool([collection])

    infos = tool.list_collections(include_stats=False)

    assert infos[0].count is None
    assert collection.count_calls == 0


def test_string_entries_are_supported() -> None:
    """旧版 Chroma 返回字符串名时也能归一化成 CollectionInfo。"""
    infos = _tool(["papers"]).list_collections(include_stats=True)

    assert infos[0].name == "papers"
    assert infos[0].count is None
    assert infos[0].metadata is None


def test_collection_metadata_is_copied() -> None:
    """集合 metadata 拷贝进快照，避免展示层修改污染 client 对象。"""
    metadata = {"hnsw:space": "cosine", "domain": "research"}
    tool = _tool([FakeCollection("papers", metadata=metadata)])

    infos = tool.list_collections(include_stats=False)

    assert infos[0].metadata == metadata
    assert infos[0].metadata is not metadata


def test_empty_collection_list_returns_empty_list() -> None:
    """空库返回空列表（不是异常）。"""
    assert _tool([]).list_collections() == []


# ---------------------------------------------------------------------------
# format_response
# ---------------------------------------------------------------------------


def test_format_response_lists_names_and_counts() -> None:
    """列表格式为 ``N. **name** - count documents``，标题带总数。"""
    tool = _tool([])
    collections = [
        CollectionInfo(name="a", count=3),
        CollectionInfo(name="papers", count=None, metadata=None),
    ]

    content = tool.format_response(collections, include_stats=True)

    assert "## Available Collections (2 total)" in content
    assert "1. **a** - 3 documents" in content
    assert "2. **papers** - document count unavailable" in content
    assert "Pass one of these names as the `collection` argument" in content


def test_format_response_filters_internal_metadata() -> None:
    """``hnsw:`` 与 ``_`` 前缀的内部键不出现在展示里。"""
    tool = _tool([])
    collections = [
        CollectionInfo(
            name="papers",
            count=1,
            metadata={"hnsw:space": "cosine", "_private": "x", "domain": "research"},
        )
    ]

    content = tool.format_response(collections, include_stats=True)

    assert "domain: research" in content
    assert "hnsw" not in content
    assert "_private" not in content


def test_format_response_distinguishes_not_requested_from_unavailable() -> None:
    """没请求统计与统计失败是两种语义，文案必须不同。"""
    tool = _tool([])
    collections = [CollectionInfo(name="papers", count=None)]

    not_requested = tool.format_response(collections, include_stats=False)
    unavailable = tool.format_response(collections, include_stats=True)

    assert "document count not requested" in not_requested
    assert "document count unavailable" in unavailable


def test_format_response_empty_collections_gives_next_steps() -> None:
    """空列表返回带操作指引的提示，而不是空字符串。"""
    content = _tool([]).format_response([], include_stats=True)

    assert "## No collections found" in content
    assert "**Next steps**" in content
    assert "scripts/ingest.py" in content


def test_filter_metadata_direct() -> None:
    """``_filter_metadata`` 只剔除内部前缀键，普通含冒号键不受影响。"""
    filtered = ListCollectionsTool._filter_metadata(
        {
            "hnsw:space": "cosine",
            "hnsw:construction_ef": 100,
            "_private": 1,
            "created:at": "2024-01-01",
            "domain": "research",
        }
    )

    assert filtered == {"created:at": "2024-01-01", "domain": "research"}
    assert ListCollectionsTool._filter_metadata(None) == {}


def test_collection_info_to_dict() -> None:
    """``CollectionInfo.to_dict`` 保留 None 的 count 并拷贝 metadata。"""
    info = CollectionInfo(name="papers", count=None, metadata={"domain": "x"})

    payload = info.to_dict()

    assert payload == {"name": "papers", "count": None, "metadata": {"domain": "x"}}
    payload["metadata"]["mutated"] = True
    assert info.metadata == {"domain": "x"}


# ---------------------------------------------------------------------------
# execute / register_tool
# ---------------------------------------------------------------------------


def test_execute_returns_markdown_via_thread_pool() -> None:
    """异步入口返回渲染后的 Markdown，并把 ``include_stats`` 传给同步实现。"""
    collection = FakeCollection("papers", count=2)
    tool = _tool([collection])

    content = asyncio.run(tool.execute(include_stats=True))

    assert "## Available Collections (1 total)" in content
    assert "1. **papers** - 2 documents" in content


def test_execute_propagates_environment_errors() -> None:
    """``execute`` 不吞环境异常（由模块级 handler 统一转成 isError 内容块）。"""
    tool = _tool([], error=RuntimeError("persist directory unreadable"))

    with pytest.raises(RuntimeError, match="persist directory unreadable"):
        asyncio.run(tool.execute())


def test_get_chroma_client_returns_cached_client() -> None:
    """已注入的 client 被直接复用，不会重复建连。"""
    client = FakeClient([])
    tool = ListCollectionsTool()
    tool._chroma_client = client

    assert tool._get_chroma_client() is client


def test_register_tool_adds_list_collections_definition() -> None:
    """``register_tool`` 把工具注册进协议层，schema 暴露 include_stats。"""
    handler = ProtocolHandler()

    list_collections_module.register_tool(handler)

    definition = handler.get_tool(TOOL_NAME)
    assert definition is not None
    assert definition.name == "list_collections"
    assert definition.description
    assert definition.input_schema["properties"]["include_stats"]["type"] == "boolean"
    assert definition.input_schema["required"] == []


def test_registered_handler_returns_call_tool_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """注册的 handler 取单例执行并包成单块 TextContent。"""
    received: dict[str, Any] = {}

    class FakeTool:
        """记录 include_stats 的假工具单例。"""

        async def execute(self, include_stats: bool = True) -> str:
            """返回固定 Markdown。

            Args:
                include_stats: 是否统计文档数。

            Returns:
                固定 Markdown 文本。
            """
            received["include_stats"] = include_stats
            return "## Available Collections (0 total)"

    monkeypatch.setattr(list_collections_module, "get_tool_instance", lambda: FakeTool())
    handler = ProtocolHandler()
    list_collections_module.register_tool(handler)
    definition = handler.get_tool(TOOL_NAME)
    assert definition is not None

    result = asyncio.run(definition.handler(include_stats=False))

    assert result.isError is False
    assert result.content[0].text == "## Available Collections (0 total)"
    assert received["include_stats"] is False


def test_registered_handler_reports_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """环境类失败转成 ``## Failed to list collections`` + isError，不泄露堆栈。"""

    class BrokenTool:
        """总是抛异常的假工具单例。"""

        async def execute(self, include_stats: bool = True) -> str:
            """抛出环境级异常。

            Args:
                include_stats: 是否统计文档数。

            Returns:
                永不返回。

            Raises:
                RuntimeError: 总是抛出。
            """
            raise RuntimeError("chromadb not installed")

    monkeypatch.setattr(list_collections_module, "get_tool_instance", lambda: BrokenTool())
    handler = ProtocolHandler()
    list_collections_module.register_tool(handler)
    definition = handler.get_tool(TOOL_NAME)
    assert definition is not None

    result = asyncio.run(definition.handler())

    assert result.isError is True
    text = result.content[0].text
    assert text.startswith("## Failed to list collections")
    assert "chromadb not installed" in text
    assert "Traceback" not in text
