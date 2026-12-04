"""集成测试：MCP Server 组装（lowlevel Server + ProtocolHandler + 三个工具）。

覆盖点（对应验收 V5/V6 的进程内部分）：

- ``create_mcp_server`` 建出的 server 能取回 ProtocolHandler，且工具表恰好 3 个。
- ``tools/call`` 的错误语义：未知工具、非法参数、找不到文档都不崩、都返回 isError。
- ``list_collections`` 在空库上返回可读文本（真实 Chroma，临时目录）。

设计原则：
- 不跑 stdio 协议循环（那由 e2e/test_mcp_client.py 覆盖）；这里测"处理器装配 + 工具执行"
  这一层，失败时定位到具体工具而不是协议栈。
- 真实 Chroma 目录经环境变量隔离不现实（工具内部用 settings 的默认路径），因此
  list_collections 只断言"返回文本"，不断言具体集合名。
"""

from __future__ import annotations

import asyncio

import pytest

from src.mcp_server.protocol_handler import (
    ProtocolHandler,
    create_mcp_server,
    get_protocol_handler,
)
from src.mcp_server.tools import get_document_summary, list_collections, query_knowledge_hub

pytestmark = pytest.mark.integration


def _run(coroutine):
    """在同步测试里执行一个协程（避免 pytest-asyncio 的事件循环配置耦合）。

    Args:
        coroutine: 待执行的协程对象。

    Returns:
        协程返回值。

    Raises:
        协程自身抛出的任何异常。
    """
    return asyncio.run(coroutine)


@pytest.fixture()
def handler() -> ProtocolHandler:
    """构造一个注册好三个默认工具的 ProtocolHandler。

    Returns:
        已注册工具的 ProtocolHandler 实例。

    Raises:
        无。

    Note:
        直接调用三个工具模块的 ``register_tool``（与 ``_register_default_tools`` 等价），
        避免依赖私有函数名。
    """
    protocol_handler = ProtocolHandler()
    list_collections.register_tool(protocol_handler)
    get_document_summary.register_tool(protocol_handler)
    query_knowledge_hub.register_tool(protocol_handler)
    return protocol_handler


def test_create_mcp_server_exposes_protocol_handler() -> None:
    """``create_mcp_server`` 必须把 handler 挂在 server 上并可取回。"""
    server = create_mcp_server("test-server", "0.0.1")

    protocol_handler = get_protocol_handler(server)
    names = {tool.name for tool in protocol_handler.get_tool_schemas()}

    assert names == {"query_knowledge_hub", "list_collections", "get_document_summary"}
    assert protocol_handler.get_capabilities() == {"tools": {}}


def test_unknown_tool_returns_error_result(handler: ProtocolHandler) -> None:
    """未注册工具 → isError=True 且文本可读。"""
    result = _run(handler.execute_tool("nope", {}))

    assert result.isError is True
    assert "Unknown tool" in result.content[0].text


def test_invalid_parameters_are_reported_not_raised(handler: ProtocolHandler) -> None:
    """handler 抛 TypeError → 统一翻译成 Invalid parameters。"""
    def _boom(**_kwargs):
        raise TypeError("unexpected keyword argument 'bogus'")

    handler.register_tool("boom", "always fails", {"type": "object"}, _boom)

    result = _run(handler.execute_tool("boom", {"bogus": 1}))

    assert result.isError is True
    assert "Invalid parameters" in result.content[0].text


def test_internal_error_does_not_leak_stacktrace(handler: ProtocolHandler) -> None:
    """未预期异常 → Internal server error，且不把堆栈塞进响应。"""
    def _explode(**_kwargs):
        raise RuntimeError("database password is hunter2")

    handler.register_tool("explode", "always explodes", {"type": "object"}, _explode)

    result = _run(handler.execute_tool("explode", {}))

    assert result.isError is True
    text = result.content[0].text
    assert "Internal server error" in text
    assert "hunter2" not in text


def test_list_collections_returns_readable_text(handler: ProtocolHandler) -> None:
    """空库/有库都返回文本；不因无数据而抛异常。"""
    result = _run(handler.execute_tool("list_collections", {"include_stats": False}))

    assert result.isError is False
    assert result.content and result.content[0].type == "text"
    assert isinstance(result.content[0].text, str)


def test_get_document_summary_missing_doc_is_error(handler: ProtocolHandler) -> None:
    """不存在的 doc_id → isError=True 且提示 Not Found（不是崩溃）。"""
    result = _run(
        handler.execute_tool("get_document_summary", {"doc_id": "doc_not_exists_123"})
    )

    assert result.isError is True
    assert "Not Found" in result.content[0].text


def test_query_with_blank_text_is_rejected(handler: ProtocolHandler) -> None:
    """空白 query 属于参数错误（isError），且不触发任何检索。"""
    result = _run(handler.execute_tool("query_knowledge_hub", {"query": "   "}))

    assert result.isError is True
    assert "query" in result.content[0].text.lower()


def test_duplicate_tool_registration_is_rejected(handler: ProtocolHandler) -> None:
    """同名工具重复注册 → ValueError（防止两个实现互相覆盖）。"""
    with pytest.raises(ValueError):
        list_collections.register_tool(handler)
