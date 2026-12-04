"""ProtocolHandler（src/mcp_server/protocol_handler.py）的单元测试。

覆盖点（对应 PROJECT_SPEC 10.3）：

- 工具注册（重名 / 空名 / 不可调用 handler）、schema 与注册顺序；
- ``execute_tool`` 的四种返回值形态归一化与三类错误边界（未注册 / TypeError / 其它异常）；
- ``get_capabilities``、``create_mcp_server`` 的工具注册与 ``get_protocol_handler`` 取回。

测试只构造 MCP ``Server`` 对象，不启动 stdio 服务、不访问网络；三个默认工具的注册是
纯内存操作。
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from mcp import types
from mcp.server.lowlevel import Server

from src.mcp_server.protocol_handler import (
    JSONRPCErrorCodes,
    ProtocolHandler,
    ToolDefinition,
    create_mcp_server,
    get_protocol_handler,
)

pytestmark = pytest.mark.unit

SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


def _handler_returning(value: Any) -> Any:
    """构造一个忽略入参、返回固定值的同步 handler。

    Args:
        value: 要返回的值。

    Returns:
        无参数 handler 函数。
    """

    def _inner() -> Any:
        """返回预设值。

        Returns:
            构造时传入的 ``value``。
        """
        return value

    return _inner


def _register_echo(handler: ProtocolHandler, name: str = "echo") -> None:
    """向注册表添加一个返回固定文本的工具。

    Args:
        handler: 目标注册表。
        name: 工具名。
    """
    handler.register_tool(
        name=name,
        description="Echo the input.",
        input_schema=SCHEMA,
        handler=lambda text="": text,
    )


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------


def test_register_tool_and_get_schemas() -> None:
    """注册顺序即 ``tools/list`` 顺序，schema 原样回给客户端。"""
    handler = ProtocolHandler()
    _register_echo(handler, "first")
    _register_echo(handler, "second")

    schemas = handler.get_tool_schemas()

    assert [tool.name for tool in schemas] == ["first", "second"]
    assert all(isinstance(tool, types.Tool) for tool in schemas)
    assert schemas[0].inputSchema == SCHEMA
    assert schemas[0].description == "Echo the input."


def test_register_duplicate_name_raises_value_error() -> None:
    """重名注册直接失败（不静默覆盖）。"""
    handler = ProtocolHandler()
    _register_echo(handler, "dup")

    with pytest.raises(ValueError, match="Tool 'dup' is already registered"):
        _register_echo(handler, "dup")


@pytest.mark.parametrize("name", ["", "   ", None])
def test_register_empty_name_raises_value_error(name: Any) -> None:
    """空名会让 tools/list 出现无法调用的条目，必须拒绝。"""
    with pytest.raises(ValueError, match="Tool name must be a non-empty string"):
        ProtocolHandler().register_tool(
            name=name,
            description="x",
            input_schema=SCHEMA,
            handler=lambda: "ok",
        )


def test_register_non_callable_handler_raises_type_error() -> None:
    """handler 不可调用时在注册期就失败。"""
    with pytest.raises(TypeError, match="must be callable"):
        ProtocolHandler().register_tool(
            name="broken",
            description="x",
            input_schema=SCHEMA,
            handler="not-callable",  # type: ignore[arg-type]
        )


def test_get_tool_and_list_tool_names() -> None:
    """``get_tool`` 未注册返回 None；``list_tool_names`` 保持注册顺序。"""
    handler = ProtocolHandler()
    _register_echo(handler, "b")
    _register_echo(handler, "a")

    definition = handler.get_tool("b")

    assert isinstance(definition, ToolDefinition)
    assert definition.name == "b"
    assert handler.get_tool("missing") is None
    assert handler.list_tool_names() == ["b", "a"]


def test_empty_registry_schemas_is_empty_list() -> None:
    """空注册表返回空 schema 列表而不是抛错。"""
    assert ProtocolHandler().get_tool_schemas() == []


# ---------------------------------------------------------------------------
# execute_tool：四种返回形态
# ---------------------------------------------------------------------------


def test_execute_tool_passes_arguments_as_kwargs() -> None:
    """``arguments`` 的关键字会展开给 handler。"""
    received: dict[str, Any] = {}

    def _capture(text: str = "") -> str:
        """记录入参并回显。

        Args:
            text: 调用方传入的文本。

        Returns:
            传入的文本。
        """
        received["text"] = text
        return text

    handler = ProtocolHandler()
    handler.register_tool("echo", "x", SCHEMA, _capture)

    result = asyncio.run(handler.execute_tool("echo", {"text": "hello"}))

    assert received == {"text": "hello"}
    assert result.isError is False
    assert result.content[0].text == "hello"


def test_execute_tool_returns_call_tool_result_untouched() -> None:
    """工具自己构造的 ``CallToolResult`` 原样返回（保留 isError）。"""
    original = types.CallToolResult(
        content=[types.TextContent(type="text", text="already built")],
        isError=True,
    )
    handler = ProtocolHandler()
    handler.register_tool("raw", "x", SCHEMA, _handler_returning(original))

    result = asyncio.run(handler.execute_tool("raw", {}))

    assert result is original
    assert result.isError is True


def test_execute_tool_wraps_plain_string() -> None:
    """``str`` 返回值包装成单个 TextContent。"""
    handler = ProtocolHandler()
    handler.register_tool("text", "x", SCHEMA, _handler_returning("## Markdown"))

    result = asyncio.run(handler.execute_tool("text", None))

    assert result.isError is False
    assert len(result.content) == 1
    assert isinstance(result.content[0], types.TextContent)
    assert result.content[0].text == "## Markdown"


def test_execute_tool_uses_content_block_list() -> None:
    """``list`` 返回值视为 content block 列表直接使用。"""
    blocks = [
        types.TextContent(type="text", text="first"),
        types.ImageContent(type="image", data="aGVsbG8=", mimeType="image/png"),
    ]
    handler = ProtocolHandler()
    handler.register_tool("blocks", "x", SCHEMA, _handler_returning(blocks))

    result = asyncio.run(handler.execute_tool("blocks", {}))

    assert result.isError is False
    assert result.content == blocks


def test_execute_tool_stringifies_other_objects() -> None:
    """其它对象兜底 ``str()`` 后包成文本块。"""
    handler = ProtocolHandler()
    handler.register_tool("obj", "x", SCHEMA, _handler_returning(42))

    result = asyncio.run(handler.execute_tool("obj", {}))

    assert result.isError is False
    assert result.content[0].text == "42"


def test_execute_tool_awaits_async_handler() -> None:
    """async handler 的返回值同样能被归一化。"""
    handler = ProtocolHandler()

    async def _async_handler() -> str:
        """返回异步结果。

        Returns:
            固定文本。
        """
        return "async ok"

    handler.register_tool("async", "x", SCHEMA, _async_handler)

    result = asyncio.run(handler.execute_tool("async", {}))

    assert result.isError is False
    assert result.content[0].text == "async ok"


# ---------------------------------------------------------------------------
# execute_tool：错误边界
# ---------------------------------------------------------------------------


def test_execute_tool_unknown_tool_lists_available_names() -> None:
    """未注册工具返回 isError 结果，并提示可用工具名。"""
    handler = ProtocolHandler()
    _register_echo(handler, "echo")

    result = asyncio.run(handler.execute_tool("missing", {}))

    assert result.isError is True
    text = result.content[0].text
    assert "Unknown tool: 'missing'" in text
    assert "echo" in text


def test_execute_tool_unknown_tool_with_empty_registry() -> None:
    """注册表为空时用 ``<none>`` 占位，而不是空字符串。"""
    result = asyncio.run(ProtocolHandler().execute_tool("missing", {}))

    assert result.isError is True
    assert "<none>" in result.content[0].text


def test_execute_tool_type_error_becomes_invalid_parameters() -> None:
    """``TypeError``（参数名/必填项不匹配）回显为可操作的 Invalid parameters。"""
    handler = ProtocolHandler()
    handler.register_tool("echo", "x", SCHEMA, lambda text: text)

    result = asyncio.run(handler.execute_tool("echo", {"wrong": "value"}))

    assert result.isError is True
    assert result.content[0].text.startswith("Invalid parameters: ")


def test_execute_tool_unexpected_error_hides_details() -> None:
    """其它异常一律降级为 Internal server error，不泄露内部细节。"""

    def _boom() -> str:
        """抛出带敏感信息的异常。

        Returns:
            永不返回。

        Raises:
            RuntimeError: 总是抛出。
        """
        raise RuntimeError("secret path C:/private/db")

    handler = ProtocolHandler()
    handler.register_tool("boom", "x", SCHEMA, _boom)

    result = asyncio.run(handler.execute_tool("boom", {}))

    assert result.isError is True
    assert result.content[0].text == "Internal server error"
    assert "secret" not in result.content[0].text


def test_execute_tool_non_object_arguments_are_rejected() -> None:
    """非对象 ``arguments`` 按参数非法处理，而不是让协议会话断掉。"""
    handler = ProtocolHandler()
    handler.register_tool("echo", "x", SCHEMA, lambda: "ok")

    result = asyncio.run(handler.execute_tool("echo", ["bad"]))  # type: ignore[arg-type]

    assert result.isError is True
    assert "arguments must be a JSON object" in result.content[0].text


# ---------------------------------------------------------------------------
# capabilities / server 装配
# ---------------------------------------------------------------------------


def test_get_capabilities_declares_tools() -> None:
    """capabilities 固定为 ``{"tools": {}}``（不声明 listChanged）。"""
    assert ProtocolHandler().get_capabilities() == {"tools": {}}


def test_jsonrpc_error_codes() -> None:
    """错误码常量表必须与 JSON-RPC 2.0 规范一致。"""
    assert JSONRPCErrorCodes.PARSE_ERROR == -32700
    assert JSONRPCErrorCodes.INVALID_REQUEST == -32600
    assert JSONRPCErrorCodes.METHOD_NOT_FOUND == -32601
    assert JSONRPCErrorCodes.INVALID_PARAMS == -32602
    assert JSONRPCErrorCodes.INTERNAL_ERROR == -32603


def test_create_mcp_server_registers_three_default_tools() -> None:
    """``create_mcp_server`` 注册三个项目自带工具，并可取回同一个注册表。"""
    server = create_mcp_server("test-server", "0.0.1")

    handler = get_protocol_handler(server)

    assert isinstance(server, Server)
    assert isinstance(handler, ProtocolHandler)
    assert handler.list_tool_names() == [
        "query_knowledge_hub",
        "list_collections",
        "get_document_summary",
    ]


def test_create_mcp_server_without_tools() -> None:
    """``register_tools=False`` 得到只有 handler 没有工具的空服务器。"""
    handler = ProtocolHandler()

    server = create_mcp_server("empty", "0.0.1", protocol_handler=handler, register_tools=False)

    assert get_protocol_handler(server) is handler
    assert handler.list_tool_names() == []


def test_create_mcp_server_uses_injected_handler() -> None:
    """注入的 handler 被复用（不是新建的空表）。"""
    handler = ProtocolHandler()
    _register_echo(handler, "custom")

    server = create_mcp_server("custom", "1.2.3", protocol_handler=handler, register_tools=False)

    assert get_protocol_handler(server) is handler
    assert handler.list_tool_names() == ["custom"]


def test_create_mcp_server_raises_on_duplicate_tool() -> None:
    """注入的 handler 已含同名工具时，注册默认工具会立刻失败。"""
    handler = ProtocolHandler()
    _register_echo(handler, "list_collections")

    with pytest.raises(ValueError, match="already registered"):
        create_mcp_server("dup", "0.0.1", protocol_handler=handler)


def test_get_protocol_handler_rejects_foreign_server() -> None:
    """不是由 ``create_mcp_server`` 创建的 Server 会得到可操作的错误。"""
    with pytest.raises(ValueError, match="was not created by create_mcp_server"):
        get_protocol_handler(Server("foreign"))
