"""MCP 协议处理层：工具注册表、schema 暴露、工具调用的统一执行与错误归一化。

为什么存在这个模块
------------------
MCP SDK 的 ``Server`` 只提供"注册回调"的钩子，协议细节（``tools/list`` 返回什么结构、
``tools/call`` 的四种返回值形态、异常如何变成 isError 结果）全部落在使用方身上。如果不
把这层收口，三个工具里就会各写一遍 try/except 与内容块组装——错误文案不一致、堆栈泄露、
未注册工具直接抛异常断连等问题必然出现。

它在整条流水线中的位置：

    MCP 客户端 ──JSON-RPC──> server.py(stdio)
                                  │  @server.list_tools / @server.call_tool
                                  ▼
                            ProtocolHandler（本模块）
                                  │  按 name 查 ToolDefinition
                                  ▼
                tools/{query_knowledge_hub,list_collections,get_document_summary}

设计原则：
- **单一职责**：本模块只认识"工具名 → 可调用对象 + JSON Schema"，不认识 Chroma、不认识
  Settings；工具自身的业务失败由工具自己包装成内容块，本层只兜住"未注册 / 参数错 / 未知异常"。
- **错误不外泄**：任何未预期异常只向客户端回 "Internal server error"（不带堆栈、不带路径），
  完整堆栈写 stderr 日志——MCP 客户端的错误信息会直接展示给最终用户。
- **四形态兼容**：handler 可以返回 ``CallToolResult`` / ``str`` / ``content 列表`` / 任意对象，
  本层统一归一化成 ``CallToolResult``，让工具作者不必关心协议结构。
- **可测试**：``create_mcp_server`` 会把 handler 挂到 ``server._protocol_handler``，
  测试可以直接 ``get_protocol_handler(server)`` 拿到注册表，无需模拟 stdio。

注意事项：
- **不要**在模块顶层 import 三个工具：工具模块会 import 本模块的类型注解，顶层互导会形成
  循环导入（在 MCP 客户端冷启动时表现为 ImportError 而不是好查的循环提示）。
  ``_register_default_tools`` 里的 import 是**函数内延迟导入**，就是为了留出这个安全边界。
- 本模块所有日志都走 stderr（``get_logger`` 已固定 stream），stdout 是协议专线。
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from mcp import types
from mcp.server.lowlevel import Server

from src.observability.logger import get_logger

logger: logging.Logger = get_logger("modular-rag.mcp.protocol")

# 工具 handler 的调用契约：位置参数由 ``arguments`` 的关键字展开而来。
# 允许返回任意形态，由 ProtocolHandler 归一化（见 execute_tool 的四种分支）。
ToolHandler = Callable[..., Any]


class JSONRPCErrorCodes:
    """JSON-RPC 2.0 / MCP 规范使用的错误码常量表。

    这些常量当前不直接参与 stdio 传输（MCP SDK 自己负责 JSON-RPC 帧的错误码），
    保留在本模块是为了两件事：① 工具层若需要往 ``structuredContent`` 里带错误码时
    有唯一事实来源；② 未来接入自研传输层时不必再去翻规范。

    Attributes:
        PARSE_ERROR: 报文不是合法 JSON（-32700）。
        INVALID_REQUEST: JSON 合法但不是合法请求对象（-32600）。
        METHOD_NOT_FOUND: 方法名不存在（-32601），对应"调用了未注册的工具"。
        INVALID_PARAMS: 参数不合法（-32602），对应 handler 抛 ``TypeError`` 的场景。
        INTERNAL_ERROR: 服务端内部错误（-32603），对应"其余一切异常"。

    Example:
        >>> JSONRPCErrorCodes.INVALID_PARAMS
        -32602
    """

    PARSE_ERROR: int = -32700
    INVALID_REQUEST: int = -32600
    METHOD_NOT_FOUND: int = -32601
    INVALID_PARAMS: int = -32602
    INTERNAL_ERROR: int = -32603


@dataclass
class ToolDefinition:
    """一个已注册工具的完整定义（名字 + 描述 + JSON Schema + 可调用对象）。

    Attributes:
        name: 工具名，客户端在 ``tools/call`` 里用它寻址；全局唯一（重名注册直接报错）。
        description: 面向 LLM 的自然语言说明。**这是模型决定是否调用该工具的主要依据**，
            因此必须写清"能做什么 / 输入什么 / 返回什么"，而不是内部实现细节。
        input_schema: JSON Schema（dict），``tools/list`` 原样回给客户端，
            MCP SDK 还会用它校验 ``tools/call`` 的入参。
        handler: 实际执行体。可以是 ``async def``，也可以是普通函数（本层用
            ``inspect.isawaitable`` 兼容两种形态，便于单元测试直接传同步桩）。

    Example:
        >>> definition = ToolDefinition(
        ...     name="echo",
        ...     description="Echo back the input.",
        ...     input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
        ...     handler=lambda text: text,
        ... )
        >>> definition.name
        'echo'

    Note:
        ``input_schema`` 必须是 object-rooted 的 JSON Schema：MCP 的 ``tools/call``
        参数永远是一个对象，根节点写成 array/string 会让客户端无法构造入参。
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler


@dataclass
class ProtocolHandler:
    """工具注册表与统一的工具执行入口（协议层唯一的可变状态）。

    Attributes:
        _tools: 工具名 → :class:`ToolDefinition` 的注册表。用 dict 而非 list 是为了
            ``tools/call`` 走 O(1) 查找；插入顺序同时就是 ``tools/list`` 的返回顺序，
            因此注册顺序即客户端看到的顺序（query → list → summary 是刻意安排的）。

    Example:
        >>> handler = ProtocolHandler()
        >>> handler.register_tool(
        ...     name="ping",
        ...     description="Health check.",
        ...     input_schema={"type": "object", "properties": {}},
        ...     handler=lambda: "pong",
        ... )
        >>> [tool.name for tool in handler.get_tool_schemas()]
        ['ping']

    Note:
        **不要**在请求处理中途修改注册表：stdio 传输下注册与调用可能来自不同线程，
        dict 的"边遍历边改"会抛 ``RuntimeError: dictionary changed size during iteration``。
        本项目所有注册都发生在 ``create_mcp_server`` 里（协议循环启动之前），运行期只读。
    """

    _tools: dict[str, ToolDefinition] = field(default_factory=dict)

    def register_tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: ToolHandler,
    ) -> None:
        """注册一个工具（必须在协议循环启动前调用）。

        Args:
            name: 工具名，MCP 客户端用它寻址；不能为空。
            description: 面向 LLM 的功能说明。
            input_schema: object-rooted JSON Schema。
            handler: 可调用对象；async / sync 均可。

        Returns:
            None。

        Raises:
            ValueError: ``name`` 为空/全空白，或同名工具已注册时。
            TypeError: ``handler`` 不可调用时。

        Note:
            重名**不**做"覆盖"而是报错：静默覆盖会让"我注册了新实现但客户端调到的还是旧的"
            这类问题极难定位，而启动期直接失败能立刻暴露装配错误。
        """
        # Step 1: 名字是协议寻址键，空名会让 tools/list 出现无法调用的条目。
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool name must be a non-empty string")

        # Step 2: 先校验可调用性，避免把一个"看起来注册成功、调用时才炸"的工具放进表里。
        if not callable(handler):
            raise TypeError(f"Handler for tool '{name}' must be callable")

        # Step 3: 重名直接失败（启动期装配错误应该在启动期暴露，而不是运行期被静默覆盖）。
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered")

        # Step 4: 入表。dict 保留插入顺序，因此这里决定了 tools/list 的展示顺序。
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            input_schema=input_schema,
            handler=handler,
        )

    def get_tool_schemas(self) -> list[types.Tool]:
        """构造 ``tools/list`` 的响应体。

        Args:
            无。

        Returns:
            ``types.Tool`` 列表，顺序与注册顺序一致；未注册任何工具时返回空列表。

        Raises:
            无。构造 ``types.Tool`` 时 pydantic 校验失败只可能源于本模块自身传入了
            非法字段，属于编程错误，会让异常直接冒泡（而不是返回残缺的工具列表）。

        Note:
            每次调用都新建 ``types.Tool`` 对象（而不是缓存）：pydantic 模型是可变的，
            缓存后一旦某处改了它，后续所有客户端的 ``tools/list`` 都会被污染。
        """
        # Step 1: 逐个把内部定义翻译成 MCP 协议类型；inputSchema 是必填字段，名字不能改。
        return [
            types.Tool(
                name=definition.name,
                description=definition.description,
                inputSchema=definition.input_schema,
            )
            for definition in self._tools.values()
        ]

    def get_tool(self, name: str) -> ToolDefinition | None:
        """按名字取工具定义（供测试与调试使用）。

        Args:
            name: 工具名。

        Returns:
            命中的 :class:`ToolDefinition`；未注册时返回 None（本方法不抛异常，
            调用方需要区分"未注册"与"注册了但执行失败"两种语义）。

        Raises:
            无。
        """
        return self._tools.get(name)

    def list_tool_names(self) -> list[str]:
        """返回全部已注册工具名（注册顺序）。

        Args:
            无。

        Returns:
            工具名列表；空注册表返回空列表。

        Raises:
            无。

        Note:
            未注册工具的报错信息会带上这份列表，让用户当场看出"是不是名字拼错了"。
        """
        return list(self._tools.keys())

    async def execute_tool(self, name: str, arguments: dict[str, Any] | None) -> types.CallToolResult:
        """执行一个工具调用，并把一切失败翻译成 ``isError=True`` 的协议结果。

        Args:
            name: 工具名（来自 ``tools/call`` 报文的 ``params.name``）。
            arguments: 工具入参（来自 ``params.arguments``）；None 等价于空 dict
                ——有些客户端在无参数工具上会省略该字段。

        Returns:
            ``types.CallToolResult``：成功时 ``isError=False``，内容块由 handler 的返回值
            归一化而来；失败时 ``isError=True`` 且只含一条 TextContent。

        Raises:
            无。**本方法刻意不向上抛异常**：stdio 传输下未捕获的异常会让整条会话不可用，
            而 MCP 协议的设计意图就是"工具失败也作为结果返回给模型看"。

        Note:
            ``TypeError`` 被单独接住并报 "Invalid parameters"：客户端漏传必填字段、
            写错参数名（如把 ``top_k`` 写成 ``topK``）时 Python 直接抛 ``TypeError``，
            这条信息可操作，应该原样回给用户；其余异常一律降级为 "Internal server error"，
            完整堆栈只进 stderr 日志，绝不出现在协议响应里。
        """
        # Step 1: 查注册表。未注册属于"客户端调错了名字"，回一个可操作的提示并列出可用工具。
        definition = self._tools.get(name)
        if definition is None:
            available = ", ".join(self.list_tool_names()) or "<none>"
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=f"Unknown tool: '{name}'. Available tools: {available}",
                    )
                ],
                isError=True,
            )

        # Step 2: 规范化入参。None 视为"没有参数"，避免 **None 直接 TypeError。
        # 客户端偶尔会传非对象（数组/字符串）——按"参数非法"回给调用方，而不是让
        # dict(...) 在 try 之外抛异常（那会让整条 stdio 会话断掉）。
        try:
            kwargs: dict[str, Any] = dict(arguments or {})
        except (TypeError, ValueError):
            logger.warning("Tool '%s' received non-object arguments: %r", name, arguments)
            return self._error_result(
                "Invalid parameters: arguments must be a JSON object with named fields."
            )

        # Step 3: 执行并兜住三类结果：正常返回、参数错误、其它内部错误。
        try:
            # 工具 handler 既可能是 async def，也可能是同步函数（测试桩常用同步形式），
            # 因此先拿到返回值再判断是否需要 await，两种形态都能正确执行。
            result = definition.handler(**kwargs)
            if inspect.isawaitable(result):
                result = await result
        except TypeError as exc:
            # 参数名/必填项不匹配：这类错误信息对使用者可操作，原样回显（不含堆栈）。
            logger.warning("Invalid parameters for tool '%s': %s", name, exc)
            return self._error_result(f"Invalid parameters: {exc}")
        except Exception as exc:  # noqa: BLE001 - 协议层必须兜住一切，否则会话直接断
            # 业务异常一律不泄露细节给客户端：路径、连接串、密钥片段都可能出现在异常文本里。
            # 完整堆栈写 stderr，供运维在服务端日志里定位（logger.exception 自带 traceback）。
            logger.exception("Tool '%s' failed unexpectedly: %s", name, exc)
            return self._error_result("Internal server error")

        # Step 4: 四形态归一化——工具作者可以按最自然的形态返回，协议结构由本层负责。
        return self._normalize_result(result)

    def get_capabilities(self) -> dict[str, Any]:
        """返回本 Server 的 MCP capabilities 声明。

        Args:
            无。

        Returns:
            ``{"tools": {}}``：声明"我提供工具"，且工具列表不随会话变化（无 listChanged）。

        Raises:
            无。

        Note:
            当前 MCP SDK 的 ``Server.create_initialization_options`` 会自行推导 capabilities，
            本方法主要供自定义传输层或测试断言使用。
        """
        # tools 的子键保持为空 dict：MCP 规范里它表示"不支持 tools/list_changed 通知"。
        return {"tools": {}}

    @staticmethod
    def _error_result(message: str) -> types.CallToolResult:
        """把一段纯文本包装成 ``isError=True`` 的工具结果。

        Args:
            message: 面向客户端的错误文案（**不得**包含堆栈或内部路径）。

        Returns:
            只含一个 TextContent 的 CallToolResult，``isError=True``。

        Raises:
            无。
        """
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=message)],
            isError=True,
        )

    @staticmethod
    def _normalize_result(result: Any) -> types.CallToolResult:
        """把 handler 的返回值归一化成 ``types.CallToolResult``（四种形态）。

        Args:
            result: handler 的原始返回值。支持四种形态：
                ① ``types.CallToolResult``——原样返回（工具自己决定 isError 与结构化内容）；
                ② ``str``——包成单个 TextContent；
                ③ ``list``——视为 content block 列表直接使用；
                ④ 其它对象——``str()`` 后包成单个 TextContent（兜底，至少让模型看到点东西）。

        Returns:
            归一化后的 ``types.CallToolResult``。

        Raises:
            无。形态判断只做 isinstance，不会去校验内容块的具体类型——那样会把
            "工具返回了非法内容块"变成协议层的 TypeError，反而不如让 pydantic 在序列化时
            报出更精确的字段错误。

        Note:
            形态顺序不能调换：``CallToolResult`` 优先，因为它是唯一能携带 ``isError`` 的形态，
            若先判断 list 会把它误当成内容块列表（它不是 list 的子类，但保持顺序仍更清晰）。
        """
        # 形态 ①：工具已经构造好协议对象——不要再包一层，否则客户端会看到嵌套的文本。
        if isinstance(result, types.CallToolResult):
            return result

        # 形态 ②：纯文本是最常见的形态（list_collections / get_document_summary 的 Markdown）。
        if isinstance(result, str):
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=result)],
                isError=False,
            )

        # 形态 ③：content block 列表（query 工具返回 TextContent + ImageContent + References）。
        if isinstance(result, list):
            return types.CallToolResult(content=result, isError=False)

        # 形态 ④：任意对象兜底——str() 而非 json.dumps，避免不可序列化对象二次报错。
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=str(result))],
            isError=False,
        )


def _register_default_tools(protocol_handler: ProtocolHandler) -> None:
    """把项目自带的三个工具注册进 handler（顺序即 ``tools/list`` 展示顺序）。

    Args:
        protocol_handler: 待填充的注册表。

    Returns:
        None。

    Raises:
        ValueError: 任一工具名已被注册时（由 :meth:`ProtocolHandler.register_tool` 抛出）。
        ImportError: 工具模块缺失时（装配错误，应在启动期暴露）。

    Note:
        **函数内** import 三个工具模块，不能提到模块顶层：工具模块需要用
        ``ProtocolHandler`` 的注解（TYPE_CHECKING 下），顶层互导会形成循环导入。
        顺序刻意是"主检索工具 → 集合列表 → 文档摘要"：模型最常用的排在最前面。
    """
    # Step 1: 延迟 import，逐个模块取 register_tool（模块级函数，避免跨模块共享单例）。
    from src.mcp_server.tools.get_document_summary import register_tool as register_summary
    from src.mcp_server.tools.list_collections import register_tool as register_list
    from src.mcp_server.tools.query_knowledge_hub import register_tool as register_query

    # Step 2: 依次注册。任一失败都会中断启动——宁可起不来，也不要起一个缺工具的 Server。
    for register in (register_query, register_list, register_summary):
        register(protocol_handler)


def create_mcp_server(
    server_name: str,
    server_version: str,
    protocol_handler: ProtocolHandler | None = None,
    register_tools: bool = True,
) -> Server:
    """创建并装配 MCP ``Server``（本项目的唯一服务器装配入口）。

    Args:
        server_name: 暴露在 ``initialize`` 响应里的服务名。
        server_version: 服务版本号（语义化版本字符串）。
        protocol_handler: 可注入的注册表；None 表示新建一个。
        register_tools: 是否注册项目自带的三个工具。测试若要"只有 handler 没有工具"的
            空服务器，传 False。

    Returns:
        装配完成的 ``mcp.server.lowlevel.Server``，其 ``_protocol_handler`` 属性指向
        实际使用的注册表（用 :func:`get_protocol_handler` 取回）。

    Raises:
        ValueError: 注入的 handler 已含同名工具且 ``register_tools=True`` 时
            （由 ``register_tool`` 的重名检查抛出）。

    Note:
        两个装饰器 handler 都只做**委托**，不在这里写任何业务逻辑：协议层与工具层的边界
        一旦模糊，测试就必须同时模拟 stdio 与业务依赖，成本会成倍上升。
    """
    # Step 1: 拿到注册表——注入优先，缺省新建（测试与 Dashboard 都走这条路径）。
    handler = protocol_handler if protocol_handler is not None else ProtocolHandler()

    # Step 2: 注册项目自带工具。放在 Server 构造之前：装配错误应在协议循环启动前暴露。
    if register_tools:
        _register_default_tools(handler)

    # Step 3: 构造 lowlevel Server。version 会随 initialize 响应回给客户端。
    server: Server = Server(server_name, version=server_version)

    @server.list_tools()
    async def _list_tools() -> list[types.Tool]:
        """``tools/list`` 的协议 handler：直接回注册表的 schema 列表。

        Args:
            无（MCP SDK 调用时不传业务参数）。

        Returns:
            ``types.Tool`` 列表，顺序与注册顺序一致。

        Raises:
            无。
        """
        # 协议层不做过滤/分页：工具数量是个位数，客户端一次拿到全量最简单。
        return handler.get_tool_schemas()

    @server.call_tool()
    async def _call_tool(tool_name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        """``tools/call`` 的协议 handler：把调用转给注册表并原样返回结果。

        Args:
            tool_name: 客户端指定的工具名。
            arguments: 已由 MCP SDK 按 inputSchema 校验过的入参（可能为空 dict）。

        Returns:
            ``types.CallToolResult``：成功/失败都由 :meth:`ProtocolHandler.execute_tool`
            归一化，SDK 检测到该类型会直接作为 ``ServerResult`` 返回。

        Raises:
            无。所有异常在 ``execute_tool`` 内部已转成 isError 结果。
        """
        # 唯一职责是委托：任何业务判断写在这里都会让"协议层"变成第二个业务层。
        return await handler.execute_tool(tool_name, arguments)

    # Step 4: 把注册表挂到 server 上，供 get_protocol_handler / 测试取回。
    # 用 setattr 而不是属性赋值：Server 是第三方类，不保证允许属性声明（也没有 __slots__，
    # 但显式 setattr 让类型检查器与读者都清楚这是"外部附加"的属性）。
    setattr(server, "_protocol_handler", handler)  # noqa: B010 - 有意附加到第三方实例

    return server


def get_protocol_handler(server: Server) -> ProtocolHandler:
    """取回 ``create_mcp_server`` 挂载在 server 上的注册表。

    Args:
        server: 由 :func:`create_mcp_server` 创建的服务器实例。

    Returns:
        该服务器实际使用的 :class:`ProtocolHandler`。

    Raises:
        ValueError: server 不是本模块创建的（没有 ``_protocol_handler`` 属性）时，
            说明调用方绕过了装配入口，测试会因此一直拿到空注册表却查不出原因。

    Note:
        返回的是**同一对象**（不是拷贝）：测试可以通过它检查/追加工具，
        但不要在协议运行期间追加（见 ProtocolHandler 的注意事项）。
    """
    # Step 1: getattr 取附加属性；缺失即说明 server 来源不对，直接给出可操作的错误。
    handler = getattr(server, "_protocol_handler", None)
    if not isinstance(handler, ProtocolHandler):
        raise ValueError(
            "This server was not created by create_mcp_server(); "
            "no ProtocolHandler is attached to it."
        )
    return handler
