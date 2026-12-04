"""MCP Server 包：stdio 进程外壳（server）、协议处理层（protocol_handler）与工具集（tools）。

为什么存在这个包
----------------
MCP 客户端的连接对象是这个包，而不是某一组函数：``main.py`` 拉起进程后，stdin/stdout
上的 JSON-RPC 由 :mod:`src.mcp_server.server` 承接、由 :mod:`src.mcp_server.protocol_handler`
路由到 :mod:`src.mcp_server.tools` 里的具体工具。三层职责刻意分开：

    server.py           进程级关注点：stdio 传输、日志改道 stderr、重依赖预导入
    protocol_handler.py 协议级关注点：工具注册表、schema 暴露、结果/异常归一化
    tools/*.py          业务级关注点：混合检索、集合枚举、文档摘要

设计原则：
- **导入轻量**：本 ``__init__`` 不做任何 re-export（``from src.mcp_server import server``
  之类）。MCP 进程的启动顺序很敏感（日志必须先改道、重模块必须先预导入），
  包导入期一旦顺带拉起 chromadb，就会破坏 ``server.py`` 里精心安排的顺序。
- **依赖单向**：tools → core/libs，protocol_handler → mcp.types，server → 前三者；
  反向依赖（tools import server）一律禁止。

注意事项：
- 需要服务器对象请显式 ``from src.mcp_server.protocol_handler import create_mcp_server``，
  不要期望在本包里拿到快捷入口。
"""
