"""MCP 工具集包：``query_knowledge_hub`` / ``list_collections`` / ``get_document_summary``。

为什么存在这个包
----------------
三个工具是 MCP 客户端能看到的全部能力，它们共享同一套约定，因此放在同一个包里：
每个模块都导出 ``TOOL_NAME`` / ``TOOL_DESCRIPTION`` / ``TOOL_INPUT_SCHEMA`` /
``register_tool(protocol_handler)``，并且各自维护一个进程级工具单例（缓存 Chroma 连接、
Embedding 客户端与 reranker）。协议层只认这四个名字，新增工具不需要改任何既有工具。

设计原则：
- **零副作用注册**：``register_tool`` 只往注册表里塞"名字 + schema + 可调用对象"，
  不实例化工具、不读配置、不建连接——Server 启动必须瞬间完成。
- **失败归一**：每个 handler 都把异常转成 ``isError=True`` 的 ``CallToolResult``，
  stdio 协议下未捕获异常会直接断会话。
- **本 ``__init__`` 不 import 任何工具模块**（重要）。

注意事项：
- 为什么不在这里 re-export 三个工具：工具模块需要引用 ``protocol_handler`` 的类型注解，
  而 ``protocol_handler._register_default_tools`` 又需要在函数内导入工具模块。
  包级 re-export 会把这条"延迟导入"的安全边界变成模块级循环导入——症状是
  ``ImportError: cannot import name ... (most likely due to a circular import)``，
  而且只在特定启动顺序下出现。需要工具模块请显式导入完整路径。
"""
