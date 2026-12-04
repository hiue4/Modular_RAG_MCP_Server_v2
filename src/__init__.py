"""Modular RAG MCP Server 源码根包。

子包划分（与规格第 1.3 节的目录树一致）：

- ``core``：配置、共享数据契约、分词器、查询引擎、响应组装、trace。
- ``ingestion``：六阶段摄取流水线与四存储写入。
- ``libs``：可插拔抽象层（LLM / Embedding / Loader / Splitter / VectorStore / Reranker / Evaluator）。
- ``mcp_server``：stdio JSON-RPC 服务端与三个工具。
- ``observability``：日志、Streamlit Dashboard、评估体系。

设计原则：
- 包导入必须零副作用（不建目录、不读配置、不发网络请求），否则测试与 MCP 启动都会变慢。
- 依赖方向严格单向：``mcp_server → core/observability``，``ingestion → libs/core``，
  ``libs → core``；反向依赖只允许出现在工厂函数内部的惰性 import 中。
"""
