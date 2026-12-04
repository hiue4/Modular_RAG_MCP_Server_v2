"""核心响应包：引用生成、MCP 响应组装与多模态图片装配的统一出口。

为什么存在这个模块
------------------
MCP 工具需要的是"可直接返回给客户端"的内容块，而不是零散的 Citation / ImageContent
对象。本包把三个职责单一的模块（citation_generator / response_builder /
multimodal_assembler）组织成稳定 API，调用方只需要 ``ResponseBuilder.build()`` 与
``MCPToolResponse.to_mcp_content()`` 两步。

它在流水线中的位置
------------------
    List[RetrievalResult]
        └── ResponseBuilder.build() → MCPToolResponse
              ├── CitationGenerator（[n] 引用与摘要）
              ├── MultimodalAssembler（图片 base64）
              └── to_mcp_content() → TextContent + ImageContent + References JSON

设计原则：
- **公共符号最小化**：只导出 ResponseBuilder / MCPToolResponse / Citation /
  CitationGenerator / MultimodalAssembler 与两个内部数据类型；常量通过具体模块访问。
- **惰性重依赖**：``multimodal_assembler`` 的图片处理只在 ``ResponseBuilder`` 真正
  装配图片时加载（见 response_builder.py 的 property），本包导入本身很轻。
- **契约稳定**：``MCPToolResponse.to_mcp_content`` 的块顺序（Text → Image → References）
  是跨模块契约，任何改动都要同步 MCP 工具与测试。

注意事项：
- ``ImageContent`` 在 ``multimodal_assembler`` 中是项目自定义 dataclass（带 caption），
  与 ``mcp.types.ImageContent`` 同名但不是同一个类；从本包导入时请注意来源。
- 本包不依赖 ``src.mcp_server``，避免 core → server 的反向依赖。
"""

from __future__ import annotations

from src.core.response.citation_generator import Citation, CitationGenerator
from src.core.response.multimodal_assembler import (
    IMAGE_PLACEHOLDER_PATTERN,
    MAGIC_BYTES,
    MIME_TYPE_MAP,
    ImageContent,
    ImageReference,
    MultimodalAssembler,
)
from src.core.response.response_builder import MCPToolResponse, ResponseBuilder

__all__ = [
    # 引用
    "Citation",
    "CitationGenerator",
    # MCP 响应
    "MCPToolResponse",
    "ResponseBuilder",
    # 多模态
    "MultimodalAssembler",
    "ImageReference",
    "ImageContent",
    "MIME_TYPE_MAP",
    "MAGIC_BYTES",
    "IMAGE_PLACEHOLDER_PATTERN",
]
