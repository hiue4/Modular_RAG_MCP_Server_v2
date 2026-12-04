"""MCP 响应组装：把检索结果变成 Markdown 正文 + 引用 + 图片内容块。

为什么存在这个模块
------------------
MCP 工具最终要返回 ``CallToolResult.content``：一个既能被人类阅读（Markdown）、又能被
客户端程序消费（structuredContent）的响应。本模块把 Citation、MultimodalAssembler 与
Markdown 排版粘合起来，并保证一个关键兼容性约束——**第一块内容永远是 TextContent**：
旧客户端可能只认识文本块，图片与结构化引用只能作为追加内容。

它在流水线中的位置
------------------
    List[RetrievalResult]（HybridSearch + CoreReranker 之后）
        └── ResponseBuilder.build()
              ├── CitationGenerator.generate()       → 引用编号与摘要
              ├── _build_markdown_content()          → "## 检索结果" + [n] 标记
              ├── MultimodalAssembler.assemble()     → ImageContent（base64）
              └── MCPToolResponse.to_mcp_content()   → TextContent + ImageContent + References
        └── MCP 工具 query_knowledge_hub → CallToolResult

设计原则：
- **文本优先**：第一块必为 TextContent；图片块追加在后；最后才是 References JSON。
- **空结果也优雅**：没有命中时返回"未找到相关结果 + 建议"的 Markdown，而不是空字符串。
- **惰性多模态**：MultimodalAssembler 在 property 内 import，避免 response 包内部的
  循环导入，也让纯文本场景完全不加载图片处理代码。
- **可配置展示量**：``max_results_in_content`` 控制正文展示条数，避免 20 条结果把
  Markdown 撑到几千行；超出部分用 "...还有 N 条" 提示。

注意事项：
- References JSON 放在最后一块 TextContent 里（而不是塞进第一块），这样客户端可以
  单独解析结构化引用，不影响正文阅读。
- ``has_images`` / ``image_count`` 同时出现在 structuredContent.metadata 与 References
  JSON 中：前者给程序读，后者给"只看最后一块"的客户端读。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mcp import types

from src.core.response.citation_generator import Citation, CitationGenerator
from src.core.types import RetrievalResult
from src.observability.logger import get_logger

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查期存在
    from src.core.response.multimodal_assembler import MultimodalAssembler

logger = get_logger("modular-rag.response.response_builder")

# 正文默认最多展示 5 条：再多会让 Markdown 冗长，客户端通常也用不了那么多细节。
DEFAULT_MAX_RESULTS_IN_CONTENT = 5

# 正文摘要默认上限（字符）。CitationGenerator 内部默认 200，这里留更宽松的展示上限。
DEFAULT_SNIPPET_MAX_LENGTH = 300

# References JSON 块的固定前缀；客户端可据此定位结构化引用。
REFERENCES_HEADER = "\n---\n**References (JSON):**\n"


@dataclass
class MCPToolResponse:
    """MCP 工具的统一返回结构。

    Attributes:
        content: Markdown 正文，含 ``[1][2]`` 引用标记。
        citations: 引用列表，与正文编号一一对应。
        metadata: 响应级元数据（query/result_count/collection/has_images/image_count）。
        is_empty: 是否为空结果响应（供 MCP 层决定 isError 与提示文案）。
        image_contents: MCP SDK 的图片内容块列表（base64 已编码）。

    Example:
        >>> response = MCPToolResponse(content="## 检索结果\\n\\n### [1] 结果 1")
        >>> response.to_mcp_content()[0].type
        'text'
        >>> response.has_images
        False

    Note:
        ``to_mcp_content`` 的顺序契约（TextContent → ImageContent → References）是
        MCP 兼容性的核心，不要为了"好看"把图片放到第一块。
    """

    content: str
    citations: list[Citation] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    is_empty: bool = False
    image_contents: list[types.ImageContent] = field(default_factory=list)

    @property
    def has_images(self) -> bool:
        """是否包含图片内容块。

        Args:
            无。
        Returns:
            True 表示 ``image_contents`` 非空。

        Raises:
            无。

        Note:
            MCP 工具用它填充 References JSON 的 ``has_images`` 字段。
        """
        return bool(self.image_contents)

    def to_dict(self) -> dict[str, Any]:
        """序列化为 MCP ``structuredContent`` 兼容的 dict。

        Args:
            无。
        Returns:
            ``{"content": str, "structuredContent": {"citations": [...],
            "metadata": {...}, "isEmpty": bool}}``。

        Raises:
            无。

        Note:
            ``citations`` 逐项调用 ``Citation.to_dict()``（已做 score round 4 与空字段
            省略）；``metadata`` 是浅拷贝，调用方修改不会回写本对象。
        """
        return {
            "content": self.content,
            "structuredContent": {
                "citations": [citation.to_dict() for citation in self.citations],
                "metadata": dict(self.metadata),
                "isEmpty": self.is_empty,
            },
        }

    def to_mcp_content(self) -> list[types.TextContent | types.ImageContent]:
        """转换为 MCP ``CallToolResult.content`` 内容块列表。

        Args:
            无。
        Returns:
            内容块列表：第一块必为 ``TextContent``（Markdown 正文）→ 全部
            ``ImageContent`` → citations/metadata 非空时追加一块 References JSON
            ``TextContent``。

        Raises:
            无。JSON 序列化失败时降级为 ``str``（极端情况：metadata 含不可序列化对象）。

        Note:
            References JSON 里重复放 ``has_images`` / ``image_count``：某些客户端只读
            最后一块文本，不解析 structuredContent。
        """
        # 第一块：Markdown 正文。这是最低兼容性保证，所有客户端都认识 text 类型。
        blocks: list[types.TextContent | types.ImageContent] = [
            types.TextContent(type="text", text=self.content)
        ]

        # 第二段：图片内容块。保持调用方/装配器给出的顺序，客户端按序渲染。
        blocks.extend(self.image_contents)

        # 第三段：结构化引用。仅在有引用或元数据时追加，避免空结果多一块噪声。
        if self.citations or self.metadata:
            references: dict[str, Any] = {
                "citations": [citation.to_dict() for citation in self.citations],
                "has_images": self.has_images,
                "image_count": len(self.image_contents),
            }
            if self.metadata:
                references["metadata"] = dict(self.metadata)
            try:
                payload = json.dumps(references, ensure_ascii=False, indent=2, default=str)
            except (TypeError, ValueError):
                # 极端情况（自定义对象连 default=str 都失败）：整体降级为字符串，绝不让
                # 响应构建失败。
                payload = json.dumps(
                    {key: str(value) for key, value in references.items()},
                    ensure_ascii=False,
                    indent=2,
                )
            blocks.append(
                types.TextContent(
                    type="text",
                    text=f"{REFERENCES_HEADER}```json\n{payload}\n```",
                )
            )
        return blocks


class ResponseBuilder:
    """把检索结果组装成 :class:`MCPToolResponse`。

    职责：
    - 生成引用并排版 Markdown 正文；
    - 组装响应级 metadata；
    - 可选装配图片内容块（惰性创建 MultimodalAssembler）；
    - 空结果时生成带建议的友好响应。

    设计原则：
    - 引用生成器与多模态装配器均可注入，测试可完全离线；
    - 多模态装配器惰性创建，纯文本场景不加载图片处理代码；
    - 正文展示条数可配置，超出部分用"还有 N 条"提示，保持响应体量可控。

    Attributes:
        _citation_generator: 引用生成器。
        _multimodal_assembler: 注入或惰性创建的多模态装配器。
        _max_results_in_content: 正文最多展示的条数。
        _snippet_max_length: 正文摘要最大字符数。
        _enable_multimodal: 是否启用图片装配。

    Example:
        >>> builder = ResponseBuilder(enable_multimodal=False)
        >>> response = builder.build([], "RAG 是什么")
        >>> response.is_empty
        True
        >>> "未找到相关结果" in response.content
        True

    Note:
        ``build`` 的 ``results`` 必须是已排序的最终结果（HybridSearch + Rerank 之后）；
        本类不再排序，编号顺序即输入顺序。
    """

    def __init__(
        self,
        citation_generator: CitationGenerator | None = None,
        multimodal_assembler: MultimodalAssembler | None = None,
        max_results_in_content: int = DEFAULT_MAX_RESULTS_IN_CONTENT,
        snippet_max_length: int = DEFAULT_SNIPPET_MAX_LENGTH,
        enable_multimodal: bool = True,
    ) -> None:
        """构造响应构建器。

        Args:
            citation_generator: 可注入的引用生成器；None 时创建默认实例。
            multimodal_assembler: 可注入的多模态装配器；None 时在首次使用时惰性创建。
            max_results_in_content: 正文最多展示条数；必须为正整数。
            snippet_max_length: 正文摘要最大字符数；必须为正整数。
            enable_multimodal: 是否启用图片装配；False 时完全跳过图片处理。

        Returns:
            None。

        Raises:
            ValueError: 两个数量参数不是正整数时。

        Note:
            即使传入 ``multimodal_assembler``，``enable_multimodal=False`` 也会禁用它：
            总开关优先于注入，避免配置与注入语义冲突。
        """
        if (
            isinstance(max_results_in_content, bool)
            or not isinstance(max_results_in_content, int)
            or max_results_in_content < 1
        ):
            raise ValueError("max_results_in_content must be a positive integer")
        if (
            isinstance(snippet_max_length, bool)
            or not isinstance(snippet_max_length, int)
            or snippet_max_length < 1
        ):
            raise ValueError("snippet_max_length must be a positive integer")
        self._citation_generator = (
            citation_generator if citation_generator is not None else CitationGenerator()
        )
        self._multimodal_assembler = multimodal_assembler
        self._max_results_in_content = max_results_in_content
        self._snippet_max_length = snippet_max_length
        self._enable_multimodal = bool(enable_multimodal)

    @property
    def multimodal_assembler(self) -> MultimodalAssembler | None:
        """惰性创建并返回多模态装配器。

        Args:
            无。
        Returns:
            装配器实例；``enable_multimodal=False`` 时返回 None。

        Raises:
            无。

        Note:
            **property 内 import** 是规格要求：``multimodal_assembler`` 模块会 import
            ``mcp.types`` 与图片处理依赖，放在模块顶层会让纯文本调用也付出加载成本；
            同时避免 response 包内两个模块的循环 import。
        """
        if not self._enable_multimodal:
            return None
        if self._multimodal_assembler is None:
            from src.core.response.multimodal_assembler import MultimodalAssembler

            self._multimodal_assembler = MultimodalAssembler()
        return self._multimodal_assembler

    def build(
        self,
        results: list[RetrievalResult],
        query: str,
        collection: str | None = None,
        include_images: bool = True,
    ) -> MCPToolResponse:
        """把最终检索结果组装成 MCP 响应。

        Args:
            results: 最终结果列表（已排序）；空列表触发空结果响应。
            query: 用户原始查询，用于空结果回显与 metadata。
            collection: 集合名；用于 metadata 与图片路径回退。
            include_images: 是否装配图片；False 时即使 enable_multimodal=True 也跳过。

        Returns:
            :class:`MCPToolResponse`：Markdown + 引用 + metadata（+ 图片块）。

        Raises:
            ValueError: ``results`` 不是 list 时。

        Note:
            正常结果与空结果走不同分支：空结果不生成引用（没有可引用的对象），也不装配
            图片；但两者都返回完整 metadata，方便调用方统一处理。
        """
        # 类型校验：None 常来自上游异常分支，显式报错比返回一个"空结果"更诚实。
        if not isinstance(results, list):
            raise ValueError("results must be a list of RetrievalResult")

        # 分支一：空结果。给出查询回显与三条可操作建议，而不是冷冰冰的空字符串。
        if not results:
            return self._build_empty_response(query, collection)

        # 分支二：正常结果。先生成引用（编号从 1 开始），再排版 Markdown。
        citations = self._citation_generator.generate(results)
        content = self._build_markdown_content(results, citations)

        # metadata 先放基础字段，图片装配后再补充 has_images/image_count。
        metadata = self._build_metadata(query, len(results), collection)
        image_contents: list[types.ImageContent] = []
        assembler = self.multimodal_assembler
        if assembler is not None and include_images:
            # 装配器返回 ImageContent 与 caption TextContent 的混合列表；响应只收图片，
            # caption 已经写进图片元数据/正文摘要，避免正文被说明文字淹没。
            try:
                blocks = assembler.assemble(results, collection)
            except Exception as exc:  # noqa: BLE001 - 图片失败绝不破坏文本响应
                logger.warning("Multimodal assembly failed, continuing with text only: %s", exc)
                blocks = []
            image_contents = [
                block for block in blocks if isinstance(block, types.ImageContent)
            ]
        metadata["has_images"] = bool(image_contents)
        metadata["image_count"] = len(image_contents)

        return MCPToolResponse(
            content=content,
            citations=citations,
            metadata=metadata,
            is_empty=False,
            image_contents=image_contents,
        )

    def _build_empty_response(
        self,
        query: str,
        collection: str | None = None,
    ) -> MCPToolResponse:
        """构造空结果响应。

        Args:
            query: 用户原始查询。
            collection: 集合名；写入 metadata。

        Returns:
            ``is_empty=True`` 的 :class:`MCPToolResponse`，正文含"未找到相关结果"与建议。

        Raises:
            无。

        Note:
            查询回显用 ``**query**`` 加粗而不是代码块：代码块在长查询/含反引号时会破坏
            渲染，加粗的容错性更好。
        """
        content = (
            "## 未找到相关结果\n\n"
            f"未找到与 **{query}** 相关的文档。\n\n"
            "**建议：**\n"
            "1. 检查查询关键词是否正确，或尝试更换表述\n"
            "2. 减少过滤条件（如 collection / tag）后重试\n"
            "3. 确认知识库中已摄取相关文档\n"
        )
        metadata = self._build_metadata(query, 0, collection)
        metadata["has_images"] = False
        metadata["image_count"] = 0
        return MCPToolResponse(
            content=content,
            citations=[],
            metadata=metadata,
            is_empty=True,
            image_contents=[],
        )

    def _build_markdown_content(
        self,
        results: list[RetrievalResult],
        citations: list[Citation],
    ) -> str:
        """排版 Markdown 正文。

        Args:
            results: 最终结果列表（与 citations 同序）。
            citations: 引用列表（1 基编号）。

        Returns:
            完整 Markdown 字符串：``## 检索结果`` → 每条 ``### [n] 结果 n`` + 相关度 +
            来源 + 页码 + 引用块 → 超出提示 → ``## 引用来源`` 列表。

        Raises:
            无。

        Note:
            正文展示条数受 ``max_results_in_content`` 限制，但"引用来源"列出全部引用：
            编号必须与 structuredContent 对齐，隐藏条目会让客户端对不上号。
        """
        lines: list[str] = ["## 检索结果", ""]
        # 只展示前 N 条正文；引用列表仍保留全部，保证编号连续可查。
        display_count = min(len(citations), self._max_results_in_content)
        for position in range(display_count):
            citation = citations[position]
            result = results[position]
            lines.append(f"### [{citation.index}] 结果 {citation.index}")
            lines.append("")

            # 分数统一按百分比展示；非概率分（BM25/RRF）也按数值映射并截断到 [0, 100]。
            percentage = max(0.0, min(100.0, float(result.score) * 100.0))
            lines.append(f"**相关度:** {percentage:.1f}%")

            # 来源行：页码存在时追加 (p.x)；citation.source 已保证非空（unknown 兜底）。
            page_suffix = f" (p.{citation.page})" if citation.page is not None else ""
            lines.append(f"**来源:** `{citation.source}`{page_suffix}")
            lines.append("")

            # 引用块展示摘要；摘要已在 CitationGenerator 里折叠空白，这里再做词边界截断。
            snippet = self._truncate_text(citation.text_snippet, self._snippet_max_length)
            if snippet:
                lines.append(f"> {snippet}")
                lines.append("")

        # 超出展示上限时给一行提示，告诉用户还有内容（完整数据在 structuredContent）。
        remaining = len(citations) - display_count
        if remaining > 0:
            lines.append(f"*...还有 {remaining} 条结果未显示*")
            lines.append("")

        # 引用来源列表：与正文编号一一对应，客户端可据此跳转/回查。
        lines.append("## 引用来源")
        lines.append("")
        for citation in citations:
            page_suffix = f" (p.{citation.page})" if citation.page is not None else ""
            lines.append(f"- **[{citation.index}]** `{citation.source}`{page_suffix}")
        return "\n".join(lines).rstrip() + "\n"

    @staticmethod
    def _build_metadata(
        query: str,
        result_count: int,
        collection: str | None,
    ) -> dict[str, Any]:
        """构造响应级 metadata。

        Args:
            query: 用户原始查询。
            result_count: 结果条数。
            collection: 集合名；None 时写 ``"default"``。

        Returns:
            含 ``query`` / ``result_count`` / ``collection`` 的 dict。

        Raises:
            无。

        Note:
            collection 用 ``"default"`` 兜底是 MCP 工具的默认集合约定；这样客户端拿到的
            metadata 字段永远非空，不需要额外判空。
        """
        return {
            "query": query,
            "result_count": result_count,
            "collection": collection or "default",
        }

    @staticmethod
    def _truncate_text(text: str, max_length: int) -> str:
        """折叠空白并在词边界截断文本。

        Args:
            text: 待截断文本。
            max_length: 最大字符数；必须为正整数。

        Returns:
            截断后的文本；超长时追加 ``"..."``。

        Raises:
            无。非字符串输入会被 ``str()`` 转换。

        Note:
            与 CitationGenerator 的摘要策略保持一致：先按上限切，再回退到最后一个空格；
            纯中文没有空格时退化为按字符截断。
        """
        cleaned = " ".join(str(text).split()) if text is not None else ""
        if len(cleaned) <= max_length:
            return cleaned
        truncated = cleaned[:max_length]
        boundary = truncated.rsplit(" ", 1)[0]
        if not boundary:
            boundary = truncated
        return boundary + "..."
