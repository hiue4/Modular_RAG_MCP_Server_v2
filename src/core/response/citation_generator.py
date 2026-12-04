"""引用生成：把检索结果转换成可渲染、可序列化的引用对象。

为什么存在这个模块
------------------
检索结果是给机器排序用的，引用（Citation）是给人看的。MCP 工具需要在 Markdown 正文里
插入 ``[1]`` 标记，在 ``structuredContent`` 里返回结构化引用，Dashboard 需要展示来源与
页码——这些都需要一份稳定、精简、可 JSON 化的引用契约。摘要在词边界截断，避免把
"machine-learning" 切成 "machine-learni..."。

它在流水线中的位置
------------------
    HybridSearch / CoreReranker → List[RetrievalResult]
        └── CitationGenerator.generate()
              └── List[Citation] ──> ResponseBuilder（Markdown 编号 + References JSON）

设计原则：
- **1 基编号**：``index`` 从 1 开始，直接渲染成 ``[1]``，与人类阅读习惯一致。
- **元数据白名单**：只挑 title/section/chunk_index/doc_type 等展示字段，避免把整份
  metadata（可能含向量、内部标记）塞进响应。
- **容错**：缺失 source_path 用 ``"unknown"``、页码解析失败置 None，绝不因元数据不齐
  而让响应构建失败。

注意事项：
- ``score`` 在 ``to_dict()`` 里 round 到 4 位：Dashboard 与 MCP 客户端都按这个精度展示。
- 摘要截断必须先折叠空白：多行 chunk 直接 ``text[:200]`` 会把换行带进 Markdown 引用块，
  破坏排版。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.types import RetrievalResult

# 默认展示的元数据字段。白名单而不是黑名单：metadata 里可能有 embedding、内部路径等
# 不适合暴露给 MCP 客户端的内容。
DEFAULT_METADATA_FIELDS: list[str] = ["title", "section", "chunk_index", "doc_type"]

# 缺省摘要长度：200 字符足够在 Markdown 引用块里展示 2-3 行，又不至于让响应膨胀。
DEFAULT_SNIPPET_MAX_LENGTH = 200


@dataclass
class Citation:
    """一条引用：检索结果的人类可读视图。

    Attributes:
        index: 1 基引用编号，渲染成 ``[1]``。
        chunk_id: 对应的存储 ID，便于客户端回查。
        source: 来源路径（通常取 ``metadata.source_path``），缺失时为 ``"unknown"``。
        score: 相关性分数（原始检索/融合/精排分，语义随阶段而定）。
        text_snippet: 正文摘要，已折叠空白并在词边界截断。
        page: 页码；无法解析时为 None。
        metadata: 白名单过滤后的展示元数据；为空时 ``to_dict`` 不输出该键。

    Example:
        >>> citation = Citation(
        ...     index=1, chunk_id="c1", source="documents/demo.pdf",
        ...     score=0.87654, text_snippet="RAG 是……", page=3,
        ... )
        >>> citation.to_dict()["score"]
        0.8765

    Note:
        ``to_dict`` 的键名是全项目契约（MCP 客户端与测试直接断言），不要随意改名。
    """

    index: int
    chunk_id: str
    source: str
    score: float
    text_snippet: str
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict（供 ``structuredContent`` 与测试使用）。

        Args:
            无。
        Returns:
            含 ``index`` / ``chunk_id`` / ``source`` / ``score`` / ``text_snippet`` 的
            dict；``page`` 仅非 None 时输出；``metadata`` 仅非空时输出。

        Raises:
            无。

        Note:
            score 保留 4 位小数：既保留区分度，又避免 ``0.30000000000000004`` 这类
            浮点噪声出现在 JSON 里。
        """
        payload: dict[str, Any] = {
            "index": self.index,
            "chunk_id": self.chunk_id,
            "source": self.source,
            "score": round(float(self.score), 4),
            "text_snippet": self.text_snippet,
        }
        # page=0 是合法页码（PDF 可能存在 0 基页码），因此用 is not None 而非真值判断。
        if self.page is not None:
            payload["page"] = self.page
        # 空 metadata 没有展示价值，省略可以让 JSON 更短。
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


class CitationGenerator:
    """从检索结果批量生成 :class:`Citation`。

    职责：
    - 逐条抽取 source / page / 白名单 metadata；
    - 折叠空白并做词边界摘要截断；
    - 提供 ``[n]`` 标记格式化。

    设计原则：
    - 纯函数式：不修改输入结果，输出全是新对象；
    - 宽容元数据：任何字段缺失/类型错误都降级为 None/"unknown"，不抛错；
    - 可配置：摘要长度与 metadata 白名单均可注入。

    Attributes:
        _snippet_max_length: 摘要最大字符数。
        _include_metadata_fields: 需要保留的 metadata 键列表。

    Example:
        >>> generator = CitationGenerator()
        >>> result = RetrievalResult(
        ...     chunk_id="c1", score=0.9, text="hello world",
        ...     metadata={"source_path": "a.pdf", "page": 2},
        ... )
        >>> citation = generator.generate([result])[0]
        >>> citation.index, citation.source, citation.page
        (1, 'a.pdf', 2)

    Note:
        ``generate`` 的编号从 1 开始且严格按输入顺序，与 ResponseBuilder 的
        ``### [n] 结果 n`` 一一对应；任何过滤都应发生在调用本类之前。
    """

    def __init__(
        self,
        snippet_max_length: int = DEFAULT_SNIPPET_MAX_LENGTH,
        include_metadata_fields: list[str] | None = None,
    ) -> None:
        """构造引用生成器。

        Args:
            snippet_max_length: 摘要最大字符数；必须为正整数。
            include_metadata_fields: 需要展示的 metadata 键；None 使用默认白名单。

        Returns:
            None。

        Raises:
            ValueError: ``snippet_max_length`` 不是正整数时。

        Note:
            白名单会被拷贝成新 list：调用方后续修改入参不会影响本实例。
        """
        if (
            isinstance(snippet_max_length, bool)
            or not isinstance(snippet_max_length, int)
            or snippet_max_length < 1
        ):
            raise ValueError("snippet_max_length must be a positive integer")
        self._snippet_max_length = snippet_max_length
        self._include_metadata_fields = list(
            DEFAULT_METADATA_FIELDS if include_metadata_fields is None else include_metadata_fields
        )

    def generate(self, results: list[RetrievalResult]) -> list[Citation]:
        """把结果列表批量转换为引用列表。

        Args:
            results: ``RetrievalResult`` 列表；允许为空。

        Returns:
            ``Citation`` 列表，``index`` 从 1 开始，顺序与输入一致。

        Raises:
            ValueError: ``results`` 不是 list 时（None/单条属于调用方错误）。

        Note:
            单条结果字段异常不会中断整批：``_create_citation`` 内部对每个字段都做了
            回退，因此这里保持简单循环即可。
        """
        # 类型校验：None 常来自"上游返回空"的误传，显式报错比静默返回空列表更易排查。
        if not isinstance(results, list):
            raise ValueError("results must be a list of RetrievalResult")
        citations: list[Citation] = []
        # enumerate(start=1)：引用编号是 1 基的，直接作为 index 使用。
        for index, result in enumerate(results, start=1):
            citations.append(self._create_citation(index, result))
        return citations

    def _create_citation(self, index: int, result: RetrievalResult) -> Citation:
        """把单条检索结果转换为引用。

        Args:
            index: 1 基引用编号。
            result: 检索结果。

        Returns:
            构造完成的 :class:`Citation`。

        Raises:
            无。所有字段都做了回退，不会因 metadata 缺失而抛错。

        Note:
            ``source`` 的回退顺序与 trace 快照一致：``source_path`` → ``source`` →
            ``"unknown"``；这样 Markdown 里的来源展示永远有内容。
        """
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        # 来源回退链：优先 source_path（全项目约定的锚点），再兼容旧数据的 source 键。
        source_value = metadata.get("source_path") or metadata.get("source") or "unknown"
        # 只保留白名单字段；即使 metadata 里混入内部结构，也不会泄露到响应里。
        filtered_metadata = {
            key: metadata[key]
            for key in self._include_metadata_fields
            if key in metadata
        }
        return Citation(
            index=index,
            chunk_id=result.chunk_id,
            source=str(source_value),
            score=float(result.score),
            text_snippet=self._generate_snippet(result.text),
            page=self._extract_page(metadata),
            metadata=filtered_metadata,
        )

    def _generate_snippet(self, text: str) -> str:
        """折叠空白并生成词边界截断的摘要。

        Args:
            text: 原始正文。

        Returns:
            折叠空白后的摘要；超过 ``snippet_max_length`` 时在最后一个空格处截断并追加
            ``"..."``。

        Raises:
            无。非字符串文本会先 ``str()`` 转换。

        Note:
            词边界截断的动机：中英混排时直接按字符截断会把 ``machine-learning`` 切成
            ``machine-learni``，让人误以为原文拼写错误。若截断窗口内没有空格（纯中文），
            则退化为按字符截断。
        """
        # 先把换行/制表符折叠成单空格，保证摘要能安全嵌入 Markdown 引用块。
        cleaned = " ".join(str(text).split()) if text is not None else ""
        if len(cleaned) <= self._snippet_max_length:
            return cleaned
        # 先按上限切，再回退到最后一个空格；没有空格时保留原切片段。
        truncated = cleaned[: self._snippet_max_length]
        boundary = truncated.rsplit(" ", 1)[0]
        if not boundary:
            boundary = truncated
        return boundary + "..."

    @staticmethod
    def _extract_page(metadata: dict[str, Any]) -> int | None:
        """从 metadata 中解析页码。

        Args:
            metadata: 结果元数据。

        Returns:
            解析出的整数页码；缺失或无法转换时返回 None。

        Raises:
            无。

        Note:
            同时兼容 ``page`` 与 ``page_num`` 两个键（Loader 用 page，旧数据可能用
            page_num）；``page=0`` 也视为合法值，因此不能用 ``or`` 直接把 0 跳过。
        """
        raw_page = metadata.get("page")
        if raw_page is None:
            raw_page = metadata.get("page_num")
        if raw_page is None:
            return None
        try:
            return int(raw_page)
        except (TypeError, ValueError):
            # 页码可能是 "p.3" / "3-4" 这类文本；解析失败就当作未知页码。
            return None

    @staticmethod
    def format_citation_marker(index: int) -> str:
        """把引用编号格式化为 Markdown 标记。

        Args:
            index: 1 基引用编号。

        Returns:
            形如 ``"[1]"`` 的字符串。

        Raises:
            无。非法编号会得到 ``"[None]"`` 之类的字符串，由调用方保证入参合法。

        Note:
            统一在这里生成标记，避免正文与引用列表用了不同的括号/格式。
        """
        return f"[{index}]"
