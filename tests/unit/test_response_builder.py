"""ResponseBuilder / MCPToolResponse（src/core/response/response_builder.py）单元测试。

覆盖点（对应 PROJECT_SPEC 7.9）：

- 空结果响应文案与 metadata；正常结果的 ``[n]`` 引用与 Markdown 结构；
- ``to_mcp_content()`` 的块顺序契约（第一块必为 TextContent）与 References JSON；
- ``to_dict()`` 的 structuredContent 结构；超长正文截断；
- 多模态开关：``enable_multimodal=False`` / ``include_images=False`` / 装配器异常降级。

图片装配器与引用生成器可用假对象注入，测试完全离线。
"""

from __future__ import annotations

from typing import Any

import pytest
from mcp import types

from src.core.response.multimodal_assembler import MultimodalAssembler
from src.core.response.response_builder import MCPToolResponse, ResponseBuilder
from src.core.types import RetrievalResult

pytestmark = pytest.mark.unit


def _result(
    chunk_id: str,
    score: float = 0.5,
    text: str = "正文内容",
    metadata: dict[str, Any] | None = None,
) -> RetrievalResult:
    """构造一条检索结果。

    Args:
        chunk_id: 结果 ID。
        score: 相关性分数。
        text: 正文。
        metadata: 元数据；None 时为空 dict。

    Returns:
        构造完成的结果对象。
    """
    return RetrievalResult(
        chunk_id=chunk_id,
        score=score,
        text=text,
        metadata={} if metadata is None else metadata,
    )


class FakeAssembler:
    """记录调用的假多模态装配器（返回预设内容块）。"""

    def __init__(self, blocks: list[Any] | None = None, error: Exception | None = None) -> None:
        """保存预设块与异常。

        Args:
            blocks: ``assemble`` 的返回值；None 表示空列表。
            error: 非 None 时 ``assemble`` 抛出该异常。
        """
        self.blocks = [] if blocks is None else blocks
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def assemble(self, results: list[RetrievalResult], collection: str | None = None) -> list[Any]:
        """记录入参并返回预设内容块。

        Args:
            results: 检索结果列表。
            collection: 集合名。

        Returns:
            预设的内容块列表。

        Raises:
            Exception: 构造时传入了 ``error`` 时原样抛出。
        """
        self.calls.append({"results": results, "collection": collection})
        if self.error is not None:
            raise self.error
        return list(self.blocks)


def _image_block(data: str = "aGVsbG8=") -> types.ImageContent:
    """构造一个 MCP 图片内容块。

    Args:
        data: base64 数据。

    Returns:
        ``types.ImageContent``。
    """
    return types.ImageContent(type="image", data=data, mimeType="image/png")


# ---------------------------------------------------------------------------
# 空结果
# ---------------------------------------------------------------------------


def test_empty_results_return_friendly_message() -> None:
    """空结果返回"未找到相关结果"文案与三条建议，而不是空字符串。"""
    response = ResponseBuilder(enable_multimodal=False).build([], "RAG 是什么")

    assert response.is_empty is True
    assert "## 未找到相关结果" in response.content
    assert "RAG 是什么" in response.content
    assert "**建议：**" in response.content
    assert response.citations == []
    assert response.image_contents == []


def test_empty_results_metadata_contract() -> None:
    """空结果也要给出完整 metadata（result_count=0、has_images=False）。"""
    response = ResponseBuilder(enable_multimodal=False).build([], "RAG")

    assert response.metadata == {
        "query": "RAG",
        "result_count": 0,
        "collection": "default",
        "has_images": False,
        "image_count": 0,
    }


def test_empty_results_keep_explicit_collection() -> None:
    """显式 collection 写入 metadata；None 时统一写 "default"。"""
    response = ResponseBuilder(enable_multimodal=False).build([], "RAG", collection="papers")

    assert response.metadata["collection"] == "papers"


# ---------------------------------------------------------------------------
# 正常结果的 Markdown
# ---------------------------------------------------------------------------


def test_markdown_contains_numbered_citations() -> None:
    """正文按 ``### [n] 结果 n`` 编号，并生成引用来源列表。"""
    results = [
        _result("c1", score=0.87, text="第一条", metadata={"source_path": "a.pdf"}),
        _result("c2", score=0.5, text="第二条", metadata={"source_path": "b.pdf"}),
    ]

    content = ResponseBuilder(enable_multimodal=False).build(results, "RAG").content

    assert "## 检索结果" in content
    assert "### [1] 结果 1" in content
    assert "### [2] 结果 2" in content
    assert "**相关度:** 87.0%" in content
    assert "## 引用来源" in content
    assert "- **[1]** `a.pdf`" in content


def test_markdown_includes_page_suffix_when_available() -> None:
    """页码存在时来源行追加 ``(p.x)``。"""
    results = [_result("c1", metadata={"source_path": "documents/demo.pdf", "page": 3})]

    content = ResponseBuilder(enable_multimodal=False).build(results, "RAG").content

    assert "**来源:** `documents/demo.pdf` (p.3)" in content


def test_markdown_truncates_displayed_results_but_keeps_all_citations() -> None:
    """正文只展示 ``max_results_in_content`` 条，但仍列出全部引用编号。"""
    results = [_result(f"c{index}") for index in range(1, 4)]
    builder = ResponseBuilder(max_results_in_content=2, enable_multimodal=False)

    content = builder.build(results, "RAG").content

    assert "### [1] 结果 1" in content
    assert "### [2] 结果 2" in content
    assert "### [3] 结果 3" not in content
    assert "*...还有 1 条结果未显示*" in content
    assert "- **[3]**" in content


def test_snippet_is_truncated_at_word_boundary() -> None:
    """摘要超长时在词边界截断并追加 ``...``。"""
    results = [_result("c1", text="alpha beta gamma delta")]
    builder = ResponseBuilder(snippet_max_length=10, enable_multimodal=False)

    content = builder.build(results, "RAG").content

    assert "> alpha..." in content


def test_metadata_result_count_and_image_flags() -> None:
    """metadata 含 result_count，并对无图片场景显式写 has_images/image_count。"""
    response = ResponseBuilder(enable_multimodal=False).build([_result("c1"), _result("c2")], "RAG")

    assert response.metadata["result_count"] == 2
    assert response.metadata["has_images"] is False
    assert response.metadata["image_count"] == 0


def test_build_rejects_non_list_results() -> None:
    """``results`` 必须是 list（None 来自上游异常分支，应显式报错）。"""
    with pytest.raises(ValueError, match="results must be a list"):
        ResponseBuilder().build(None, "RAG")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 多模态
# ---------------------------------------------------------------------------


def test_multimodal_assembler_is_lazily_created() -> None:
    """默认惰性创建真实 MultimodalAssembler；总开关关闭时返回 None。"""
    assert isinstance(ResponseBuilder().multimodal_assembler, MultimodalAssembler)
    assert ResponseBuilder(enable_multimodal=False).multimodal_assembler is None


def test_build_collects_image_blocks_only() -> None:
    """装配器返回的混合块里只有 ImageContent 进入 ``image_contents``。"""
    assembler = FakeAssembler(
        blocks=[_image_block(), types.TextContent(type="text", text="caption")]
    )
    builder = ResponseBuilder(multimodal_assembler=assembler)  # type: ignore[arg-type]

    response = builder.build([_result("c1")], "RAG", collection="papers")

    assert response.has_images is True
    assert len(response.image_contents) == 1
    assert response.metadata["image_count"] == 1
    assert response.metadata["has_images"] is True
    assert assembler.calls[0]["collection"] == "papers"


def test_include_images_false_skips_assembler() -> None:
    """``include_images=False`` 时不调用装配器（即使已注入且总开关开启）。"""
    assembler = FakeAssembler(blocks=[_image_block()])
    builder = ResponseBuilder(multimodal_assembler=assembler)  # type: ignore[arg-type]

    response = builder.build([_result("c1")], "RAG", include_images=False)

    assert assembler.calls == []
    assert response.image_contents == []
    assert response.metadata["has_images"] is False


def test_assembler_failure_is_swallowed() -> None:
    """装配器抛异常时降级为纯文本响应，绝不破坏 Markdown。"""
    assembler = FakeAssembler(error=RuntimeError("image decode failed"))
    builder = ResponseBuilder(multimodal_assembler=assembler)  # type: ignore[arg-type]

    response = builder.build([_result("c1")], "RAG")

    assert "## 检索结果" in response.content
    assert response.image_contents == []
    assert response.metadata["has_images"] is False


# ---------------------------------------------------------------------------
# to_mcp_content / to_dict
# ---------------------------------------------------------------------------


def test_to_mcp_content_first_block_is_text() -> None:
    """第一块必须是 TextContent（旧客户端只认识文本块）。"""
    response = ResponseBuilder(enable_multimodal=False).build(
        [_result("c1", metadata={"source_path": "a.pdf"})], "RAG"
    )

    blocks = response.to_mcp_content()

    assert isinstance(blocks[0], types.TextContent)
    assert blocks[0].type == "text"
    assert blocks[0].text == response.content
    assert isinstance(blocks[-1], types.TextContent)
    assert "**References (JSON):**" in blocks[-1].text


def test_to_mcp_content_includes_images_between_text_and_references() -> None:
    """图片块位于正文之后、References 之前。"""
    assembler = FakeAssembler(blocks=[_image_block()])
    builder = ResponseBuilder(multimodal_assembler=assembler)  # type: ignore[arg-type]
    response = builder.build([_result("c1")], "RAG")

    blocks = response.to_mcp_content()

    assert isinstance(blocks[0], types.TextContent)
    assert isinstance(blocks[1], types.ImageContent)
    assert "has_images" in blocks[-1].text
    assert '"image_count": 1' in blocks[-1].text


def test_to_mcp_content_without_metadata_has_single_block() -> None:
    """既无引用也无 metadata 时只返回正文一块，避免噪声。"""
    response = MCPToolResponse(content="## 正文")

    blocks = response.to_mcp_content()

    assert len(blocks) == 1
    assert isinstance(blocks[0], types.TextContent)


def test_to_dict_structured_content_contract() -> None:
    """``to_dict`` 输出 structuredContent（citations / metadata / isEmpty）。"""
    response = ResponseBuilder(enable_multimodal=False).build(
        [_result("c1", score=0.87654, text="正文", metadata={"source_path": "a.pdf"})],
        "RAG",
    )

    payload = response.to_dict()

    assert payload["content"] == response.content
    structured = payload["structuredContent"]
    assert set(structured) == {"citations", "metadata", "isEmpty"}
    assert structured["isEmpty"] is False
    assert structured["citations"][0]["chunk_id"] == "c1"
    assert structured["citations"][0]["score"] == pytest.approx(0.8765)
    assert structured["metadata"]["result_count"] == 1


def test_to_dict_copies_metadata() -> None:
    """``to_dict`` 的 metadata 是浅拷贝：修改返回值不影响原响应。"""
    response = ResponseBuilder(enable_multimodal=False).build([_result("c1")], "RAG")

    payload = response.to_dict()
    payload["structuredContent"]["metadata"]["mutated"] = True

    assert "mutated" not in response.metadata


def test_has_images_property_reflects_image_contents() -> None:
    """``has_images`` 由 ``image_contents`` 是否非空决定。"""
    assert MCPToolResponse(content="x").has_images is False
    assert MCPToolResponse(content="x", image_contents=[_image_block()]).has_images is True


# ---------------------------------------------------------------------------
# 构造参数校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "5"])
def test_invalid_max_results_in_content(value: Any) -> None:
    """正文展示条数必须是正整数。"""
    with pytest.raises(ValueError, match="max_results_in_content must be a positive integer"):
        ResponseBuilder(max_results_in_content=value)


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "5"])
def test_invalid_snippet_max_length(value: Any) -> None:
    """摘要截断长度必须是正整数。"""
    with pytest.raises(ValueError, match="snippet_max_length must be a positive integer"):
        ResponseBuilder(snippet_max_length=value)
