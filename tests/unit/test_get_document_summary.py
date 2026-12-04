"""GetDocumentSummaryTool（src/mcp_server/tools/get_document_summary.py）单元测试。

覆盖点（对应 PROJECT_SPEC 10.6）：

- 两级文档查找（``source_ref`` 精确查 → 全量 ``chunk_id`` 前缀/包含匹配）与找不到时的
  ``DocumentNotFoundError``；
- 标题 / 摘要 / 标签的多级回退链，``_filter_metadata`` 剔除内部键；
- ``format_response`` 的 Markdown 结构；``execute`` 的成功 / 未找到 / 参数错误 /
  内部错误四种返回形态。

Chroma client 与 collection 全部为本地假对象，不读磁盘、不访问网络。
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from src.mcp_server.tools.get_document_summary import (
    DocumentNotFoundError,
    DocumentSummary,
    GetDocumentSummaryTool,
)

pytestmark = pytest.mark.unit


def _get_result(
    ids: list[str],
    documents: list[Any] | None = None,
    metadatas: list[Any] | None = None,
) -> dict[str, Any]:
    """构造 Chroma ``get()`` 的列式返回。

    Args:
        ids: 向量 ID 列表。
        documents: 正文列；None 表示全为空串。
        metadatas: metadata 列；None 表示全为空 dict。

    Returns:
        ``{"ids": ..., "documents": ..., "metadatas": ...}``。
    """
    return {
        "ids": ids,
        "documents": documents if documents is not None else ["" for _ in ids],
        "metadatas": metadatas if metadatas is not None else [{} for _ in ids],
    }


class FakeChromaCollection:
    """按调用形态返回预设结果的假 Chroma Collection。"""

    def __init__(
        self,
        where_result: dict[str, Any] | None = None,
        all_result: dict[str, Any] | None = None,
        where_error: Exception | None = None,
    ) -> None:
        """保存两种查询的预设返回。

        Args:
            where_result: ``get(where=...)`` 的返回值。
            all_result: 全量 ``get()`` 的返回值。
            where_error: 非 None 时 ``get(where=...)`` 抛出该异常。
        """
        self.where_result = _get_result([]) if where_result is None else where_result
        self.all_result = _get_result([]) if all_result is None else all_result
        self.where_error = where_error
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        """记录调用并返回对应预设结果。

        Args:
            where: 元数据过滤条件；None 表示全量读取。
            include: 需要返回的列。

        Returns:
            列式结果 dict。

        Raises:
            Exception: ``where`` 非 None 且构造时传入了 ``where_error`` 时原样抛出。
        """
        self.calls.append({"where": where, "include": include})
        if where is not None:
            if self.where_error is not None:
                raise self.where_error
            return self.where_result
        return self.all_result


class FakeChromaClient:
    """只实现按名取集合与列集合的假 Chroma client。"""

    def __init__(self, collections: dict[str, FakeChromaCollection]) -> None:
        """保存集合映射。

        Args:
            collections: 集合名 → 假 collection。
        """
        self.collections = collections
        self.get_collection_calls: list[str] = []

    def list_collections(self) -> list[SimpleNamespace]:
        """返回集合对象列表（新版 Chroma 形态）。

        Returns:
            带 ``name`` 属性的对象列表。
        """
        return [SimpleNamespace(name=name) for name in self.collections]

    def get_collection(self, name: str) -> FakeChromaCollection:
        """按名返回假 collection。

        Args:
            name: 集合名。

        Returns:
            对应的假 collection。
        """
        self.get_collection_calls.append(name)
        return self.collections[name]


def _tool(
    client: FakeChromaClient,
    summary_max_length: int = 500,
    settings: Any | None = None,
) -> GetDocumentSummaryTool:
    """构造一个绕过真实 Chroma 连接的工具实例。

    Args:
        client: 假 Chroma client。
        summary_max_length: 摘要截断长度。
        settings: 可选配置对象。

    Returns:
        注入好 client 的工具实例。
    """
    tool = GetDocumentSummaryTool(settings=settings, summary_max_length=summary_max_length)
    tool._get_chroma_client = lambda: client  # type: ignore[method-assign]
    return tool


def _single_collection_tool(
    collection: FakeChromaCollection,
    name: str = "papers",
    **kwargs: Any,
) -> GetDocumentSummaryTool:
    """构造只含一个集合的工具实例。

    Args:
        collection: 该集合的假实现。
        name: 集合名。
        **kwargs: 透传给 ``_tool``。

    Returns:
        工具实例。
    """
    return _tool(FakeChromaClient({name: collection}), **kwargs)


# ---------------------------------------------------------------------------
# 两级查找
# ---------------------------------------------------------------------------


def test_strategy_one_uses_source_ref_and_sorts_chunks() -> None:
    """策略 1 按 ``source_ref`` 精确查，并按 ``chunk_index`` 排序。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0001_bbbb", "doc_1_0000_aaaa"],
            documents=["第二块", "第一块"],
            metadatas=[
                {"chunk_index": 1, "source_path": "documents/a.pdf", "title": "Doc A"},
                {"chunk_index": 0, "source_path": "documents/a.pdf"},
            ],
        )
    )
    tool = _single_collection_tool(collection)

    summary = tool.get_document_summary("doc_1", collection="papers")

    assert summary.chunk_count == 2
    assert summary.title == "Doc A"
    assert collection.calls[0]["where"] == {"source_ref": "doc_1"}
    assert collection.calls[0]["include"] == ["documents", "metadatas"]


def test_strategy_two_falls_back_to_chunk_id_prefix() -> None:
    """策略 1 未命中时全量读取，并按 ``chunk_id`` 前缀匹配。"""
    collection = FakeChromaCollection(
        all_result=_get_result(
            ids=["doc_1_0000_aaaa", "other_0000_bbbb"],
            documents=["# Heading\n\nbody", "unrelated"],
            metadatas=[{"chunk_index": 0, "source_path": "documents/a.pdf"}, {}],
        )
    )
    tool = _single_collection_tool(collection)

    summary = tool.get_document_summary("doc_1", collection="papers")

    assert summary.chunk_count == 1
    assert summary.title == "Heading"
    assert len(collection.calls) == 2
    assert collection.calls[1]["where"] is None


def test_strategy_two_accepts_full_chunk_id_containing_doc_id() -> None:
    """用户直接粘贴 chunk_id 时用"包含"匹配兜底。"""
    collection = FakeChromaCollection(
        all_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["body"],
            metadatas=[{"chunk_index": 0, "source_path": "documents/a.pdf"}],
        )
    )
    tool = _single_collection_tool(collection)

    summary = tool.get_document_summary("0000_aaaa", collection="papers")

    assert summary.chunk_count == 1


def test_strategy_one_error_falls_back_to_full_scan() -> None:
    """策略 1 抛异常（旧数据不支持 where 过滤）时继续走策略 2。"""
    collection = FakeChromaCollection(
        where_error=RuntimeError("where unsupported"),
        all_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["body"],
            metadatas=[{"chunk_index": 0}],
        ),
    )
    tool = _single_collection_tool(collection)

    summary = tool.get_document_summary("doc_1", collection="papers")

    assert summary.chunk_count == 1


def test_missing_document_raises_document_not_found() -> None:
    """两种策略都未命中时抛 ``DocumentNotFoundError``，消息含 doc_id 与集合名。"""
    tool = _single_collection_tool(FakeChromaCollection())

    with pytest.raises(DocumentNotFoundError) as exc_info:
        tool.get_document_summary("doc_missing", collection="papers")

    message = str(exc_info.value)
    assert "doc_missing" in message
    assert "papers" in message


def test_missing_collection_raises_document_not_found() -> None:
    """集合不存在时给出可用集合列表，而不是底层 Chroma 异常。"""
    tool = _tool(FakeChromaClient({"papers": FakeChromaCollection()}))

    with pytest.raises(DocumentNotFoundError) as exc_info:
        tool.get_document_summary("doc_1", collection="missing")

    assert "Available collections: papers" in str(exc_info.value)


def test_default_collection_comes_from_settings() -> None:
    """未传 collection 时使用 ``settings.vector_store.collection_name``。"""
    settings = SimpleNamespace(vector_store=SimpleNamespace(collection_name="knowledge_hub"))
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["body"],
            metadatas=[{"chunk_index": 0}],
        )
    )
    tool = _tool(
        FakeChromaClient({"knowledge_hub": collection}),
        settings=settings,
    )

    summary = tool.get_document_summary("doc_1")

    assert summary.chunk_count == 1


@pytest.mark.parametrize("doc_id", ["", "   ", None, 123])
def test_invalid_doc_id_raises_value_error(doc_id: Any) -> None:
    """空 / 非字符串 doc_id 会匹配到所有 chunk，必须拦住。"""
    tool = _single_collection_tool(FakeChromaCollection())

    with pytest.raises(ValueError, match="doc_id must be a non-empty string"):
        tool.get_document_summary(doc_id, collection="papers")


def test_chunks_without_index_sort_last() -> None:
    """缺 ``chunk_index`` 的 chunk 排到最后，不抢占"首 chunk"的权威地位。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0001_missing", "doc_1_0000_zero"],
            documents=["missing", "zero"],
            metadatas=[{"title": "Missing"}, {"chunk_index": 0, "title": "Zero"}],
        )
    )
    tool = _single_collection_tool(collection)

    summary = tool.get_document_summary("doc_1", collection="papers")

    assert summary.title == "Zero"


# ---------------------------------------------------------------------------
# 字段提取
# ---------------------------------------------------------------------------


def test_title_from_metadata() -> None:
    """第 1 级：metadata 里的 title 最权威。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["# Heading"],
            metadatas=[{"chunk_index": 0, "title": "Metadata Title"}],
        )
    )

    summary = _single_collection_tool(collection).get_document_summary("doc_1", collection="papers")

    assert summary.title == "Metadata Title"


def test_title_from_first_markdown_heading() -> None:
    """第 2 级：正文前 10 行的首个 Markdown 一级标题。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["# Markdown Heading\n\nbody"],
            metadatas=[{"chunk_index": 0}],
        )
    )

    summary = _single_collection_tool(collection).get_document_summary("doc_1", collection="papers")

    assert summary.title == "Markdown Heading"


def test_title_from_source_file_name() -> None:
    """第 3 级：源文件名转 Title Case。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["body without heading"],
            metadatas=[{"chunk_index": 0, "source_path": "documents/rag_survey-2024.pdf"}],
        )
    )

    summary = _single_collection_tool(collection).get_document_summary("doc_1", collection="papers")

    assert summary.title == "Rag Survey 2024"


def test_title_falls_back_to_untitled() -> None:
    """第 4 级：没有任何可用信息时返回 "Untitled Document"。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["body"],
            metadatas=[{"chunk_index": 0}],
        )
    )

    summary = _single_collection_tool(collection).get_document_summary("doc_1", collection="papers")

    assert summary.title == "Untitled Document"


def test_summary_from_metadata_is_truncated() -> None:
    """metadata.summary 优先，并按 ``summary_max_length`` 截断。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["body"],
            metadatas=[
                {
                    "chunk_index": 0,
                    "summary": "word " * 30,
                }
            ],
        )
    )
    tool = _single_collection_tool(collection, summary_max_length=20)

    summary = tool.get_document_summary("doc_1", collection="papers")

    assert len(summary.summary) <= 21
    assert summary.summary.endswith("…")


def test_summary_preview_from_text_when_metadata_missing() -> None:
    """无 metadata.summary 时，用首 chunk 跳过标题行后的正文预览。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["# Title\n\nThis is the body."],
            metadatas=[{"chunk_index": 0}],
        )
    )

    summary = _single_collection_tool(collection).get_document_summary("doc_1", collection="papers")

    assert summary.summary == "This is the body."


def test_summary_placeholder_when_everything_empty() -> None:
    """正文与 metadata 都没有摘要时给出占位文案。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=[""],
            metadatas=[{"chunk_index": 0}],
        )
    )

    summary = _single_collection_tool(collection).get_document_summary("doc_1", collection="papers")

    assert summary.summary == "No summary available."


def test_tags_from_list_and_doc_type() -> None:
    """tags 列表 + 大写 ``doc_type`` 组成标签列表。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["body"],
            metadatas=[{"chunk_index": 0, "tags": ["rag", "mcp"], "doc_type": "pdf"}],
        )
    )

    summary = _single_collection_tool(collection).get_document_summary("doc_1", collection="papers")

    assert summary.tags == ["rag", "mcp", "PDF"]


def test_tags_from_comma_string_and_extra_chunks() -> None:
    """逗号串形态可解析；后续 chunk 带来的额外 tags 会被补齐。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa", "doc_1_0001_bbbb"],
            documents=["first", "second"],
            metadatas=[
                {"chunk_index": 0, "tags": "rag, mcp"},
                {"chunk_index": 1, "tags": ["extra"]},
            ],
        )
    )

    summary = _single_collection_tool(collection).get_document_summary("doc_1", collection="papers")

    assert summary.tags == ["rag", "mcp", "extra"]


def test_no_tags_returns_empty_list() -> None:
    """没有 tags / doc_type 时返回空列表（展示层用 "—" 占位）。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["body"],
            metadatas=[{"chunk_index": 0}],
        )
    )

    summary = _single_collection_tool(collection).get_document_summary("doc_1", collection="papers")

    assert summary.tags == []


def test_metadata_merge_keeps_first_non_empty_value() -> None:
    """合并 metadata 时先到先得，后续 chunk 只补缺失键。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa", "doc_1_0001_bbbb"],
            documents=["first", "second"],
            metadatas=[
                {"chunk_index": 0, "author": "first"},
                {"chunk_index": 1, "author": "second", "extra": "x"},
            ],
        )
    )

    summary = _single_collection_tool(collection).get_document_summary("doc_1", collection="papers")

    assert summary.metadata == {"author": "first", "extra": "x"}


def test_source_path_is_extracted() -> None:
    """``source_path`` 从合并 metadata 中提取，缺失时为 None。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["body"],
            metadatas=[{"chunk_index": 0, "source_path": "documents/a.pdf"}],
        )
    )

    summary = _single_collection_tool(collection).get_document_summary("doc_1", collection="papers")

    assert summary.source_path == "documents/a.pdf"


def test_filter_metadata_removes_internal_and_none_values() -> None:
    """内部键（含 ``_`` 前缀）与 None 值都被剔除，输出按键排序。"""
    tool = _single_collection_tool(FakeChromaCollection())
    metadata = {
        "title": "T",
        "summary": "S",
        "tags": ["a"],
        "source_path": "a.pdf",
        "source": "a.pdf",
        "source_ref": "doc_1",
        "chunk_index": 0,
        "start_offset": 0,
        "end_offset": 1,
        "offsets": {},
        "text": "t",
        "chunk_id": "c",
        "doc_id": "d",
        "images": [],
        "image_captions": {},
        "_private": 1,
        "author": "smith",
        "page_count": 10,
        "empty": None,
    }

    filtered = tool._filter_metadata(metadata)

    assert filtered == {"author": "smith", "page_count": 10}
    assert list(filtered) == ["author", "page_count"]


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------


def test_format_response_renders_all_sections() -> None:
    """Markdown 含标题、基础信息、Summary 与 Additional Metadata。"""
    tool = _single_collection_tool(FakeChromaCollection())
    summary = DocumentSummary(
        doc_id="doc_1",
        title="Demo",
        summary="这是一段摘要。",
        tags=["rag", "PDF"],
        source_path="documents/a.pdf",
        chunk_count=2,
        metadata={"author": "smith"},
    )

    content = tool.format_response(summary)

    assert "## Document: Demo" in content
    assert "- **Document ID**: `doc_1`" in content
    assert "- **Source**: `documents/a.pdf`" in content
    assert "- **Chunks**: 2" in content
    assert "- **Tags**: `rag`, `PDF`" in content
    assert "### Summary" in content
    assert "这是一段摘要。" in content
    assert "### Additional Metadata" in content
    assert "- **author**: smith" in content


def test_format_response_omits_empty_sections() -> None:
    """没有 metadata 时不写 Additional Metadata；缺来源/标签用占位符。"""
    tool = _single_collection_tool(FakeChromaCollection())
    summary = DocumentSummary(
        doc_id="doc_1",
        title="Demo",
        summary="",
        chunk_count=1,
    )

    content = tool.format_response(summary)

    assert "### Additional Metadata" not in content
    assert "- **Source**: `unknown`" in content
    assert "- **Tags**: —" in content
    assert "No summary available." in content


# ---------------------------------------------------------------------------
# execute
# ---------------------------------------------------------------------------


def test_execute_success_returns_markdown_result() -> None:
    """成功时返回单块 TextContent，``isError=False``。"""
    collection = FakeChromaCollection(
        where_result=_get_result(
            ids=["doc_1_0000_aaaa"],
            documents=["body"],
            metadatas=[{"chunk_index": 0, "title": "Demo"}],
        )
    )
    tool = _single_collection_tool(collection)

    result = asyncio.run(tool.execute("doc_1", "papers"))

    assert result.isError is False
    assert "## Document: Demo" in result.content[0].text


def test_execute_not_found_returns_error_block() -> None:
    """未找到文档时返回 ``## Document Not Found`` 且 ``isError=True``。"""
    tool = _single_collection_tool(FakeChromaCollection())

    result = asyncio.run(tool.execute("doc_missing", "papers"))

    assert result.isError is True
    assert result.content[0].text.startswith("## Document Not Found")


def test_execute_value_error_returns_invalid_parameters() -> None:
    """参数错误（空 doc_id）走独立分支，文案可操作。"""
    tool = _single_collection_tool(FakeChromaCollection())

    result = asyncio.run(tool.execute("", "papers"))

    assert result.isError is True
    assert result.content[0].text.startswith("Invalid parameters:")


def test_execute_unexpected_error_is_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """其它异常统一为 Internal server error，不泄露异常文本。"""
    tool = _single_collection_tool(FakeChromaCollection())

    def _boom(*_args: Any, **_kwargs: Any) -> DocumentSummary:
        """模拟环境级故障。

        Args:
            *_args: 任意位置参数。
            **_kwargs: 任意关键字参数。

        Returns:
            永不返回。

        Raises:
            RuntimeError: 总是抛出。
        """
        raise RuntimeError("secret chroma path")

    monkeypatch.setattr(tool, "get_document_summary", _boom)

    result = asyncio.run(tool.execute("doc_1", "papers"))

    assert result.isError is True
    assert "Internal server error" in result.content[0].text
    assert "secret" not in result.content[0].text


@pytest.mark.parametrize("value", [0, -5])
def test_invalid_summary_max_length_falls_back_to_500(value: int) -> None:
    """非正的摘要长度静默回退 500（工具不该因展示参数不可用）。"""
    tool = GetDocumentSummaryTool(summary_max_length=value)

    assert tool._summary_max_length == 500


def test_normalize_get_result_tolerates_missing_columns() -> None:
    """``get()`` 缺列 / 非 dict 输入时按空值补齐，不抛异常。"""
    rows = GetDocumentSummaryTool._normalize_get_result({"ids": ["c1"]})
    assert len(rows) == 1
    assert rows[0].text == ""
    assert rows[0].metadata == {}

    assert GetDocumentSummaryTool._normalize_get_result(None) == []
