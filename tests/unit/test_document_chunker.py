"""``DocumentChunker`` 的单元测试（规格 9.3）。

覆盖点：

- ``chunk.id`` 的精确算法：``{doc_id}_{index:04d}_{sha256(text)[:8]}``，且多次切分稳定。
- 块级元数据继承：保留文档级字段、``pop`` 掉文档级 ``images``、注入
  ``chunk_index`` / ``source_ref``。
- 图片子集：只有块正文真正引用了的图片才挂到该块上，``page_num`` 取被引用图页码。
- 空文本 / 切分器只产空白片段时抛 ``ValueError``。
- 配置缺 ``ingestion`` 段时构造期抛 ``ValueError``。

设计原则：

- 用假切分器精确控制"切出哪些片段"，避免把 LangChain 的分隔符行为当成被测契约；
  另留一个真实 ``RecursiveSplitter`` 的冒烟用例，确保工厂接线没断。
- 所有文档元数据都带 ``source_path``（``Document`` 的构造期硬约束）。
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from src.core.settings import Settings, load_settings
from src.core.types import Document
from src.ingestion.chunking import DocumentChunker
from src.ingestion.chunking.document_chunker import IMAGE_PLACEHOLDER_PATTERN

pytestmark = pytest.mark.unit


def _make_settings(
    chunk_size: int = 120,
    chunk_overlap: int = 20,
    max_images_per_chunk: int = 6,
) -> Settings:
    """构造只覆盖摄取参数的 Settings（不触发任何网络/密钥检查）。

    Args:
        chunk_size: 切分目标长度。
        chunk_overlap: 相邻块重叠长度。
        max_images_per_chunk: 单块图片数上限（图片感知拆分的阈值）。

    Returns:
        新的 frozen Settings；``ingestion`` 段已用显式参数覆盖。

    Note:
        先读仓库默认配置再 ``replace``，避免在测试里重复维护整份 yaml 结构；
        ``replace`` 不会重新触发 ``validate_settings``，因此这里只传合法值。
    """
    base = load_settings()
    assert base.ingestion is not None
    ingestion = replace(
        base.ingestion,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_images_per_chunk=max_images_per_chunk,
    )
    return replace(base, ingestion=ingestion)


class FakeSplitter:
    """按固定片段列表返回的假切分器。"""

    def __init__(self, segments: list[str]) -> None:
        """保存待返回的片段。

        Args:
            segments: ``split_text`` 要返回的字符串列表。
        """
        self.segments = segments
        self.calls: list[str] = []

    def split_text(self, text: str) -> list[str]:
        """记录输入并返回预设片段。

        Args:
            text: 调用方传入的全文。

        Returns:
            构造时给定的片段列表（原样返回）。
        """
        self.calls.append(text)
        return list(self.segments)


def _document(text: str, metadata: dict | None = None) -> Document:
    """构造一个最小可用的 Document。

    Args:
        text: 文档正文。
        metadata: 文档级元数据；缺省只带 ``source_path``。

    Returns:
        ``Document`` 实例。
    """
    payload = {"source_path": "docs/a.pdf", "doc_type": "pdf"}
    if metadata:
        payload.update(metadata)
    return Document(id="doc_0123456789abcdef", text=text, metadata=payload)


def _install_splitter(chunker: DocumentChunker, segments: list[str]) -> FakeSplitter:
    """把 chunker 内部切分器替换成假实现。

    Args:
        chunker: 已构造的 DocumentChunker。
        segments: 假切分器要返回的片段。

    Returns:
        安装好的 FakeSplitter（便于断言调用）。
    """
    splitter = FakeSplitter(segments)
    chunker._splitter = splitter  # noqa: SLF001 - 单测需要精确控制切分输出
    return splitter


def test_chunk_id_algorithm_and_determinism() -> None:
    """chunk_id 必须严格等于 doc_id + 4 位序号 + 正文 sha256 前 8 位。"""
    chunker = DocumentChunker(_make_settings())
    _install_splitter(chunker, ["第一段", "第二段"])
    document = _document("第一段\n\n第二段")

    first = chunker.split_document(document)
    second = chunker.split_document(document)

    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    for index, chunk in enumerate(first):
        expected_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:8]
        assert chunk.id == f"{document.id}_{index:04d}_{expected_hash}"
        assert chunk.source_ref == document.id


def test_metadata_inheritance_and_images_removed() -> None:
    """块元数据继承文档字段、剔除文档级 images，并注入 chunk_index/source_ref。"""
    chunker = DocumentChunker(_make_settings())
    _install_splitter(chunker, ["没有图片的正文"])
    document = _document(
        "没有图片的正文",
        metadata={
            "title": "示例文档",
            "images": [{"id": "img_1", "path": "p1.png", "page": 1}],
        },
    )

    chunk = chunker.split_document(document)[0]

    assert chunk.metadata["source_path"] == "docs/a.pdf"
    assert chunk.metadata["doc_type"] == "pdf"
    assert chunk.metadata["title"] == "示例文档"
    assert chunk.metadata["chunk_index"] == 0
    assert chunk.metadata["source_ref"] == document.id
    assert "images" not in chunk.metadata
    # 块元数据是副本，不能反向污染文档级元数据。
    chunk.metadata["title"] = "changed"
    assert document.metadata["title"] == "示例文档"


def test_only_referenced_images_are_attached() -> None:
    """每个块只能拿到自己正文里 ``[IMAGE: id]`` 引用到的图片子集。"""
    chunker = DocumentChunker(_make_settings())
    _install_splitter(
        chunker,
        ["开头 [IMAGE: img_1]", "中段无图", "结尾 [IMAGE: img_2]"],
    )
    document = _document(
        "开头 [IMAGE: img_1]\n\n中段无图\n\n结尾 [IMAGE: img_2]",
        metadata={
            "images": [
                {"id": "img_1", "path": "p1.png", "page": 2},
                {"id": "img_2", "path": "p2.png", "page": 5},
            ]
        },
    )

    chunks = chunker.split_document(document)

    assert chunks[0].metadata["images"] == [
        {"id": "img_1", "path": "p1.png", "page": 2}
    ]
    assert chunks[0].metadata["page_num"] == 2
    assert "images" not in chunks[1].metadata
    assert "page_num" not in chunks[1].metadata
    assert chunks[2].metadata["images"] == [
        {"id": "img_2", "path": "p2.png", "page": 5}
    ]
    assert chunks[2].metadata["page_num"] == 5


def test_image_placeholder_regex_matches_both_spacings() -> None:
    """占位符正则必须同时识别 ``[IMAGE:id]`` 与 ``[IMAGE: id]``（与 Loader 对齐）。"""
    assert IMAGE_PLACEHOLDER_PATTERN.findall("[IMAGE:img_1] [IMAGE: img_2]") == [
        "img_1",
        "img_2",
    ]


def test_empty_text_raises_value_error() -> None:
    """空正文或纯空白正文必须抛 ValueError，而不是产出空块。"""
    chunker = DocumentChunker(_make_settings())

    with pytest.raises(ValueError, match="empty text"):
        chunker.split_document(_document(""))

    with pytest.raises(ValueError, match="empty text"):
        chunker.split_document(_document("   \n\t"))


def test_splitter_returning_only_blank_segments_raises() -> None:
    """切分器只返回空白片段等价于切分失败，必须抛 ValueError。"""
    chunker = DocumentChunker(_make_settings())
    _install_splitter(chunker, ["   ", "\n\t", ""])

    with pytest.raises(ValueError, match="no usable chunks"):
        chunker.split_document(_document("有正文但切分器不给力"))


def test_missing_ingestion_settings_raises() -> None:
    """缺少 ingestion 段时无法确定 chunk_size/overlap，构造期即失败。"""
    settings = replace(_make_settings(), ingestion=None)

    with pytest.raises(ValueError, match="settings.ingestion"):
        DocumentChunker(settings)


def test_splitter_name_reflects_configuration() -> None:
    """splitter_name 供 pipeline 写 trace，必须来自配置而不是写死。"""
    chunker = DocumentChunker(_make_settings())

    assert chunker.splitter_name == "recursive"


def test_real_recursive_splitter_produces_multiple_chunks() -> None:
    """真实 RecursiveSplitter 接线冒烟：长文本应切出多个合法 chunk。"""
    chunker = DocumentChunker(_make_settings(chunk_size=80, chunk_overlap=10))
    document = _document("这是一个足够长的段落，用来触发递归切分。" * 30)

    chunks = chunker.split_document(document)

    assert len(chunks) > 1
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    for index, chunk in enumerate(chunks):
        assert chunk.text.strip()
        assert chunk.metadata["chunk_index"] == index
        assert chunk.id.startswith(f"{document.id}_{index:04d}_")


def _placeholders_text(count: int) -> str:
    """生成 count 个连续图片占位符的文本（模拟纯图片页）。

    Args:
        count: 占位符数量。

    Returns:
        以空行分隔的占位符串；总长度通常 < chunk_size，切分器不会主动拆。

    Raises:
        无。
    """
    return "\n\n".join(f"[IMAGE: img_{index}]" for index in range(count))


def _images_metadata(count: int) -> dict:
    """构造与占位符一一对应的文档级图片元数据。

    Args:
        count: 图片数量。

    Returns:
        含 ``images`` 列表的 metadata dict（每张图带 id/path/page）。

    Raises:
        无。
    """
    return {
        "images": [
            {"id": f"img_{index}", "path": f"images/img_{index}.png", "page": index + 1}
            for index in range(count)
        ]
    }


def test_image_budget_splits_dense_image_segment() -> None:
    """41 个占位符的单个片段必须按上限（6）拆成多块，且占位符守恒。"""
    chunker = DocumentChunker(_make_settings(max_images_per_chunk=6))
    text = _placeholders_text(41)
    _install_splitter(chunker, [text])
    document = _document(text, metadata=_images_metadata(41))

    chunks = chunker.split_document(document)

    counts = [len(IMAGE_PLACEHOLDER_PATTERN.findall(chunk.text)) for chunk in chunks]
    assert len(chunks) == 7  # ceil(41 / 6)
    assert counts == [6, 6, 6, 6, 6, 6, 5]
    assert sum(counts) == 41
    # ID 唯一、序号连续、每个 chunk 的图片子集与占位符一一对应。
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(7))
    for chunk in chunks:
        referenced = IMAGE_PLACEHOLDER_PATTERN.findall(chunk.text)
        assert len(chunk.metadata.get("images", [])) == len(referenced)


def test_image_budget_keeps_small_segment_intact() -> None:
    """图片数未超上限的片段保持原样（不因图片感知逻辑被误拆）。"""
    chunker = DocumentChunker(_make_settings(max_images_per_chunk=6))
    text = _placeholders_text(4)
    _install_splitter(chunker, [text])
    document = _document(text, metadata=_images_metadata(4))

    chunks = chunker.split_document(document)

    assert len(chunks) == 1
    assert len(IMAGE_PLACEHOLDER_PATTERN.findall(chunks[0].text)) == 4


def test_image_budget_never_breaks_placeholder() -> None:
    """拆分后每个占位符仍完整可解析（切点只在占位符之后）。"""
    chunker = DocumentChunker(_make_settings(max_images_per_chunk=2))
    text = _placeholders_text(5)
    _install_splitter(chunker, [text])
    document = _document(text, metadata=_images_metadata(5))

    chunks = chunker.split_document(document)

    joined = "".join(chunk.text for chunk in chunks)
    for index in range(5):
        assert f"[IMAGE: img_{index}]" in joined
    # 不允许出现被切断的占位符残留（如 "[IMAGE: img" 末尾缺右括号）。
    assert joined.count("[IMAGE:") == 5
