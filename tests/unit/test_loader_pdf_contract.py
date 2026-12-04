"""PdfLoader 契约测试：路径校验、Document 结构、图片元数据与降级语义。

为什么需要这个文件
------------------
``PdfLoader`` 是摄取 Stage 2 的唯一 PDF 入口，它的输出同时喂给 Splitter、ImageCaptioner
与 MultimodalAssembler。跨模块契约包括：``metadata`` 必含 ``source_path`` / ``doc_hash``；
图片以 ``[IMAGE: id]`` 占位符内嵌；``metadata["images"]`` 的字段名与 page/text_offset
语义。这些一旦漂移，多模态召回会静默失效。

设计原则：
- 用 pymupdf **现场生成**一个带文字与图片的临时 PDF，不依赖仓库里的 fixture 文件。
- 断言真实 ``Document`` 内容与切片：``text[text_offset:text_offset+text_length]`` 必须
  恰好是占位符，证明偏移是最终文本中的真实位置。
- 覆盖三态路径校验与"非 pdf 拒绝"，这是上层 IngestionPipeline 决定 failed/skip 的依据。

注意事项：
- 图片目录传 ``tmp_path`` 下的绝对路径，避免写进仓库 ``data/images``。
- ``_validate_file`` 是基类共享方法，这里同时验证它的三种结果（不存在/目录/正常）。
- MarkItDown 解析失败才是致命的；图片失败只降级，这里用坏转换器验证文本失败路径。
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from src.core.types import Document
from src.libs.loader.pdf_loader import PdfLoader

pytestmark = pytest.mark.unit


def _png_bytes(width: int = 40, height: int = 30) -> bytes:
    """生成一张纯色 PNG 的字节内容。

    Args:
        width: 图片宽度（px）。
        height: 图片高度（px）。

    Returns:
        PNG 编码后的 bytes。
    """
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def _make_pdf(path: Path, text: str = "PDF contract title") -> Path:
    """生成一份带文字与一张内嵌图片的临时 PDF。

    Args:
        path: 要写入的 PDF 路径。
        text: 写入第一页的文字（ASCII，避免默认字体缺字）。

    Returns:
        写好的 PDF 路径。
    """
    document = pymupdf.open()
    try:
        page = document.new_page()
        page.insert_text((72, 72), text)
        page.insert_image(pymupdf.Rect(72, 100, 172, 200), stream=_png_bytes())
        document.save(str(path))
    finally:
        document.close()
    return path


def _make_loader(tmp_path: Path, extract_images: bool = True) -> PdfLoader:
    """构造图片目录落在 tmp_path 的 PdfLoader。

    Args:
        tmp_path: pytest 隔离目录。
        extract_images: 是否抽取图片。

    Returns:
        构造完成的 ``PdfLoader``。
    """
    return PdfLoader(extract_images=extract_images, image_storage_dir=tmp_path / "images")


def test_validate_file_rejects_missing_path(tmp_path: Path) -> None:
    """验证契约：路径不存在时抛 FileNotFoundError（而不是 ValueError）。"""
    with pytest.raises(FileNotFoundError):
        PdfLoader._validate_file(tmp_path / "missing.pdf")


def test_validate_file_rejects_directory(tmp_path: Path) -> None:
    """验证契约：路径存在但不是常规文件时抛 ValueError。"""
    with pytest.raises(ValueError) as excinfo:
        PdfLoader._validate_file(tmp_path)

    assert "not a regular file" in str(excinfo.value)


def test_validate_file_returns_resolved_path(tmp_path: Path) -> None:
    """验证契约：合法文件返回 resolve 后的绝对 Path。"""
    sample = tmp_path / "a.pdf"
    sample.write_bytes(b"%PDF-1.4")

    resolved = PdfLoader._validate_file(sample)

    assert isinstance(resolved, Path)
    assert resolved.is_absolute()
    assert resolved == sample.resolve()


def test_load_rejects_non_pdf_file(tmp_path: Path) -> None:
    """验证契约：扩展名不是 .pdf 时抛 ValueError，不做任何解析。"""
    sample = tmp_path / "note.txt"
    sample.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        _make_loader(tmp_path).load(sample)

    assert "Unsupported file format" in str(excinfo.value)


def test_load_returns_document_with_required_metadata(tmp_path: Path) -> None:
    """验证契约：load 返回 Document，metadata 必含 source_path/doc_type/doc_hash。"""
    pdf_path = _make_pdf(tmp_path / "contract.pdf")

    document = _make_loader(tmp_path).load(pdf_path)

    assert isinstance(document, Document)
    assert document.id.startswith("doc_")
    assert document.metadata["source_path"] == str(pdf_path.resolve())
    assert document.metadata["doc_type"] == "pdf"
    assert document.metadata["doc_hash"] == hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    assert document.id == f"doc_{document.metadata['doc_hash'][:16]}"
    assert "PDF contract title" in document.text


def test_load_extracts_image_placeholder_and_metadata(tmp_path: Path) -> None:
    """验证契约：图片落盘、text 含占位符、images 元素字段与切片位置正确。"""
    pdf_path = _make_pdf(tmp_path / "with-image.pdf")

    document = _make_loader(tmp_path).load(pdf_path)

    assert "[IMAGE: " in document.text
    images = document.metadata["images"]
    assert len(images) == 1

    image = images[0]
    assert set(image) >= {"id", "path", "page", "text_offset", "text_length"}
    assert image["id"].startswith(document.metadata["doc_hash"][:8])
    assert image["page"] == 1
    assert image["text_length"] == len(f"[IMAGE: {image['id']}]")
    assert (
        document.text[image["text_offset"] : image["text_offset"] + image["text_length"]]
        == f"[IMAGE: {image['id']}]"
    )

    # 图片文件必须真实落盘，且元数据里的 path 指向它。
    assert Path(image["path"]).exists()
    assert image["position"]["width"] == 40
    assert image["position"]["height"] == 30
    assert image["position"]["index"] == 0
    assert image["position"]["page"] == 1


def test_load_without_image_extraction_has_no_images_key(tmp_path: Path) -> None:
    """验证契约：extract_images=False 时只输出文本，不产生 images 键与占位符。"""
    pdf_path = _make_pdf(tmp_path / "text-only.pdf")

    document = _make_loader(tmp_path, extract_images=False).load(pdf_path)

    assert "[IMAGE: " not in document.text
    assert "images" not in document.metadata
    assert not (tmp_path / "images").exists() or not any((tmp_path / "images").iterdir())


def test_load_wraps_markitdown_failure_in_runtime_error(tmp_path: Path) -> None:
    """验证契约：文本解析失败是致命错误，统一包成 RuntimeError 并保留 cause。"""
    pdf_path = _make_pdf(tmp_path / "broken-converter.pdf")
    loader = _make_loader(tmp_path)

    class _BrokenConverter:
        """convert() 必定失败的 MarkItDown 替身。"""

        def convert(self, path: str) -> object:
            """模拟解析库崩溃。

            Args:
                path: 源文件路径（忽略）。

            Raises:
                RuntimeError: 总是抛出。
            """
            raise RuntimeError("pdfminer crashed")

    loader._markitdown = _BrokenConverter()

    with pytest.raises(RuntimeError) as excinfo:
        loader.load(pdf_path)

    assert "PDF parsing failed" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, RuntimeError)
