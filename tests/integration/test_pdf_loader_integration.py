"""集成测试：PdfLoader 在真实 PDF 上的解析行为（文字 + 图片）。

覆盖点（对应规格 8.3.3）：

- ``MarkItDown`` 抽取正文、``PyMuPDF`` 抽取图片、占位符追加到文末。
- ``metadata["images"]`` 的字段契约（id/path/page/text_offset/text_length/position）。
- 占位符偏移量真的能切回 ``[IMAGE: id]``（MultimodalAssembler 依赖这一点）。

设计原则：
- 完全离线：PDF 由 pymupdf 现场生成，不依赖仓库里的 fixture 二进制。
- 不写仓库：图片落盘到 ``tmp_path``。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.libs.loader.pdf_loader import PdfLoader

from ..integration._env import build_test_pdf

pytestmark = pytest.mark.integration


def test_pdf_loader_extracts_text_and_images(tmp_path: Path) -> None:
    """真实 PDF → Document（正文非空、图片元数据齐全、偏移量可回切）。"""
    pdf_path = build_test_pdf(tmp_path / "loader.pdf", title="Loader Integration")

    loader = PdfLoader(extract_images=True, image_storage_dir=tmp_path / "images")
    document = loader.load(pdf_path)

    # Step 1: 文档级契约。
    assert document.id.startswith("doc_")
    assert document.metadata["source_path"]
    assert document.metadata["doc_type"] == "pdf"
    assert document.text.strip()

    # Step 2: 图片占位符与元数据。
    images = document.metadata.get("images", [])
    assert images, "测试 PDF 含图片，但 loader 没提取到"
    for image in images:
        assert {"id", "path", "page", "text_offset", "text_length"} <= set(image)
        placeholder = document.text[image["text_offset"] : image["text_offset"] + image["text_length"]]
        assert placeholder == f"[IMAGE: {image['id']}]"
        assert Path(image["path"]).exists() or Path(tmp_path / image["path"]).exists()


def test_pdf_loader_rejects_non_pdf(tmp_path: Path) -> None:
    """非 .pdf 后缀 → ValueError（而不是让 MarkItDown 抛底层异常）。"""
    text_file = tmp_path / "note.txt"
    text_file.write_text("not a pdf", encoding="utf-8")

    with pytest.raises(ValueError):
        PdfLoader(extract_images=False).load(text_file)


def test_pdf_loader_missing_file(tmp_path: Path) -> None:
    """不存在的文件 → FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        PdfLoader(extract_images=False).load(tmp_path / "missing.pdf")
