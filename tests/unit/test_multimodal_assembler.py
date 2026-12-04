"""MultimodalAssembler（src/core/response/multimodal_assembler.py）的单元测试。

覆盖点（对应 PROJECT_SPEC 7.10）：

- 结构化 ``metadata["images"]`` 优先、文本 ``[IMAGE: id]`` 占位符回退；
- 三级路径解析（显式路径 → ImageStorage → 约定目录）与坏图降级（返回 None / 跳过）；
- 占位符偏移、caption 回填、单结果图片上限；
- base64 编码 / MIME 探测（扩展名 + magic bytes）、跨结果去重、has_images / count_images。

图片全部写入 ``tmp_path``，不读仓库真实数据目录。
"""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from mcp import types

from src.core.response import multimodal_assembler as assembler_module
from src.core.response.multimodal_assembler import (
    ImageContent,
    ImageReference,
    MultimodalAssembler,
)
from src.core.types import RetrievalResult

pytestmark = pytest.mark.unit

PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-png-payload"
JPEG_BYTES = b"\xff\xd8\xff\xe0fake-jpeg-payload"


def _result(
    text: str = "",
    metadata: dict | None = None,
    chunk_id: str = "c1",
) -> RetrievalResult:
    """构造一条用于图片装配的检索结果。

    Args:
        text: 正文（可含 ``[IMAGE: id]`` 占位符）。
        metadata: 元数据（可含 ``images`` / ``image_captions``）。
        chunk_id: 结果 ID。

    Returns:
        构造完成的结果对象。
    """
    return RetrievalResult(
        chunk_id=chunk_id,
        score=1.0,
        text=text,
        metadata={} if metadata is None else metadata,
    )


def _write_image(path: Path, data: bytes = PNG_BYTES) -> Path:
    """把测试图片字节写入目标路径（自动创建父目录）。

    Args:
        path: 目标文件路径。
        data: 图片字节。

    Returns:
        写入后的 ``Path``。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class FakeImageStorage:
    """按 image_id 返回路径的假 ImageStorage。"""

    def __init__(self, mapping: dict[str, Path], error: Exception | None = None) -> None:
        """保存映射与可选异常。

        Args:
            mapping: image_id → 路径。
            error: 非 None 时 ``get_image_path`` 抛出该异常。
        """
        self.mapping = mapping
        self.error = error
        self.calls: list[str] = []

    def get_image_path(self, image_id: str) -> Path | None:
        """返回 image_id 对应的路径。

        Args:
            image_id: 图片标识。

        Returns:
            路径；未登记时返回 None。

        Raises:
            Exception: 构造时传入了 ``error`` 时原样抛出。
        """
        self.calls.append(image_id)
        if self.error is not None:
            raise self.error
        return self.mapping.get(image_id)


# ---------------------------------------------------------------------------
# 引用提取
# ---------------------------------------------------------------------------


def test_structured_images_take_priority_over_placeholders() -> None:
    """metadata 里有结构化图片时不再解析文本占位符。"""
    result = _result(
        text="[IMAGE: placeholder]",
        metadata={
            "images": [
                {
                    "id": "structured",
                    "path": "data/images/default/structured.png",
                    "page": 2,
                    "text_offset": 5,
                    "text_length": 18,
                }
            ]
        },
    )

    refs = MultimodalAssembler().extract_image_refs(result)

    assert [ref.image_id for ref in refs] == ["structured"]
    assert refs[0].page == 2
    assert refs[0].text_offset == 5
    assert refs[0].text_length == 18
    assert refs[0].file_path == "data/images/default/structured.png"


def test_placeholder_fallback_records_offsets() -> None:
    """无结构化图片时解析占位符，并记录其起始位置与长度。"""
    text = "前缀 [IMAGE: p1] 后缀"
    refs = MultimodalAssembler().extract_image_refs(_result(text=text))

    assert len(refs) == 1
    assert refs[0].image_id == "p1"
    assert refs[0].text_offset == text.index("[IMAGE:")
    assert refs[0].text_length == len("[IMAGE: p1]")
    assert refs[0].file_path is None


def test_placeholder_result_is_limited_by_max_images() -> None:
    """占位符解析同样受 ``max_images_per_result`` 限制。"""
    assembler = MultimodalAssembler(max_images_per_result=2)
    refs = assembler.extract_image_refs(_result(text="[IMAGE: a] [IMAGE: b] [IMAGE: c]"))

    assert [ref.image_id for ref in refs] == ["a", "b"]


def test_structured_items_are_limited_by_max_images() -> None:
    """结构化图片列表超过上限时按出现顺序截断。"""
    assembler = MultimodalAssembler(max_images_per_result=2)
    result = _result(metadata={"images": [{"id": "a"}, {"id": "b"}, {"id": "c"}]})

    refs = assembler.extract_image_refs(result)

    assert [ref.image_id for ref in refs] == ["a", "b"]


def test_structured_string_items_and_caption_map() -> None:
    """旧数据的纯字符串 image_id 也能解析，caption 从 ``image_captions`` 回填。"""
    result = _result(metadata={"images": ["img-1"], "image_captions": {"img-1": "架构图"}})

    refs = MultimodalAssembler().extract_image_refs(result)

    assert refs[0].image_id == "img-1"
    assert refs[0].caption == "架构图"


def test_structured_caption_wins_over_caption_map() -> None:
    """结构化项自带的 caption 优先于 ``image_captions`` 映射。"""
    result = _result(
        metadata={
            "images": [{"id": "i1", "caption": "结构化说明"}],
            "image_captions": {"i1": "映射说明"},
        }
    )

    assert MultimodalAssembler().extract_image_refs(result)[0].caption == "结构化说明"


def test_empty_caption_map_value_is_treated_as_none() -> None:
    """空字符串 caption 不产生说明文本。"""
    result = _result(metadata={"images": ["i1"], "image_captions": {"i1": "   "}})

    assert MultimodalAssembler().extract_image_refs(result)[0].caption is None


def test_malformed_structured_items_are_skipped() -> None:
    """非 dict / 缺 id / 空字符串项被跳过，合法项保留。"""
    result = _result(metadata={"images": [123, {"no_id": 1}, "", {"id": "ok"}]})

    refs = MultimodalAssembler().extract_image_refs(result)

    assert [ref.image_id for ref in refs] == ["ok"]


def test_no_images_returns_empty_refs() -> None:
    """既无 metadata.images 也无占位符时返回空列表。"""
    assert MultimodalAssembler().extract_image_refs(_result(text="纯文本")) == []


# ---------------------------------------------------------------------------
# 三级路径解析
# ---------------------------------------------------------------------------


def test_resolve_uses_explicit_file_path(tmp_path: Path) -> None:
    """第一级：``ref.file_path`` 指向存在的文件时直接使用。"""
    png = _write_image(tmp_path / "explicit.png")

    resolved = MultimodalAssembler().resolve_image_path(
        ImageReference(image_id="i1", file_path=str(png))
    )

    assert resolved == png.resolve()


def test_resolve_uses_image_storage(tmp_path: Path) -> None:
    """第二级：显式路径不存在时查询注入的 ImageStorage。"""
    png = _write_image(tmp_path / "stored.png")
    storage = FakeImageStorage({"i1": png})
    assembler = MultimodalAssembler(image_storage=storage)

    resolved = assembler.resolve_image_path(ImageReference(image_id="i1"))

    assert resolved == png
    assert storage.calls == ["i1"]


def test_resolve_falls_back_to_convention_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """第三级：约定目录 ``data/images/{collection}/{image_id}.{ext}``。"""
    monkeypatch.setattr(
        assembler_module,
        "resolve_path",
        lambda relative: (tmp_path / str(relative)).resolve(),
    )
    expected = _write_image(tmp_path / "data" / "images" / "papers" / "img_1.png")
    assembler = MultimodalAssembler()

    resolved = assembler.resolve_image_path(ImageReference(image_id="img_1"), collection="papers")

    assert resolved == expected.resolve()


def test_resolve_returns_none_when_all_levels_miss(tmp_path: Path) -> None:
    """三级都未命中时返回 None（图片失败绝不抛错）。"""
    assembler = MultimodalAssembler(image_storage=FakeImageStorage({}))

    assert (
        assembler.resolve_image_path(
            ImageReference(image_id="does_not_exist_xyz", file_path=str(tmp_path / "no.png"))
        )
        is None
    )


def test_resolve_ignores_image_storage_errors(tmp_path: Path) -> None:
    """ImageStorage 抛异常时只降级到下一级，不向上传播。"""
    storage = FakeImageStorage({}, error=RuntimeError("sqlite locked"))
    assembler = MultimodalAssembler(image_storage=storage)

    assert assembler.resolve_image_path(ImageReference(image_id="missing_xyz")) is None


# ---------------------------------------------------------------------------
# 读盘与 MIME
# ---------------------------------------------------------------------------


def test_load_image_encodes_base64_and_detects_mime(tmp_path: Path) -> None:
    """读盘后应得到 base64 数据与扩展名对应的 MIME。"""
    png = _write_image(tmp_path / "photo.png")

    loaded = MultimodalAssembler().load_image(png)

    assert isinstance(loaded, ImageContent)
    assert loaded.mime_type == "image/png"
    assert loaded.image_id == "photo"
    assert loaded.caption is None
    assert loaded.data == base64.b64encode(PNG_BYTES).decode("utf-8")


def test_load_image_returns_none_for_missing_empty_or_directory(tmp_path: Path) -> None:
    """缺失文件 / 空文件 / 目录都返回 None，不抛异常。"""
    empty = _write_image(tmp_path / "empty.png", data=b"")
    assembler = MultimodalAssembler()

    assert assembler.load_image(tmp_path / "missing.png") is None
    assert assembler.load_image(empty) is None
    assert assembler.load_image(tmp_path) is None


def test_mime_detection_uses_magic_bytes_for_unknown_extension(tmp_path: Path) -> None:
    """扩展名不认识时用 magic bytes 兜底判断。"""
    bin_png = _write_image(tmp_path / "blob.bin", data=PNG_BYTES)
    dat_jpeg = _write_image(tmp_path / "blob.dat", data=JPEG_BYTES)

    assert MultimodalAssembler().load_image(bin_png).mime_type == "image/png"
    assert MultimodalAssembler().load_image(dat_jpeg).mime_type == "image/jpeg"


def test_mime_detection_falls_back_to_png(tmp_path: Path) -> None:
    """完全无法识别时回退 ``image/png``。"""
    unknown = _write_image(tmp_path / "unknown.dat", data=b"random-bytes")

    assert MultimodalAssembler().load_image(unknown).mime_type == "image/png"


def test_image_content_to_mcp_content_fields() -> None:
    """内部 ``ImageContent`` 转换时字段名必须是 SDK 的 ``mimeType``。"""
    block = ImageContent(image_id="i1", data="aGVsbG8=", mime_type="image/png")

    mcp_block = block.to_mcp_content()

    assert isinstance(mcp_block, types.ImageContent)
    assert mcp_block.type == "image"
    assert mcp_block.data == "aGVsbG8="
    assert mcp_block.mimeType == "image/png"


# ---------------------------------------------------------------------------
# 装配
# ---------------------------------------------------------------------------


def test_assemble_for_result_appends_caption_text_block(tmp_path: Path) -> None:
    """``include_captions=True`` 时图片块之后追加 caption 文本块。"""
    png = _write_image(tmp_path / "i1.png")
    result = _result(metadata={"images": [{"id": "i1", "path": str(png), "caption": "架构图"}]})

    blocks = MultimodalAssembler().assemble_for_result(result)

    assert len(blocks) == 2
    assert isinstance(blocks[0], types.ImageContent)
    assert isinstance(blocks[1], types.TextContent)
    assert "**Image Caption (i1):** 架构图" in blocks[1].text


def test_assemble_for_result_without_captions(tmp_path: Path) -> None:
    """``include_captions=False`` 时只发图片块。"""
    png = _write_image(tmp_path / "i1.png")
    result = _result(metadata={"images": [{"id": "i1", "path": str(png), "caption": "架构图"}]})

    blocks = MultimodalAssembler(include_captions=False).assemble_for_result(result)

    assert len(blocks) == 1
    assert isinstance(blocks[0], types.ImageContent)


def test_assemble_deduplicates_same_image_across_results(tmp_path: Path) -> None:
    """同一张图出现在多个 chunk 时只发送一次（base64 前缀哈希去重）。"""
    png = _write_image(tmp_path / "dup.png")
    metadata = {"images": [{"id": "dup", "path": str(png)}]}
    results = [
        _result(metadata=dict(metadata), chunk_id="c1"),
        _result(metadata=dict(metadata), chunk_id="c2"),
    ]

    blocks = MultimodalAssembler().assemble(results)

    assert len(blocks) == 1
    assert isinstance(blocks[0], types.ImageContent)


def test_assemble_skips_broken_images(tmp_path: Path) -> None:
    """坏图（路径不存在）只跳过该图，其余图片照常装配。"""
    good = _write_image(tmp_path / "good.png")
    results = [
        _result(metadata={"images": [{"id": "bad", "path": str(tmp_path / "no.png")}]}),
        _result(metadata={"images": [{"id": "good", "path": str(good)}]}, chunk_id="c2"),
    ]

    blocks = MultimodalAssembler().assemble(results)

    assert len(blocks) == 1
    assert isinstance(blocks[0], types.ImageContent)


def test_assemble_non_list_returns_empty() -> None:
    """非列表输入返回空块列表。"""
    assert MultimodalAssembler().assemble(None) == []  # type: ignore[arg-type]


def test_has_images_and_count_images() -> None:
    """``has_images`` 快速判定，``count_images`` 统计引用总数（未去重）。"""
    assembler = MultimodalAssembler()

    with_metadata = _result(metadata={"images": [{"id": "a"}, {"id": "b"}]})
    with_placeholder = _result(text="[IMAGE: c]")
    without = _result(text="纯文本")

    assert assembler.has_images(with_metadata) is True
    assert assembler.has_images(with_placeholder) is True
    assert assembler.has_images(without) is False
    assert assembler.count_images([with_metadata, with_placeholder, without]) == 3
    assert assembler.count_images(None) == 0  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "5"])
def test_invalid_max_images_per_result_raises_value_error(value: object) -> None:
    """单结果图片上限必须是正整数。"""
    with pytest.raises(ValueError, match="max_images_per_result must be a positive integer"):
        MultimodalAssembler(max_images_per_result=value)  # type: ignore[arg-type]


def test_max_images_per_result_property() -> None:
    """``max_images_per_result`` property 暴露当前策略。"""
    assert MultimodalAssembler(max_images_per_result=3).max_images_per_result == 3


def test_resolve_relative_explicit_path_uses_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """显式相对路径经 ``resolve_path`` 锚定仓库根，而不是当前工作目录。"""
    monkeypatch.setattr(
        assembler_module,
        "resolve_path",
        lambda relative: (tmp_path / str(relative)).resolve(),
    )
    png = _write_image(tmp_path / "relative.png")

    resolved = MultimodalAssembler().resolve_image_path(
        ImageReference(image_id="i1", file_path="relative.png")
    )

    assert resolved == png.resolve()
