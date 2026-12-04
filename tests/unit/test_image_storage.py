"""``ImageStorage`` 的单元测试（规格 9.6.3）。

覆盖点：

- ``save_image``（bytes 直写 / 源文件复制 / 幂等覆盖）与 ``register_image``（只登记不复制）。
- ``get_image_path`` / ``image_exists`` / ``list_images``（collection/doc_hash 过滤）。
- ``delete_image`` 同时清索引行与文件；``remove_file=False`` 保留文件。
- ``get_collection_stats`` 的图片数与总字节数。
- 非法 image_id、缺失源文件、不支持的 image_data 类型。

设计原则：

- 数据库与图片根目录全部落在 ``tmp_path``，不污染仓库 ``data/``。
- 排序断言用集合/计数，避免同一微秒内写入导致的 ``created_at`` 并列抖动。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.storage.image_storage import ImageStorage

pytestmark = pytest.mark.unit


@pytest.fixture()
def storage(tmp_path: Path) -> ImageStorage:
    """构造一个隔离的 ImageStorage。

    Args:
        tmp_path: pytest 临时目录。

    Returns:
        DB 与图片根目录都位于 tmp_path 的实例。
    """
    return ImageStorage(
        db_path=tmp_path / "db" / "image_index.db",
        images_root=tmp_path / "images",
    )


def test_save_image_from_bytes_and_lookup(storage: ImageStorage, tmp_path: Path) -> None:
    """bytes 直接写盘并登记，路径/ID/页码都能回查。"""
    path = storage.save_image(
        "img_1",
        b"\x89PNG-data",
        collection="papers",
        doc_hash="a" * 64,
        page_num=2,
    )

    assert Path(path).is_file()
    assert path == str(storage._images_root / "papers" / "img_1.png")  # noqa: SLF001
    assert storage.get_image_path("img_1") == path
    assert storage.image_exists("img_1") is True

    images = storage.list_images(collection="papers")
    assert len(images) == 1
    assert images[0]["image_id"] == "img_1"
    assert images[0]["file_path"] == path
    assert images[0]["collection"] == "papers"
    assert images[0]["doc_hash"] == "a" * 64
    assert images[0]["page_num"] == 2
    assert images[0]["created_at"]


def test_save_image_from_source_file_copies(storage: ImageStorage, tmp_path: Path) -> None:
    """Path/str 源文件走 ``shutil.copy2``，源文件保留、目标内容一致。"""
    source = tmp_path / "source.png"
    source.write_bytes(b"source-bytes")

    path = storage.save_image("img_copy", source, collection="demo", extension=".png")

    assert Path(path).read_bytes() == b"source-bytes"
    assert source.read_bytes() == b"source-bytes"
    assert storage.get_image_path("img_copy") == path


def test_register_image_does_not_copy(storage: ImageStorage, tmp_path: Path) -> None:
    """register_image 只登记已存在文件，路径保持不变。"""
    raw = tmp_path / "raw.png"
    raw.write_bytes(b"raw")

    registered = storage.register_image(
        "raw_1",
        raw,
        collection="demo",
        doc_hash="b" * 64,
        page_num=1,
    )

    assert registered == str(raw.resolve())
    assert storage.get_image_path("raw_1") == registered
    assert raw.read_bytes() == b"raw"


def test_register_image_rejects_missing_file(storage: ImageStorage, tmp_path: Path) -> None:
    """登记不存在的文件必须 FileNotFoundError（避免索引里出现悬空路径）。"""
    with pytest.raises(FileNotFoundError, match="not found"):
        storage.register_image("ghost", tmp_path / "ghost.png")


def test_repeated_save_replaces_row(storage: ImageStorage) -> None:
    """同一 image_id 重复保存是幂等的（INSERT OR REPLACE，不产生重复行）。"""
    storage.save_image("dup", b"one", page_num=1)
    storage.save_image("dup", b"two", page_num=2)

    images = storage.list_images()

    assert len(images) == 1
    assert images[0]["page_num"] == 2


def test_list_images_filters_by_collection_and_doc_hash(storage: ImageStorage) -> None:
    """list_images 只对非 None 参数过滤。"""
    storage.save_image("a", b"a", collection="demo", doc_hash="h1")
    storage.save_image("b", b"b", collection="demo", doc_hash="h2")
    storage.save_image("c", b"c", collection="other", doc_hash="h1")

    assert {item["image_id"] for item in storage.list_images(collection="demo")} == {
        "a",
        "b",
    }
    assert {item["image_id"] for item in storage.list_images(doc_hash="h1")} == {
        "a",
        "c",
    }
    assert [
        item["image_id"]
        for item in storage.list_images(collection="demo", doc_hash="h1")
    ] == ["a"]
    assert len(storage.list_images()) == 3


def test_delete_image_removes_row_and_file(storage: ImageStorage) -> None:
    """delete_image 默认连带删除磁盘文件，并返回是否删到行。"""
    path = Path(storage.save_image("gone", b"data"))

    assert storage.delete_image("gone") is True
    assert storage.image_exists("gone") is False
    assert path.exists() is False
    assert storage.delete_image("gone") is False


def test_delete_image_can_keep_file(storage: ImageStorage) -> None:
    """``remove_file=False`` 时只删索引行，文件保留。"""
    path = Path(storage.save_image("keep", b"data"))

    assert storage.delete_image("keep", remove_file=False) is True

    assert storage.image_exists("keep") is False
    assert path.is_file()


def test_collection_stats_counts_images_and_bytes(storage: ImageStorage) -> None:
    """统计返回图片数与现存文件总字节数。"""
    storage.save_image("one", b"1234", collection="demo")
    storage.save_image("two", b"123456", collection="demo")
    storage.save_image("other", b"x", collection="other")

    stats = storage.get_collection_stats("demo")

    assert stats == {"total_images": 2, "total_size_bytes": 10}


def test_collection_stats_skips_missing_files(storage: ImageStorage) -> None:
    """文件被外部删除时仍计入图片数，但不计入字节数。"""
    path = Path(storage.save_image("lost", b"1234", collection="demo"))
    storage.save_image("kept", b"123456", collection="demo")
    path.unlink()

    stats = storage.get_collection_stats("demo")

    assert stats == {"total_images": 2, "total_size_bytes": 6}


@pytest.mark.parametrize("bad_id", ["", "   "])
def test_save_image_rejects_blank_id(storage: ImageStorage, bad_id: str) -> None:
    """空 image_id 会生成不可回查的文件名，必须 ValueError。"""
    with pytest.raises(ValueError, match="non-empty string"):
        storage.save_image(bad_id, b"data")


def test_save_image_rejects_unsupported_data_type(storage: ImageStorage) -> None:
    """image_data 既不是 bytes 也不是 Path/str 时必须 ValueError。"""
    with pytest.raises(ValueError, match="image_data must be"):
        storage.save_image("bad", 123)  # type: ignore[arg-type]


def test_close_is_safe(storage: ImageStorage) -> None:
    """close 在短连接实现下是空操作，重复调用不抛错。"""
    storage.close()
    storage.close()
