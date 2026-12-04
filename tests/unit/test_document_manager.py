"""``DocumentManager`` 的单元测试（规格 9.7 / 15.3）。

覆盖点：

- ``list_documents`` 的聚合计数、字段映射与"单文档统计失败降级为 0"。
- ``get_document_detail`` 的 chunk/image ID 列表与不存在时返回 None。
- ``get_collection_stats`` 的求和口径。
- ``delete_document`` 的四存储删除顺序（Chroma → BM25 → ImageStorage → FileIntegrity）。
- 部分失败：每步独立容错、继续执行其余步骤，并把错误收集进 ``errors``。
- 哈希解析：显式入参 → 读源文件 → 按历史路径反查。

设计原则：

- 四个存储全部用假实现（构造注入是 DocumentManager 的设计前提），并共享一个
  ``events`` 列表来断言跨存储调用顺序。
- 不依赖真实 Chroma/SQLite；本模块的职责是编排与容错，不是存储实现本身。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.ingestion.document_manager import (
    CollectionStats,
    DeleteResult,
    DocumentManager,
)

pytestmark = pytest.mark.unit


class FakeChroma:
    """同时扮演 ChromaStore 与其 ``collection`` 的假实现。"""

    def __init__(
        self,
        ids_by_hash: dict[str, list[str]] | None = None,
        events: list[str] | None = None,
        get_error: Exception | None = None,
        delete_error: Exception | None = None,
        deleted: int = 3,
    ) -> None:
        """保存查询表与错误注入。

        Args:
            ids_by_hash: ``doc_hash -> [chunk_id]`` 映射。
            events: 跨存储顺序记录列表。
            get_error: 非 None 时 ``get`` 抛出。
            delete_error: 非 None 时 ``delete_by_metadata`` 抛出。
            deleted: 正常删除时返回的条数。
        """
        self.ids_by_hash = ids_by_hash or {}
        self.events = events if events is not None else []
        self.get_error = get_error
        self.delete_error = delete_error
        self.deleted = deleted
        self.collection = self
        self.delete_calls: list[dict[str, Any]] = []

    def get(self, where: dict[str, Any] | None = None, include: list[str] | None = None) -> dict:
        """按 ``doc_hash`` 返回预置 ID 列表。

        Args:
            where: metadata 过滤条件。
            include: Chroma 的 include 参数（忽略）。

        Returns:
            ``{"ids": [...]}``。

        Raises:
            Exception: 注入了 ``get_error`` 时。
        """
        if self.get_error is not None:
            raise self.get_error
        doc_hash = (where or {}).get("doc_hash")
        return {"ids": list(self.ids_by_hash.get(doc_hash, []))}

    def delete_by_metadata(self, where: dict[str, Any]) -> int:
        """记录删除条件并返回预置条数。

        Args:
            where: metadata 过滤条件。

        Returns:
            预置删除条数。

        Raises:
            Exception: 注入了 ``delete_error`` 时。
        """
        self.events.append("chroma_delete")
        self.delete_calls.append(where)
        if self.delete_error is not None:
            raise self.delete_error
        return self.deleted


class FakeBM25:
    """记录 ``remove_document`` 的假索引器。"""

    def __init__(
        self,
        events: list[str] | None = None,
        removed: bool = True,
        error: Exception | None = None,
    ) -> None:
        """保存注入参数。

        Args:
            events: 跨存储顺序记录列表。
            removed: 正常时的返回值。
            error: 非 None 时抛出。
        """
        self.events = events if events is not None else []
        self.removed = removed
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def remove_document(self, doc_id: str, collection: str = "default") -> bool:
        """记录调用并返回预置值。

        Args:
            doc_id: 文档哈希。
            collection: collection 名。

        Returns:
            预置的删除结果。

        Raises:
            Exception: 注入了 ``error`` 时。
        """
        self.events.append("bm25_remove")
        self.calls.append((doc_id, collection))
        if self.error is not None:
            raise self.error
        return self.removed


class FakeImages:
    """记录 list/delete 的假 ImageStorage。"""

    def __init__(
        self,
        images_by_hash: dict[str, list[dict[str, Any]]] | None = None,
        events: list[str] | None = None,
        list_error: Exception | None = None,
        delete_error_ids: set[str] | None = None,
    ) -> None:
        """保存图片表与错误注入。

        Args:
            images_by_hash: ``doc_hash -> [image]`` 映射。
            events: 跨存储顺序记录列表。
            list_error: 非 None 时 ``list_images`` 抛出。
            delete_error_ids: 删除这些 ID 时抛错。
        """
        self.images_by_hash = images_by_hash or {}
        self.events = events if events is not None else []
        self.list_error = list_error
        self.delete_error_ids = delete_error_ids or set()
        self.deleted: list[str] = []

    def list_images(
        self, collection: str | None = None, doc_hash: str | None = None
    ) -> list[dict[str, Any]]:
        """按 doc_hash 返回图片列表。

        Args:
            collection: collection 过滤（忽略）。
            doc_hash: 文档哈希。

        Returns:
            图片 dict 列表。

        Raises:
            Exception: 注入了 ``list_error`` 时。
        """
        self.events.append("images_list")
        if self.list_error is not None:
            raise self.list_error
        return list(self.images_by_hash.get(doc_hash, []))

    def delete_image(self, image_id: str, remove_file: bool = True) -> bool:
        """记录删除；指定 ID 可注入异常。

        Args:
            image_id: 图片 ID。
            remove_file: 是否删文件（忽略）。

        Returns:
            True。

        Raises:
            Exception: ``image_id`` 在 ``delete_error_ids`` 中时。
        """
        self.events.append(f"image_delete:{image_id}")
        if image_id in self.delete_error_ids:
            raise RuntimeError(f"cannot delete {image_id}")
        self.deleted.append(image_id)
        return True


class FakeIntegrity:
    """记录 list/compute/remove 的假 FileIntegrity。"""

    def __init__(
        self,
        records: list[dict[str, Any]] | None = None,
        events: list[str] | None = None,
        sha: str = "f" * 64,
        sha_error: Exception | None = None,
        remove_error: Exception | None = None,
    ) -> None:
        """保存历史记录与错误注入。

        Args:
            records: ingestion_history 记录列表。
            events: 跨存储顺序记录列表。
            sha: ``compute_sha256`` 的返回值。
            sha_error: 非 None 时 ``compute_sha256`` 抛出。
            remove_error: 非 None 时 ``remove_record`` 抛出。
        """
        self.records = records or []
        self.events = events if events is not None else []
        self.sha = sha
        self.sha_error = sha_error
        self.remove_error = remove_error
        self.list_calls: list[str | None] = []
        self.compute_calls: list[str] = []
        self.removed: list[str] = []

    def list_processed(self, collection: str | None = None) -> list[dict[str, Any]]:
        """按 collection 过滤历史记录（None 表示全部）。

        Args:
            collection: collection 名。

        Returns:
            记录列表副本。
        """
        self.list_calls.append(collection)
        if collection is None:
            return list(self.records)
        return [
            record
            for record in self.records
            if record.get("collection") in (None, collection)
        ]

    def compute_sha256(self, source_path: str) -> str:
        """记录路径并返回预置哈希。

        Args:
            source_path: 源文件路径。

        Returns:
            预置的 64 位哈希。

        Raises:
            Exception: 注入了 ``sha_error`` 时。
        """
        self.compute_calls.append(source_path)
        if self.sha_error is not None:
            raise self.sha_error
        return self.sha

    def remove_record(self, file_hash: str) -> bool:
        """记录删除并返回 True。

        Args:
            file_hash: 文档哈希。

        Returns:
            True。

        Raises:
            Exception: 注入了 ``remove_error`` 时。
        """
        self.events.append("integrity_remove")
        if self.remove_error is not None:
            raise self.remove_error
        self.removed.append(file_hash)
        return True


def _record(file_hash: str, path: str, collection: str = "demo") -> dict[str, Any]:
    """构造一条 ingestion_history 记录。

    Args:
        file_hash: 文件哈希。
        path: 文件路径。
        collection: collection 名。

    Returns:
        含 ``file_hash`` / ``file_path`` / ``collection`` / ``processed_at`` 的 dict。
    """
    return {
        "file_hash": file_hash,
        "file_path": path,
        "collection": collection,
        "processed_at": "2026-01-01T00:00:00+00:00",
    }


def _manager(
    *,
    records: list[dict[str, Any]] | None = None,
    ids_by_hash: dict[str, list[str]] | None = None,
    images_by_hash: dict[str, list[dict[str, Any]]] | None = None,
    events: list[str] | None = None,
    chroma: FakeChroma | None = None,
    bm25: FakeBM25 | None = None,
    images: FakeImages | None = None,
    integrity: FakeIntegrity | None = None,
) -> tuple[DocumentManager, dict[str, Any]]:
    """组装 DocumentManager 与其四个假存储。

    Args:
        records: 历史记录。
        ids_by_hash: Chroma chunk 映射。
        images_by_hash: 图片映射。
        events: 共享顺序记录列表。
        chroma: 可注入自定义 FakeChroma。
        bm25: 可注入自定义 FakeBM25。
        images: 可注入自定义 FakeImages。
        integrity: 可注入自定义 FakeIntegrity。

    Returns:
        ``(manager, parts)``。
    """
    shared_events = events if events is not None else []
    parts = {
        "chroma": chroma or FakeChroma(ids_by_hash, shared_events),
        "bm25": bm25 or FakeBM25(shared_events),
        "images": images or FakeImages(images_by_hash, shared_events),
        "integrity": integrity or FakeIntegrity(records, shared_events),
        "events": shared_events,
    }
    manager = DocumentManager(
        parts["chroma"], parts["bm25"], parts["images"], parts["integrity"]
    )
    return manager, parts


def test_list_documents_aggregates_counts() -> None:
    """列表按历史记录顺序聚合 chunk/image 实时计数。"""
    manager, _ = _manager(
        records=[
            _record("h1", "C:/docs/a.pdf"),
            _record("h2", "C:/docs/b.pdf"),
        ],
        ids_by_hash={"h1": ["c1", "c2"], "h2": []},
        images_by_hash={
            "h1": [{"image_id": "i1"}],
            "h2": [{"image_id": "i2"}, {"image_id": "i3"}],
        },
    )

    documents = manager.list_documents("demo")

    assert [document.source_hash for document in documents] == ["h1", "h2"]
    assert [document.chunk_count for document in documents] == [2, 0]
    assert [document.image_count for document in documents] == [1, 2]
    assert documents[0].source_path == "C:/docs/a.pdf"
    assert documents[0].collection == "demo"
    assert documents[0].processed_at == "2026-01-01T00:00:00+00:00"


def test_list_documents_degrades_count_errors_to_zero() -> None:
    """单个文档的计数查询失败只降级为 0，整行仍然返回。"""
    manager, _ = _manager(
        records=[_record("h1", "C:/docs/a.pdf")],
        chroma=FakeChroma(get_error=RuntimeError("chroma down")),
        images=FakeImages(list_error=RuntimeError("images down")),
    )

    documents = manager.list_documents("demo")

    assert len(documents) == 1
    assert documents[0].source_hash == "h1"
    assert documents[0].chunk_count == 0
    assert documents[0].image_count == 0


def test_get_document_detail_returns_ids() -> None:
    """详情返回完整 chunk/image ID 列表，计数等于列表长度。"""
    manager, _ = _manager(
        records=[_record("h1", "C:/docs/a.pdf")],
        ids_by_hash={"h1": ["c1", "c2", "c3"]},
        images_by_hash={"h1": [{"image_id": "i1"}, {"image_id": "i2"}]},
    )

    detail = manager.get_document_detail("h1")

    assert detail is not None
    assert detail.source_hash == "h1"
    assert detail.chunk_ids == ["c1", "c2", "c3"]
    assert detail.image_ids == ["i1", "i2"]
    assert detail.chunk_count == 3
    assert detail.image_count == 2


def test_get_document_detail_returns_none_for_unknown() -> None:
    """未知哈希返回 None（Dashboard 据此显示"文档不存在"）。"""
    manager, _ = _manager(records=[_record("h1", "C:/docs/a.pdf")])

    assert manager.get_document_detail("unknown") is None


def test_get_collection_stats_sums_documents() -> None:
    """collection 统计等于各文档计数的求和。"""
    manager, _ = _manager(
        records=[_record("h1", "C:/a.pdf"), _record("h2", "C:/b.pdf")],
        ids_by_hash={"h1": ["c1", "c2"], "h2": ["c3"]},
        images_by_hash={"h1": [{"image_id": "i1"}], "h2": []},
    )

    stats = manager.get_collection_stats("demo")

    assert stats == CollectionStats(
        collection="demo", document_count=2, chunk_count=3, image_count=1
    )


def test_delete_document_follows_four_store_order() -> None:
    """删除顺序必须是 Chroma → BM25 → ImageStorage（逐张）→ FileIntegrity。"""
    events: list[str] = []
    manager, parts = _manager(
        events=events,
        images_by_hash={
            "h1": [{"image_id": "i1"}, {"image_id": "i2"}],
        },
    )

    result = manager.delete_document("C:/docs/a.pdf", "demo", source_hash="h1")

    assert events == [
        "chroma_delete",
        "bm25_remove",
        "images_list",
        "image_delete:i1",
        "image_delete:i2",
        "integrity_remove",
    ]
    assert result.success is True
    assert result.chunks_deleted == 3
    assert result.bm25_removed is True
    assert result.images_deleted == 2
    assert result.integrity_removed is True
    assert result.errors == []
    assert parts["chroma"].delete_calls == [{"doc_hash": "h1"}]
    assert parts["bm25"].calls == [("h1", "demo")]
    assert parts["integrity"].removed == ["h1"]


def test_delete_document_partial_failure_collects_errors() -> None:
    """任一步失败不中断其余步骤，全部错误进入 ``errors`` 且 success=False。"""
    events: list[str] = []
    manager, _ = _manager(
        events=events,
        chroma=FakeChroma(events=events, delete_error=RuntimeError("chroma boom")),
        bm25=FakeBM25(events=events, error=RuntimeError("bm25 boom")),
        images=FakeImages(
            images_by_hash={"h1": [{"image_id": "i1"}, {"image_id": "i2"}]},
            events=events,
            delete_error_ids={"i1"},
        ),
        integrity=FakeIntegrity(
            events=events, remove_error=RuntimeError("integrity boom")
        ),
    )

    result = manager.delete_document("C:/docs/a.pdf", "demo", source_hash="h1")

    assert events == [
        "chroma_delete",
        "bm25_remove",
        "images_list",
        "image_delete:i1",
        "image_delete:i2",
        "integrity_remove",
    ]
    assert result.success is False
    assert result.chunks_deleted == 0
    assert result.bm25_removed is False
    assert result.images_deleted == 1
    assert result.integrity_removed is False
    assert len(result.errors) == 4
    assert result.errors[0].startswith("Chroma delete failed")
    assert result.errors[1].startswith("BM25 delete failed")
    assert "i1" in result.errors[2]
    assert result.errors[3].startswith("Integrity record delete failed")


def test_delete_document_cannot_identify_returns_error() -> None:
    """哈希三步都失败时不触碰任何存储，直接返回 Cannot identify。"""
    manager, parts = _manager(
        integrity=FakeIntegrity(sha_error=FileNotFoundError("missing"))
    )

    result = manager.delete_document("C:/docs/ghost.pdf", "demo")

    assert result.success is False
    assert result.errors == ["Cannot identify document: C:/docs/ghost.pdf"]
    assert parts["chroma"].delete_calls == []
    assert parts["bm25"].calls == []
    assert parts["integrity"].removed == []


def test_delete_document_prefers_explicit_source_hash() -> None:
    """显式传入 source_hash 时不再读源文件。"""
    manager, parts = _manager()

    manager.delete_document("C:/docs/a.pdf", source_hash="explicit-hash")

    assert parts["integrity"].compute_calls == []
    assert parts["chroma"].delete_calls == [{"doc_hash": "explicit-hash"}]


def test_delete_document_recomputes_hash_from_existing_file(tmp_path: Path) -> None:
    """未传 source_hash 且文件存在时用 ``compute_sha256`` 的结果。"""
    source = tmp_path / "a.pdf"
    source.write_bytes(b"%PDF")
    manager, parts = _manager(integrity=FakeIntegrity(sha="c" * 64))

    manager.delete_document(str(source))

    assert parts["integrity"].compute_calls == [str(source)]
    assert parts["chroma"].delete_calls == [{"doc_hash": "c" * 64}]


def test_delete_document_falls_back_to_history_path(tmp_path: Path) -> None:
    """文件已被删除时按历史记录中的路径反查哈希（跨 collection 兜底）。"""
    source = tmp_path / "deleted.pdf"
    manager, parts = _manager(
        integrity=FakeIntegrity(
            records=[_record("history-hash", str(source), collection="other")],
            sha_error=FileNotFoundError("missing"),
        ),
    )

    result = manager.delete_document(str(source), "demo")

    assert result.success is True
    assert parts["chroma"].delete_calls == [{"doc_hash": "history-hash"}]
    # 先查指定 collection，再全量兜底。
    assert parts["integrity"].list_calls == ["demo", None]


def test_result_dataclasses_to_dict() -> None:
    """``DeleteResult.to_dict`` 返回错误列表的拷贝，修改不影响原对象。"""
    result = DeleteResult(success=False, chunks_deleted=1, errors=["x"])

    payload = result.to_dict()

    assert payload["success"] is False
    assert payload["chunks_deleted"] == 1
    assert payload["errors"] == ["x"]
    assert payload["errors"] is not result.errors
