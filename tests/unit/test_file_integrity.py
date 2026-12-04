"""FileIntegrity 单元测试：SHA256、幂等 upsert、失败重试与时间排序。

为什么需要这个文件
------------------
``SQLiteIntegrityChecker`` 是"重复摄取零重复数据"（验收 V2）的根基，也是 Dashboard
文档清单的数据源。它的几个语义非常容易被"顺手优化"改坏：``mark_success`` 重复调用必须
只有一行且保留首次 ``processed_at``；``mark_failed`` 之后必须允许重试；``list_processed``
必须只返回 success 且按时间升序。这里用真实临时 SQLite 逐条验证。

设计原则：
- 每个用例使用 ``tmp_path`` 下的独立数据库，互不污染；不触碰真实 ``data/db``。
- 用 monkeypatch 替换模块内 UTC 时钟，让时间戳断言完全确定（不依赖 sleep）。
- 直接 SQL 查询只用于验证"行数/字段保留"这类无法从公开 API 观察的契约。

注意事项：
- ``resolve_path`` 对绝对路径原样使用，因此 tmp_path 可以直接传给构造器。
- WAL 是数据库文件的持久属性，测试直接读取 ``PRAGMA journal_mode`` 验证。
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from src.libs.loader import file_integrity
from src.libs.loader.file_integrity import SQLiteIntegrityChecker

pytestmark = pytest.mark.unit


@pytest.fixture()
def checker(tmp_path: Path) -> SQLiteIntegrityChecker:
    """提供绑定到临时数据库的检查器。

    Args:
        tmp_path: pytest 提供的隔离目录。

    Returns:
        已建库建表的 ``SQLiteIntegrityChecker``。
    """
    return SQLiteIntegrityChecker(tmp_path / "ingestion_history.db")


def _patch_clock(monkeypatch: pytest.MonkeyPatch, timestamps: list[str]) -> None:
    """把模块内 UTC 时钟替换成依次返回给定时间戳的假时钟。

    Args:
        monkeypatch: pytest monkeypatch fixture。
        timestamps: 按调用顺序消费的时间戳。
    """
    ticks = iter(timestamps)
    monkeypatch.setattr(file_integrity, "_utc_now_iso", lambda: next(ticks))


def _read_rows(db_path: Path) -> list[sqlite3.Row]:
    """读取 ingestion_history 全表（按 processed_at 排序）。

    Args:
        db_path: SQLite 文件路径。

    Returns:
        sqlite3.Row 列表。
    """
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    try:
        return connection.execute(
            "SELECT * FROM ingestion_history ORDER BY processed_at ASC"
        ).fetchall()
    finally:
        connection.close()


def test_compute_sha256_matches_hashlib(
    checker: SQLiteIntegrityChecker, tmp_path: Path
) -> None:
    """验证契约：返回 64 位小写 hex，与 hashlib.sha256 的结果逐字节一致。"""
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"modular-rag-integrity")

    digest = checker.compute_sha256(sample)

    assert digest == hashlib.sha256(sample.read_bytes()).hexdigest()
    assert len(digest) == 64
    assert digest == digest.lower()


def test_compute_sha256_missing_file_raises(checker: SQLiteIntegrityChecker, tmp_path: Path) -> None:
    """验证契约：文件不存在时抛 FileNotFoundError，而不是返回空哈希。"""
    with pytest.raises(FileNotFoundError):
        checker.compute_sha256(tmp_path / "does-not-exist.pdf")


def test_database_uses_wal_mode(checker: SQLiteIntegrityChecker) -> None:
    """验证契约：建库时设置 WAL，满足 Dashboard 与 pipeline 并发读写要求。"""
    connection = sqlite3.connect(str(checker.db_path))
    try:
        mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        connection.close()

    assert mode.lower() == "wal"


def test_mark_success_twice_keeps_single_row_and_first_processed_at(
    checker: SQLiteIntegrityChecker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证契约：mark_success 幂等——单行、processed_at 保留首建时间、updated_at 刷新。"""
    _patch_clock(monkeypatch, ["2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"])
    checker.mark_success("a" * 64, "first.pdf", collection="default")
    checker.mark_success("a" * 64, "second.pdf", collection="other")

    rows = _read_rows(checker.db_path)

    assert len(rows) == 1
    row = rows[0]
    assert row["file_hash"] == "a" * 64
    assert row["file_path"] == "second.pdf"
    assert row["collection"] == "other"
    assert row["status"] == "success"
    assert row["error_msg"] is None
    assert row["processed_at"] == "2026-01-01T00:00:00+00:00"
    assert row["updated_at"] == "2026-01-02T00:00:00+00:00"


def test_should_skip_only_after_success(checker: SQLiteIntegrityChecker) -> None:
    """验证契约：无记录与 failed 记录都返回 False，只有 success 才允许跳过。"""
    assert checker.should_skip("b" * 64) is False

    checker.mark_failed("b" * 64, "broken.pdf", "parse failed")
    assert checker.should_skip("b" * 64) is False

    checker.mark_success("b" * 64, "fixed.pdf", collection="default")
    assert checker.should_skip("b" * 64) is True


def test_mark_failed_after_success_disables_skip_and_keeps_collection(
    checker: SQLiteIntegrityChecker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证契约：失败记录不阻止重试；UPDATE 分支不抹掉此前的 collection 归属。"""
    _patch_clock(
        monkeypatch,
        [
            "2026-02-01T00:00:00+00:00",
            "2026-02-02T00:00:00+00:00",
            "2026-02-03T00:00:00+00:00",
        ],
    )
    checker.mark_success("c" * 64, "doc.pdf", collection="papers")
    checker.mark_failed("c" * 64, "doc.pdf", "chunking failed")

    row = _read_rows(checker.db_path)[0]
    assert row["status"] == "failed"
    assert row["collection"] == "papers"
    assert row["error_msg"] == "chunking failed"
    assert row["processed_at"] == "2026-02-01T00:00:00+00:00"
    assert checker.should_skip("c" * 64) is False
    assert checker.list_processed() == []

    # 修复后重跑成功，应重新变为可跳过状态（失败可重试的核心语义）。
    checker.mark_success("c" * 64, "doc.pdf", collection="papers")
    assert checker.should_skip("c" * 64) is True


def test_remove_record_returns_true_then_false(checker: SQLiteIntegrityChecker) -> None:
    """验证契约：remove_record 区分"确实删掉"与"本来不存在"。"""
    checker.mark_success("d" * 64, "doc.pdf", collection="default")

    assert checker.remove_record("d" * 64) is True
    assert checker.remove_record("d" * 64) is False
    assert checker.should_skip("d" * 64) is False
    assert checker.list_processed() == []


def test_list_processed_sorted_ascending_and_filtered_by_collection(
    checker: SQLiteIntegrityChecker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证契约：只返回 success，按 processed_at 升序，collection 过滤为精确匹配。"""
    _patch_clock(
        monkeypatch,
        [
            "2026-03-03T00:00:00+00:00",
            "2026-03-01T00:00:00+00:00",
            "2026-03-02T00:00:00+00:00",
            "2026-03-04T00:00:00+00:00",
        ],
    )
    checker.mark_success("hash3", "third.pdf", collection="col-a")
    checker.mark_success("hash1", "first.pdf", collection="col-b")
    checker.mark_success("hash2", "second.pdf", collection="col-a")
    checker.mark_failed("hash4", "failed.pdf", "boom")

    all_processed = checker.list_processed()
    col_a = checker.list_processed(collection="col-a")

    assert [row["file_hash"] for row in all_processed] == ["hash1", "hash2", "hash3"]
    assert [row["processed_at"] for row in all_processed] == sorted(
        row["processed_at"] for row in all_processed
    )
    assert [row["file_hash"] for row in col_a] == ["hash2", "hash3"]
    assert all(row["collection"] == "col-a" for row in col_a)


def test_list_processed_keys_are_stable(
    checker: SQLiteIntegrityChecker,
) -> None:
    """验证契约：返回字典的键固定，Dashboard 直接依赖这些键名。"""
    checker.mark_success("e" * 64, "doc.pdf", collection="default")

    rows = checker.list_processed()

    assert len(rows) == 1
    assert set(rows[0]) == {
        "file_hash",
        "file_path",
        "collection",
        "processed_at",
        "updated_at",
    }
