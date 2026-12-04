"""token 用量统计（src/observability/usage.py）的单元测试。

覆盖点：

- record/reset/snapshot/totals 的基本语义；
- ``record_usage`` 从厂商 usage 字典取值（含只有 total_tokens 的兜底）；
- ``flush_usage`` 追加 JSONL、坏路径返回 None；
- 多线程累加不丢计数。
"""

from __future__ import annotations

import json
import threading

from src.observability import usage


def _reset() -> None:
    """清空全局累加器（每个用例开始前调用）。

    Returns:
        None。

    Raises:
        无。
    """
    usage.reset_usage()


def test_record_and_totals() -> None:
    """两次记录后 calls/tokens 正确累加。"""
    _reset()
    usage.record_usage("refine", "deepseek-flash", {"prompt_tokens": 100, "completion_tokens": 50})
    usage.record_usage("refine", "deepseek-flash", {"prompt_tokens": 10, "completion_tokens": 5})

    totals = usage.usage_totals()

    assert totals == {"calls": 2, "prompt_tokens": 110, "completion_tokens": 55}
    entries = usage.snapshot_usage()
    assert entries[0]["kind"] == "refine"
    assert entries[0]["calls"] == 2


def test_total_tokens_fallback() -> None:
    """只有 total_tokens 时整体记到输入侧（不伪造输出）。"""
    _reset()
    usage.record_usage("vision", "deepseek-flash", {"total_tokens": 672})

    entries = usage.snapshot_usage()

    assert entries[0]["prompt_tokens"] == 672
    assert entries[0]["completion_tokens"] == 0


def test_missing_usage_is_ignored() -> None:
    """usage 为 None/空 dict 时不记录。"""
    _reset()
    usage.record_usage("refine", "m", None)
    usage.record_usage("refine", "m", {})

    assert usage.snapshot_usage() == []


def test_flush_appends_jsonl(tmp_path) -> None:
    """落盘是一行一条 JSON，字段齐全。"""
    _reset()
    usage.record_usage("embedding", "bge-m3", {"prompt_tokens": 25})
    target = tmp_path / "usage.jsonl"

    written = usage.flush_usage(target, source_path="a.pdf", collection="default")

    assert written == target
    record = json.loads(target.read_text(encoding="utf-8").splitlines()[0])
    assert record["source_path"] == "a.pdf"
    assert record["entries"][0]["kind"] == "embedding"
    assert record["totals"]["prompt_tokens"] == 25


def test_flush_without_entries_returns_none(tmp_path) -> None:
    """没有累计时不应创建空文件。"""
    _reset()

    assert usage.flush_usage(tmp_path / "usage.jsonl") is None


def test_thread_safety() -> None:
    """多线程同时 record 不应丢计数。"""
    _reset()

    def worker() -> None:
        for _ in range(100):
            usage.record_usage("vision", "m", {"prompt_tokens": 1, "completion_tokens": 1})

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    totals = usage.usage_totals()
    assert totals["calls"] == 800
    assert totals["prompt_tokens"] == 800
