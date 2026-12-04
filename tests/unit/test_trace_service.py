"""``TraceService``（Dashboard trace 读取服务）的单元测试。

覆盖点（对应规格 11.2 / 6.4）：

- ``list_traces`` 按 ``started_at`` 倒序、按 ``trace_type`` 过滤、按 ``limit`` 截断。
- ``get_trace`` 命中与未命中（线性查找、字符串化比较）。
- ``get_stage_timings`` 保持阶段顺序、缺失耗时补 0、``data`` 非 dict 置 ``{}``。
- trace 文件不存在时全部读取方法降级为空 / None，不创建空文件。
- 坏行（非法 JSON、根节点不是对象）静默跳过，不影响其它合法 trace。

设计原则：
- 全部写入 ``tmp_path``（通过 ``conftest.tmp_traces_path``），绝不触碰真实
  ``logs/traces.jsonl``。
- 每个用例只造它需要的最小数据，断言的是"读取契约"而不是文件内容本身。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.observability.dashboard.services.trace_service import TraceService

pytestmark = pytest.mark.unit


def _write_lines(path: Path, lines: list[str]) -> None:
    """把若干原始文本行写入 trace 文件（保留坏行/空行的原始形态）。

    Args:
        path: 目标 ``.jsonl`` 路径（父目录需已存在）。
        lines: 逐行文本，调用方负责序列化合法 JSON。

    Returns:
        None。

    Raises:
        OSError: 磁盘不可写时。
    """
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _query_trace() -> dict[str, Any]:
    """构造一条合法的 query trace（时间较新）。

    Returns:
        可直接 ``json.dumps`` 的 trace dict。

    Note:
        时间戳固定为 UTC ISO-8601，保证字符串排序与时间排序一致。
    """
    return {
        "trace_type": "query",
        "trace_id": "query-1",
        "started_at": "2026-01-02T00:00:00+00:00",
        "finished_at": "2026-01-02T00:00:01+00:00",
        "stages": [],
        "metadata": {"query": "什么是 RRF？"},
    }


def _ingestion_trace() -> dict[str, Any]:
    """构造一条合法的 ingestion trace（时间较旧）。

    Returns:
        可直接 ``json.dumps`` 的 trace dict。
    """
    return {
        "trace_type": "ingestion",
        "trace_id": "ingestion-1",
        "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "",
        "stages": [],
        "metadata": {"source_path": "docs/a.pdf"},
    }


def _write_standard_traces(path: Path) -> None:
    """写入"1 query + 1 ingestion + 1 坏行"的标准样本。

    Args:
        path: trace 文件路径。

    Returns:
        None。
    """
    _write_lines(
        path,
        [
            json.dumps(_query_trace(), ensure_ascii=False),
            "{this is not valid json",
            json.dumps(_ingestion_trace(), ensure_ascii=False),
        ],
    )


def test_list_traces_returns_newest_first(tmp_traces_path: Path) -> None:
    """``list_traces`` 必须按 started_at 倒序（最新在前）。"""
    _write_standard_traces(tmp_traces_path)

    traces = TraceService(tmp_traces_path).list_traces()

    assert [item["trace_id"] for item in traces] == ["query-1", "ingestion-1"]


def test_list_traces_filters_by_type(tmp_traces_path: Path) -> None:
    """指定 trace_type 时只保留该类型，另一类型被排除。"""
    _write_standard_traces(tmp_traces_path)
    service = TraceService(tmp_traces_path)

    queries = service.list_traces(trace_type="query")
    ingestions = service.list_traces(trace_type="ingestion")

    assert [item["trace_id"] for item in queries] == ["query-1"]
    assert [item["trace_id"] for item in ingestions] == ["ingestion-1"]


def test_list_traces_applies_limit(tmp_traces_path: Path) -> None:
    """limit 截断发生在排序之后：limit=1 应拿到最新那条；limit=0 返回空。"""
    _write_standard_traces(tmp_traces_path)
    service = TraceService(tmp_traces_path)

    assert [item["trace_id"] for item in service.list_traces(limit=1)] == ["query-1"]
    assert service.list_traces(limit=0) == []
    assert len(service.list_traces(limit=None)) == 2


def test_get_trace_hit_and_miss(tmp_traces_path: Path) -> None:
    """``get_trace`` 命中返回原始 dict，未命中返回 None。"""
    _write_standard_traces(tmp_traces_path)
    service = TraceService(tmp_traces_path)

    found = service.get_trace("ingestion-1")

    assert found is not None
    assert found["metadata"]["source_path"] == "docs/a.pdf"
    assert service.get_trace("does-not-exist") is None


def test_bad_lines_are_silently_skipped(tmp_traces_path: Path) -> None:
    """非法 JSON 与根节点不是对象的行都被跳过，合法行照常返回。"""
    _write_lines(
        tmp_traces_path,
        [
            json.dumps(_query_trace(), ensure_ascii=False),
            "{broken",
            json.dumps([1, 2, 3]),
            "   ",
            json.dumps(_ingestion_trace(), ensure_ascii=False),
        ],
    )

    traces = TraceService(tmp_traces_path).list_traces()

    assert [item["trace_id"] for item in traces] == ["query-1", "ingestion-1"]


def test_missing_file_returns_empty_results(tmp_path: Path) -> None:
    """文件不存在时返回空列表 / None，且不得创建空文件。"""
    missing = tmp_path / "nested" / "traces.jsonl"
    service = TraceService(missing)

    assert service.traces_path == missing.resolve()
    assert service.list_traces() == []
    assert service.get_trace("any") is None
    assert not missing.exists()


def test_get_stage_timings_expands_stages(tmp_traces_path: Path) -> None:
    """阶段耗时列表保持记录顺序，缺失耗时补 0，非法 data 置空 dict。"""
    trace = {
        "trace_id": "query-2",
        "stages": [
            {"stage": "query_processing", "elapsed_ms": 1.234, "data": {"method": "qp"}},
            {"stage": "dense_retrieval", "elapsed_ms": 2.0, "data": "not-a-dict"},
            {"stage": "rerank", "data": {"method": "none"}},
            {"stage": "dense_retrieval", "elapsed_ms": "bad", "data": None},
            "not-a-stage",
        ],
    }

    timings = TraceService(tmp_traces_path).get_stage_timings(trace)

    assert [item["stage_name"] for item in timings] == [
        "query_processing",
        "dense_retrieval",
        "rerank",
        "dense_retrieval",
    ]
    assert timings[0]["elapsed_ms"] == 1.23
    assert timings[0]["data"] == {"method": "qp"}
    assert timings[1]["data"] == {}
    assert timings[2]["elapsed_ms"] == 0.0
    assert timings[3]["elapsed_ms"] == 0.0
    assert timings[3]["data"] == {}


def test_get_stage_timings_defensive_shapes(tmp_traces_path: Path) -> None:
    """trace 不是 dict 或 stages 不是 list 时返回空列表，不抛异常。"""
    service = TraceService(tmp_traces_path)

    assert service.get_stage_timings("not-a-dict") == []  # type: ignore[arg-type]
    assert service.get_stage_timings({"stages": {"not": "a-list"}}) == []
    assert service.get_stage_timings({}) == []


def test_default_path_is_repo_relative() -> None:
    """缺省路径锚定仓库根，与 TraceCollector 的缺省值一致（CWD 无关）。"""
    service = TraceService()

    assert service.traces_path.is_absolute()
    assert service.traces_path.as_posix().endswith("logs/traces.jsonl")
