"""TraceContext 的单元测试。

覆盖点（对应规格 6.1）：

- ``record_stage`` 追加条目、登记阶段耗时、保留 data。
- ``finish`` 后总耗时可读、``to_dict`` schema 完整。
- ``get_stage_data`` 的 last-write-wins 语义与未命中返回 None。
- 查未记录阶段耗时抛 KeyError。

设计原则：
- 不 sleep：总耗时只断言">= 0 且是 float"，不引入不稳定时间断言。
"""

from __future__ import annotations

import pytest

from src.core.trace.trace_context import TraceContext


def test_record_stage_appends_entry() -> None:
    """一次 record_stage 必须追加一条含 stage/timestamp/data 的条目。"""
    trace = TraceContext(trace_type="query")

    trace.record_stage("query_processing", {"method": "query_processor", "keywords": ["rag"]})

    assert len(trace.stages) == 1
    entry = trace.stages[0]
    assert entry["stage"] == "query_processing"
    assert entry["data"]["method"] == "query_processor"
    assert "timestamp" in entry


def test_record_stage_registers_elapsed() -> None:
    """传了 elapsed_ms 才登记阶段耗时，并四舍五入到 2 位。"""
    trace = TraceContext()
    trace.record_stage("dense_retrieval", {"method": "dense"}, elapsed_ms=12.3456)

    assert trace.stages[0]["elapsed_ms"] == 12.35
    assert trace.elapsed_ms("dense_retrieval") == 12.35


def test_elapsed_ms_of_unknown_stage_raises() -> None:
    """未登记的阶段耗时查不到 → KeyError（不静默返回 0，避免掩盖埋点遗漏）。"""
    trace = TraceContext()

    with pytest.raises(KeyError):
        trace.elapsed_ms("nope")


def test_total_elapsed_before_and_after_finish() -> None:
    """finish 前后都能算总耗时；finish 后固定不变。"""
    trace = TraceContext()
    trace.record_stage("split", {"method": "recursive"}, elapsed_ms=1.0)

    before = trace.elapsed_ms()
    trace.finish()
    after = trace.elapsed_ms()

    assert before >= 0.0
    assert after >= before


def test_to_dict_schema() -> None:
    """to_dict 必须产出 JSONL 行所需的全部键。"""
    trace = TraceContext(trace_type="ingestion")
    trace.metadata["source_path"] = "a.pdf"
    trace.record_stage("load", {"method": "markitdown"}, elapsed_ms=3.0)
    trace.finish()

    payload = trace.to_dict()

    assert set(payload) == {
        "trace_id",
        "trace_type",
        "started_at",
        "finished_at",
        "total_elapsed_ms",
        "stages",
        "metadata",
    }
    assert payload["trace_type"] == "ingestion"
    assert payload["metadata"]["source_path"] == "a.pdf"
    assert payload["total_elapsed_ms"] >= 0.0


def test_to_dict_returns_copies() -> None:
    """to_dict 的 stages/metadata 是拷贝：调用方改动不回写 trace。"""
    trace = TraceContext()
    trace.metadata["k"] = "v"
    payload = trace.to_dict()

    payload["metadata"]["k"] = "changed"
    payload["stages"].append({"stage": "fake"})

    assert trace.metadata["k"] == "v"
    assert trace.stages == []


def test_get_stage_data_last_write_wins() -> None:
    """同名阶段多次记录时，返回最近一次（重试 / 多批次语义）。"""
    trace = TraceContext()
    trace.record_stage("batch_0", {"status": "failed"})
    trace.record_stage("batch_0", {"status": "ok"})

    assert trace.get_stage_data("batch_0") == {"status": "ok"}


def test_get_stage_data_missing_returns_none() -> None:
    """未记录过的阶段返回 None（Dashboard 据此判断阶段是否存在）。"""
    assert TraceContext().get_stage_data("never") is None


def test_default_trace_type_is_query() -> None:
    """默认 trace_type 是 query（Dashboard 分页依赖）。"""
    assert TraceContext().trace_type == "query"
