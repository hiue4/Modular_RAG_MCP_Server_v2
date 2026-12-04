"""JSONL 日志与 trace 落盘（src/observability/logger.py）的单元测试。

覆盖点（对应规格 6.4）：

- ``JSONFormatter`` 输出单行 JSON，含 timestamp/level/logger/message 与额外字段。
- 不可序列化的额外字段用 ``str()`` 兜底，不让格式化本身抛异常。
- ``write_trace`` 直接追加一行 JSON，逐行可 ``json.loads``。
- ``TraceCollector.collect`` 与 ``write_trace`` 输出的 schema 一致。
- ``get_trace_logger`` 重复调用不重复挂 handler。

设计原则：
- 全部写 ``tmp_path``，绝不触碰真实 ``logs/traces.jsonl``。
"""

from __future__ import annotations

import json
import logging

from src.core.trace.trace_collector import TraceCollector
from src.core.trace.trace_context import TraceContext
from src.observability.logger import JSONFormatter, get_trace_logger, write_trace


def _record(message: str = "hello", **extra: object) -> logging.LogRecord:
    """构造一条带额外字段的 LogRecord。

    Args:
        message: 日志消息。
        **extra: 通过 ``extra`` 语义附加的业务字段。

    Returns:
        可直接交给 formatter 使用的 LogRecord。

    Note:
        ``logging.LogRecord`` 的构造签名很长，这里封装一次避免每个用例重复。
    """
    record = logging.LogRecord(
        name="modular-rag.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_json_formatter_core_fields() -> None:
    """基础四字段必须齐全且可 JSON 解析。"""
    payload = json.loads(JSONFormatter().format(_record("hi")))

    assert payload["level"] == "INFO"
    assert payload["logger"] == "modular-rag.test"
    assert payload["message"] == "hi"
    assert payload["timestamp"].endswith("+00:00")


def test_json_formatter_merges_extra_fields() -> None:
    """extra 附加的业务字段应并入顶层。"""
    payload = json.loads(JSONFormatter().format(_record("hi", trace_id="abc", stage="load")))

    assert payload["trace_id"] == "abc"
    assert payload["stage"] == "load"


def test_json_formatter_is_single_line() -> None:
    """输出必须是单行：多行 JSON 会破坏按行采集。"""
    formatted = JSONFormatter().format(_record("hi", nested={"a": [1, 2]}))

    assert "\n" not in formatted


def test_json_formatter_falls_back_to_str() -> None:
    """不可 JSON 化的值用 str() 兜底，而不是抛 TypeError。"""
    payload = json.loads(JSONFormatter().format(_record("hi", weird=object())))

    assert isinstance(payload["weird"], str)


def test_write_trace_appends_parseable_lines(tmp_path) -> None:
    """write_trace 连续两次追加 → 两行，且每行都能 json.loads。"""
    path = tmp_path / "traces.jsonl"

    write_trace({"trace_id": "1", "trace_type": "query"}, path)
    write_trace({"trace_id": "2", "trace_type": "ingestion"}, path)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["trace_id"] == "1"
    assert json.loads(lines[1])["trace_type"] == "ingestion"


def test_trace_collector_matches_write_trace_schema(tmp_path) -> None:
    """TraceCollector 与 write_trace 的运行时 schema 必须一致（同一序列化参数）。"""
    path = tmp_path / "traces.jsonl"
    trace = TraceContext(trace_type="query")
    trace.metadata["query"] = "测试"
    trace.record_stage("fusion", {"method": "rrf"}, elapsed_ms=1.0)

    TraceCollector(path).collect(trace)

    payload = json.loads(path.read_text(encoding="utf-8").strip())
    assert payload["metadata"]["query"] == "测试"
    assert payload["stages"][0]["stage"] == "fusion"
    # collect 自动 finish：finished_at 不应为 None。
    assert payload["finished_at"] is not None


def test_trace_collector_creates_parent_directory(tmp_path) -> None:
    """构造 collector 时必须自动建父目录。"""
    path = tmp_path / "nested" / "dir" / "traces.jsonl"

    collector = TraceCollector(path)

    assert collector.path == path.resolve()
    assert path.parent.exists()


def test_get_trace_logger_is_idempotent(tmp_path) -> None:
    """重复调用不重复挂 handler（否则每行日志会被写多次）。"""
    path = tmp_path / "trace.log"

    first = get_trace_logger(path, name="modular-rag.trace.test-idempotent")
    handlers_after_first = len(first.handlers)
    second = get_trace_logger(path, name="modular-rag.trace.test-idempotent")

    assert first is second
    assert len(second.handlers) == handlers_after_first
    # 清理：避免 handler 泄漏到其它测试（同一个 logger 名只在本用例内使用）。
    for handler in list(first.handlers):
        handler.close()
        first.removeHandler(handler)
