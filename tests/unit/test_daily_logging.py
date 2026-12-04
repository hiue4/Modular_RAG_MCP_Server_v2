"""按日期落盘的 CLI 日志（src/observability/logger.py 新增部分）的单元测试。

覆盖点：

- ``daily_log_path`` 生成 ``logs/YYYY-MM-DD/<name>.log`` 形态的路径。
- ``configure_cli_logging`` 真写文件、重复调用不重复挂 handler（幂等）。
- ``progress_step`` / ``log_progress`` 的步长与格式。

设计原则：
- 全部写 ``tmp_path``，并在用例结束时摘掉挂在 root 上的 FileHandler，
  避免它指向已删除的临时目录、影响后续测试。
"""

from __future__ import annotations

import logging
import re

from src.observability.logger import (
    configure_cli_logging,
    daily_log_path,
    log_progress,
    progress_step,
)


def _detach_daily_handlers() -> None:
    """从 root logger 上摘掉并关闭所有按日期落盘的 handler。

    Returns:
        None。

    Raises:
        无。

    Note:
        root 上的 handler 是进程级状态；测试结束后必须清理，否则后续测试的日志
        会写进已被删除的临时文件。
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_daily_log_file", None):
            root.removeHandler(handler)
            handler.close()


def test_daily_log_path_has_date_directory(tmp_path) -> None:
    """路径形如 logs/2026-12-04/ingest.log。"""
    path = daily_log_path("ingest", log_dir=tmp_path)

    assert path.name == "ingest.log"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.parent.name)
    assert path.parent.parent == tmp_path


def test_configure_writes_lines_and_is_idempotent(tmp_path) -> None:
    """同一路径只挂一个 handler，日志真的落到当天文件里。"""
    try:
        first = configure_cli_logging("demo", log_dir=tmp_path, console=False)
        second = configure_cli_logging("demo", log_dir=tmp_path, console=False)

        assert first == second
        handlers = [
            handler
            for handler in logging.getLogger().handlers
            if getattr(handler, "_daily_log_file", None) == str(first)
        ]
        assert len(handlers) == 1

        logger = logging.getLogger("src.demo.module")
        logger.info("hello from demo")
        log_progress(logger, "captioning", 5, 10, "ok=4 failed=1")
        for handler in handlers:
            handler.flush()

        text = first.read_text(encoding="utf-8")
        assert "hello from demo" in text
        assert "[progress] captioning 5/10 (50%) | ok=4 failed=1" in text
    finally:
        _detach_daily_handlers()


def test_log_progress_ignores_non_positive_total() -> None:
    """total<=0 时不写日志（避免除零与无意义输出）。"""
    logger = logging.getLogger("src.demo.progress")

    log_progress(logger, "captioning", 1, 0)  # 不应抛异常


def test_progress_step_returns_sane_values() -> None:
    """步长：大总量按 10 桶切，小总量至少为 1。"""
    assert progress_step(97) == 9
    assert progress_step(500) == 50
    assert progress_step(3) == 1
    assert progress_step(0) == 1
