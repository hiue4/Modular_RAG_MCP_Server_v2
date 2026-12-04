"""E2E：Streamlit Dashboard 冒烟（结构 + 真实 HTTP 启动）。

覆盖点（对应验收 V7）：

- 六个页面模块都存在可调用的 ``render()``，入口暴露六个 ``_page_*`` 包装函数。
- ``streamlit run app.py`` 能在指定端口真正起来，并返回 HTTP 200。

设计原则：
- 结构断言不依赖 streamlit 运行时（``st.Page`` 在 bare mode 下不能构造，故不调用它）。
- HTTP 检查用独立端口 + 超时轮询，结束时一定 kill 子进程，绝不留下监听端口。
- HTTP 启动较慢（streamlit 冷启动 3-8 秒），给 90 秒上限；失败时把 stdout/stderr tail
  带进断言信息，便于定位。
"""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e

REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = REPO_ROOT / "src" / "observability" / "dashboard"


def test_six_page_modules_expose_render() -> None:
    """六个页面模块必须各自暴露可调用的 render()。"""
    page_names = [
        "overview",
        "data_browser",
        "ingestion_manager",
        "ingestion_traces",
        "query_traces",
        "evaluation_panel",
    ]

    for name in page_names:
        module = __import__(f"src.observability.dashboard.pages.{name}", fromlist=["render"])
        assert callable(getattr(module, "render", None)), f"{name} 缺少 render()"


def test_app_exposes_six_page_wrappers_and_main() -> None:
    """app.py 必须有六个 _page_* 包装函数与 main()（入口契约）。"""
    import src.observability.dashboard.app as app_module

    for name in (
        "_page_overview",
        "_page_data_browser",
        "_page_ingestion_manager",
        "_page_ingestion_traces",
        "_page_query_traces",
        "_page_evaluation_panel",
    ):
        assert callable(getattr(app_module, name, None)), f"app 缺少 {name}"

    assert callable(app_module.main)
    assert (DASHBOARD_DIR / "app.py").exists()


def _wait_for_http(url: str, timeout_s: float) -> int:
    """轮询 URL 直到拿到 HTTP 状态码或超时。

    Args:
        url: 目标地址（localhost）。
        timeout_s: 最长等待秒数。

    Returns:
        HTTP 状态码（例如 200）。

    Raises:
        RuntimeError: 超时仍未拿到任何响应时。
    """
    deadline = time.monotonic() + timeout_s
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310 - localhost
                return int(response.status)
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            last_error = exc
            time.sleep(1.0)
    raise RuntimeError(f"dashboard did not answer at {url} within {timeout_s}s: {last_error}")


def test_streamlit_server_answers_http() -> None:
    """真实拉起 streamlit，断言首页返回 200，然后无条件回收进程。"""
    port = 8597
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(DASHBOARD_DIR / "app.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    try:
        status = _wait_for_http(f"http://127.0.0.1:{port}", timeout_s=90)
        assert status == 200
    except RuntimeError as exc:
        stdout_tail = ""
        stderr_tail = ""
        # 进程已退出时才能安全读取；否则用 kill 后读取，避免管道背压。
        try:
            process.kill()
            stdout_tail, stderr_tail = process.communicate(timeout=15)
        except (subprocess.TimeoutExpired, ValueError):  # pragma: no cover
            pass
        raise AssertionError(f"{exc}\nSTDOUT:\n{stdout_tail[-2000:]}\nSTDERR:\n{stderr_tail[-2000:]}") from exc
    finally:
        # 无论断言成败都要收掉进程：残留监听会让后续测试/人工验证抢不到端口。
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:  # pragma: no cover
                process.kill()
                process.wait(timeout=10)
