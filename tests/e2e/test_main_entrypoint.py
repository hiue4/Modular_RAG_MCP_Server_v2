"""E2E：``main.py`` 进程入口的启动 / 退出 / 配置失败语义。

覆盖点（对应规格 10.1 与验收 V4）：

- ``python main.py`` 在 stdin 立即 EOF 时以 0 退出，且 **stdout 一个字节都没有**。
- 启动日志（``MCP server ... started`` / ``stopped``）全部落在 stderr。
- 配置不合法时 ``main()`` 返回 1，stderr 给出可操作提示，且不导入重型依赖。

设计原则：
- 子进程真实运行，不 mock。配置失败路径用 monkeypatch 注入异常，避免改动仓库里的
  ``config/settings.yaml``（测试不得有全局副作用）。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import main as main_module
from src.core.settings import SettingsError

pytestmark = pytest.mark.e2e

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_main_process_starts_and_exits_cleanly_on_eof() -> None:
    """stdin 立即 EOF：进程正常退出、stdout 为空、日志在 stderr。"""
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "main.py")],
        cwd=str(REPO_ROOT),
        input="",  # 立即关闭 stdin，模拟客户端断开
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )

    assert completed.returncode == 0, completed.stderr[-2000:]
    # stdout 必须严格为空：任何字节都可能被客户端当成 JSON-RPC 报文。
    assert completed.stdout == ""
    assert "MCP server" in completed.stderr


def test_main_returns_1_on_settings_error(monkeypatch, capsys) -> None:
    """配置错误 → 返回码 1 + 两行 stderr 提示（不抛 traceback）。"""
    def _raise_settings_error(*_args, **_kwargs):
        raise SettingsError("Missing required field: llm.provider")

    # main 模块是 `from ... import load_settings`，因此要 patch 它自己的名字。
    monkeypatch.setattr(main_module, "load_settings", _raise_settings_error)

    exit_code = main_module.main()

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "configuration error" in captured.err
    assert "fix config/settings.yaml" in captured.err


def test_main_survives_missing_config_file(monkeypatch, capsys) -> None:
    """配置文件不存在同样走友好失败路径（FileNotFoundError 也被捕获）。"""
    def _raise_file_not_found(*_args, **_kwargs):
        raise FileNotFoundError("config/settings.yaml")

    monkeypatch.setattr(main_module, "load_settings", _raise_file_not_found)

    exit_code = main_module.main()

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "configuration error" in captured.err
