"""CLI 启动入口：用一条命令拉起 Streamlit Dashboard。

为什么存在这个模块
------------------
Dashboard 的真实命令是 ``streamlit run src/observability/dashboard/app.py``，但有两个坑
让用户很难"照着文档跑通"：Streamlit 会把**脚本所在目录**（而不是仓库根）插进
``sys.path[0]``，而 ``app.py`` 里的 ``from src....`` 依赖仓库根在路径上；以及相对脚本路径
在不同 CWD 下会指向不同文件。本脚本把"解析绝对路径 + 补仓库根 + 传端口/地址"固化到一处，
让文档里只需要写 ``uv run python scripts/start_dashboard.py``。

设计原则：
- **零业务逻辑**：不 import streamlit、不碰 Dashboard 内部模块，只拼好参数交给
  ``subprocess.run``——Dashboard 的依赖问题应该由 Streamlit 自己的报错呈现。
- **CWD 无关**：``app.py`` 绝对路径经 ``resolve_path`` 锚定仓库根（规格 2.4），
  从任意目录启动都指向同一份应用。
- **前台阻塞**：Streamlit 是长驻进程，本脚本必须等它退出；Ctrl+C 交给 Python 默认处理。

注意事项：
- ``sys.executable`` 是"当前 Python"，配合 ``uv run`` 使用才能保证 Streamlit 与项目依赖
  装在同一个环境里；写死 ``"streamlit"`` 命令会在未激活 venv 的机器上找不到。
- Windows 下重包 stdout/stderr 为 UTF-8，否则中文启动提示可能抛 ``UnicodeEncodeError``。
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

# ---------------------------------------------------------------------------
# 仓库根：scripts/start_dashboard.py 的上一级即仓库根。
# 必须赶在 import src.* 之前插入 sys.path，否则从任意 CWD 直接运行都会找不到 src 包。
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Windows 控制台默认 GBK：中文提示 / Streamlit 日志回显可能抛 UnicodeEncodeError。
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.core.network import (  # noqa: E402
    DISABLE_PROXY_ENV,
    disable_proxy_for_process,
    proxy_policy_summary,
)
from src.core.settings import REPO_ROOT, resolve_path  # noqa: E402

# Dashboard 入口（相对仓库根）：必须是绝对路径交给 Streamlit，理由见模块 docstring。
DEFAULT_APP_PATH = "src/observability/dashboard/app.py"

# Streamlit 默认端口/监听地址，与 ``streamlit run`` 的原生默认值保持一致。
DEFAULT_PORT = 8501
DEFAULT_HOST = "localhost"


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；None 表示取 ``sys.argv[1:]``。

    Returns:
        含 ``port`` / ``host`` 两个属性的 Namespace。

    Raises:
        SystemExit: ``--help`` 或参数非法（非整数端口）时由 argparse 抛出。

    Note:
        端口号用 ``int`` 类型在 argparse 层就转换：让 "--port abc" 在解析期报错，
        而不是等 Streamlit 启动后才抛一段难以理解的 traceback。
    """
    parser = argparse.ArgumentParser(
        prog="start_dashboard.py",
        description="启动 Streamlit Dashboard（等价于 streamlit run app.py 的绝对路径版）。",
    )
    # 端口：默认 8501；只在被占用时才需要改，因此不做额外探测。
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"监听端口（默认 {DEFAULT_PORT}）。",
    )
    # 监听地址：默认 localhost（仅本机可访问）。对外暴露需显式传 0.0.0.0。
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"监听地址（默认 {DEFAULT_HOST}）。",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="Dashboard 进程直连：忽略 HTTP(S)_PROXY 环境变量（不影响机器上其它应用）",
    )
    return parser.parse_args(argv)


def build_command(port: int, host: str) -> list[str]:
    """拼出启动 Streamlit 的完整命令。

    Args:
        port: 监听端口（调用方已校验范围）。
        host: 监听地址。

    Returns:
        ``[python, "-m", "streamlit", "run", <app 绝对路径>, "--server.port", ...,
        "--server.address", ...]``。

    Raises:
        FileNotFoundError: Dashboard 入口文件不存在时（安装不完整）。

    Note:
        用 ``sys.executable -m streamlit`` 而不是 ``"streamlit"``：前者保证用当前解释器
        所在的环境（uv 的 .venv），后者会受 PATH 影响，可能指向另一个 Python 环境。
    """
    # Step 1: 解析入口绝对路径。不存在就没必要启动进程，就地抛错更清楚。
    app_path = resolve_path(DEFAULT_APP_PATH)
    if not app_path.is_file():
        raise FileNotFoundError(f"Dashboard entry not found: {app_path}")

    # Step 2: 组装命令。--server.port / --server.address 是 Streamlit 的官方 CLI 覆盖项。
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
        "--server.address",
        host,
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """解析参数、校验端口并前台启动 Dashboard。

    Args:
        argv: 参数列表；None 表示取 ``sys.argv[1:]``。

    Returns:
        退出码：``0`` Streamlit 正常退出；``1`` Streamlit 非零退出；
        ``2`` 参数非法或入口文件缺失；``130`` 被用户 Ctrl+C 中断。

    Raises:
        无。预期失败都被翻译成 stderr 提示 + 退出码。

    Note:
        以 ``cwd=REPO_ROOT`` 启动子进程：Streamlit 会把相对路径（上传目录、日志等）解析到
        它自己的 CWD，锚定仓库根可以避免"从别处启动导致数据目录跑偏"。
    """
    args = _parse_args(argv)

    # Step 0: 网络策略——--no-proxy 只影响本进程及它拉起的 Streamlit 子进程，
    # 机器上的代理/浏览器不受影响（环境变量是进程私有的）。
    if args.no_proxy:
        os.environ[DISABLE_PROXY_ENV] = "1"
    disable_proxy_for_process()

    # Step 1: 端口范围校验。0/负数/超过 65535 都会被操作系统拒绝，提前拦下更友好。
    if not 1 <= args.port <= 65535:
        print(f"[ERROR] --port 必须在 1-65535 之间，收到 {args.port}", file=sys.stderr)
        return 2

    # Step 2: 拼装命令。入口文件缺失属于安装不完整 → 退出码 2。
    try:
        command = build_command(args.port, args.host)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    # Step 3: 先告诉用户访问地址（Streamlit 自己也会打印，这里给的是"可复制"的一行）。
    print(f"[INFO] 启动 Dashboard: http://{args.host}:{args.port}")
    print(f"[INFO] network: {proxy_policy_summary()}")
    print(f"[INFO] 命令: {' '.join(command)}")

    # Step 4: 前台阻塞运行。KeyboardInterrupt（Ctrl+C）是正常退出方式，映射成 130。
    try:
        completed = subprocess.run(command, cwd=str(REPO_ROOT), check=False)
    except KeyboardInterrupt:
        print("\n[INFO] Dashboard 已被用户中断。", file=sys.stderr)
        return 130
    except OSError as exc:
        print(f"[ERROR] 无法启动 Streamlit 子进程：{exc}", file=sys.stderr)
        return 2

    # Step 5: 透传 Streamlit 的退出状态——非零说明启动失败（端口占用/依赖缺失等）。
    if completed.returncode != 0:
        print(f"[ERROR] Streamlit 退出，返回码 {completed.returncode}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # 用 SystemExit 携带退出码，让外层脚本 / CI 拿到 Streamlit 的真实结束状态。
    raise SystemExit(main())
