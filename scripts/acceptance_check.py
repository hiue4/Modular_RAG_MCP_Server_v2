"""验收总控脚本：一条命令跑完 V1–V12 的离线部分，并打印打勾清单。

为什么存在这个脚本
------------------
规格 17.2 的验收清单有 12 项，人工逐条敲命令既慢又容易漏（尤其是"跑完单元测试还要
再跑一次 -m 'not llm'"这种顺序要求）。本脚本把这套序列固化成一次执行：

    uv run python scripts/acceptance_check.py

它只做**编排与判定**，不重新实现任何测试逻辑：每一步都是调用仓库既有的
ruff / mypy / pytest，或者读取 `src/` 做 AST 注释审计。因此脚本本身出问题不会
让验收结论失真——每一步的退出码就是唯一判据。

设计原则：
- **只读**：除了 pytest 自己写 tmp_path（以及 MCP e2e 顺带创建的空 `data/db/chroma`），
  脚本不修改仓库、不写 trace、不改配置。
- **失败可定位**：任一步失败时打印该步输出的最后 N 行，而不是只给一个红叉。
- **可裁剪**：`--fast` 只跑单元测试与注释审计，适合提交前快检；`--no-quality` 跳过
  ruff/mypy，适合只关心行为的场景。
- **如实报告**：需要真实 API Key 的 V2/V3 明确标"跳过"，绝不把"没跑"包装成"通过"。

注意事项：
- 必须在仓库根、且在 `uv` 环境内运行（`uv run python scripts/acceptance_check.py`），
  否则 ruff/mypy/pytest 可能来自全局环境，版本与 `uv.lock` 不一致。
- 退出码：0 = 已执行的检查全部通过；1 = 有检查失败；2 = 环境/参数错误。
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Windows 控制台默认编码常常不是 UTF-8：脚本输出含中文与 ✅/❌ 图标，
# 不重包会在 GBK 控制台上直接 UnicodeEncodeError（规格 2.4 的硬性要求）。
# ---------------------------------------------------------------------------
if sys.platform == "win32":  # pragma: no cover - 平台相关
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# 仓库根：scripts/acceptance_check.py → parents[1]。
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 子进程统一使用 UTF-8，避免 pytest 在 Windows 上用 GBK 输出导致乱码/解码失败。
_CHILD_ENV = {
    **os.environ,
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUTF8": "1",
}

# 失败时回显的尾部行数：太多会淹没结论，太少看不到真正的报错。
_TAIL_LINES = 30


@dataclass
class StepResult:
    """一个验收步骤的执行结果。

    Attributes:
        key: 步骤标识（``lock`` / ``ruff`` / ``unit`` …），供清单映射使用。
        title: 面向用户的中文标题。
        passed: 是否通过；``skipped`` 为 True 时该值无意义。
        skipped: 是否因环境缺失（如没有 uv）而跳过。
        seconds: 耗时（秒）。
        detail: 附注（失败摘要 / 跳过原因）。
        output: 完整输出（仅失败时用于回显尾部）。

    Example:
        >>> StepResult(key="unit", title="单元测试", passed=True, seconds=7.5).passed
        True

    Note:
        这是纯数据对象，不持有任何进程句柄；脚本退出后结果仅用于打印与 --json。
    """

    key: str
    title: str
    passed: bool
    seconds: float = 0.0
    skipped: bool = False
    detail: str = ""
    output: str = field(default="", repr=False)


def _tool_command(name: str) -> list[str]:
    """定位工具可执行文件（优先使用当前虚拟环境里的版本）。

    Args:
        name: 工具名，如 ``"ruff"`` / ``"mypy"`` / ``"pytest"``。

    Returns:
        可直接交给 ``subprocess.run`` 的命令前缀列表。

    Raises:
        无。

    Note:
        优先找 ``sys.executable`` 同目录下的脚本（uv 的 .venv/Scripts），保证用的是
        `uv.lock` 锁定的版本；找不到再退回 PATH；最后才尝试 ``python -m``。
    """
    # Step 1: 同目录（Windows 为 .exe）——uv 环境下的常规位置。
    suffix = ".exe" if os.name == "nt" else ""
    candidate = Path(sys.executable).with_name(f"{name}{suffix}")
    if candidate.exists():
        return [str(candidate)]

    # Step 2: PATH 兜底（例如在系统 Python 里直接跑脚本）。
    found = shutil.which(name)
    if found:
        return [found]

    # Step 3: 最后尝试模块方式（mypy/pytest 支持，ruff 不一定）。
    return [sys.executable, "-m", name]


def _tail(text: str, lines: int = _TAIL_LINES) -> str:
    """截取输出的最后若干行（失败回显用）。

    Args:
        text: 完整 stdout+stderr。
        lines: 保留行数，必须是正数。

    Returns:
        末尾最多 ``lines`` 行组成的字符串；输入为空时返回空串。

    Raises:
        无。
    """
    if not text.strip():
        return ""
    return "\n".join(text.rstrip().splitlines()[-lines:])


def _run_step(
    key: str,
    title: str,
    command: Sequence[str],
    timeout: float,
    verbose: bool,
) -> StepResult:
    """执行一条外部命令并封装成 StepResult。

    Args:
        key: 步骤标识。
        title: 中文标题。
        command: 完整命令（含可执行文件与参数）。
        timeout: 超时秒数；超时按失败处理。
        verbose: True 时把子进程输出直接透传到当前终端。

    Returns:
        执行结果；非零退出码或超时 → ``passed=False`` 且带输出尾部。

    Raises:
        无。所有异常都被翻译成失败结果，保证一个坏步骤不会中断整轮验收。

    Note:
        ``FileNotFoundError`` 单独标记为 skipped：典型场景是环境里没有安装 uv/ruff，
        这属于"没条件验"，而不是"验不通过"。
    """
    started = time.monotonic()
    printable = " ".join(command)

    try:
        completed = subprocess.run(
            list(command),
            cwd=str(REPO_ROOT),
            env=_CHILD_ENV,
            capture_output=not verbose,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError:
        return StepResult(
            key=key,
            title=title,
            passed=False,
            skipped=True,
            detail=f"命令不存在：{printable}",
            seconds=time.monotonic() - started,
        )
    except subprocess.TimeoutExpired:
        return StepResult(
            key=key,
            title=title,
            passed=False,
            detail=f"超时（>{timeout:.0f}s）：{printable}",
            seconds=time.monotonic() - started,
        )

    elapsed = time.monotonic() - started
    output = "" if verbose else f"{completed.stdout or ''}{completed.stderr or ''}"
    passed = completed.returncode == 0
    detail = "" if passed else f"退出码 {completed.returncode}：{printable}"
    return StepResult(
        key=key,
        title=title,
        passed=passed,
        seconds=elapsed,
        detail=detail,
        output=output,
    )


def _audit_docstrings() -> StepResult:
    """审计 `src/` 的模块与函数注释完整性（对应验收 V10）。

    Args:
        无。

    Returns:
        审计结果：``passed`` 表示"全部函数/类都有 docstring 且含 Args/Returns/Raises"，
        ``detail`` 里给出统计（总数 / 缺失数 / 前几条缺失位置）。

    Raises:
        无。单个文件语法错误会被记录为缺失并计入失败，而不是抛异常。

    Note:
        与规格 2.2 的判据保持一致：类只要求 docstring 本身（其字段说明在 Attributes
        段落），普通函数额外要求 Args/Returns/Raises 三段齐全。
    """
    started = time.monotonic()
    total = 0
    problems: list[str] = []

    # Step 1: 遍历 src/ 下全部 .py，解析 AST 后逐个定义检查。
    for path in sorted((REPO_ROOT / "src").rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError as exc:  # 语法错误本身就是严重问题，必须计入
            problems.append(f"{path.relative_to(REPO_ROOT)}: SyntaxError: {exc.msg}")
            continue

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            total += 1
            doc = ast.get_docstring(node) or ""
            location = f"{path.relative_to(REPO_ROOT)}:{node.lineno}:{node.name}"

            # Step 2: 缺失 docstring 直接算问题。
            if not doc.strip():
                problems.append(f"{location} 缺 docstring")
                continue
            # Step 3: 类只需要职责说明；函数要求三段字段齐全。
            if isinstance(node, ast.ClassDef):
                continue
            missing = [name for name in ("Args:", "Returns:", "Raises:") if name not in doc]
            if missing:
                problems.append(f"{location} 缺 {'/'.join(missing)}")

    elapsed = time.monotonic() - started
    passed = not problems
    detail = f"{total} 个类/函数，缺失 {len(problems)} 处"
    if problems:
        detail += "：" + "；".join(problems[:3])
    return StepResult(
        key="docstrings",
        title="注释完整性（V10）",
        passed=passed,
        seconds=elapsed,
        detail=detail,
    )


def _cli_smoke() -> StepResult:
    """对六个 CLI 做 ``--help`` 冒烟（保证入口可导入、参数解析可用）。

    Args:
        无。

    Returns:
        汇总结果：任一脚本 ``--help`` 非零退出即失败，``detail`` 给出失败者。

    Raises:
        无。

    Note:
        只跑 ``--help``，不跑真实业务：真实摄取/查询需要 API Key，属于 V2/V3 的人工步骤。
    """
    started = time.monotonic()
    scripts = [
        "scripts/ingest.py",
        "scripts/query.py",
        "scripts/evaluate.py",
        "scripts/rebuild_bm25_index.py",
        "scripts/start_dashboard.py",
        "scripts/check_config.py",
        "scripts/cost_report.py",
        "scripts/delete_documents.py",
        "scripts/benchmark_retrieval.py",
    ]
    failed: list[str] = []
    for relative in scripts:
        try:
            completed = subprocess.run(
                [sys.executable, relative, "--help"],
                cwd=str(REPO_ROOT),
                env=_CHILD_ENV,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            failed.append(f"{relative}(超时)")
            continue
        if completed.returncode != 0:
            failed.append(f"{relative}(rc={completed.returncode})")

    return StepResult(
        key="cli",
        title="CLI 入口冒烟（10 个 --help）",
        passed=not failed,
        seconds=time.monotonic() - started,
        detail="; ".join(failed) if failed else f"{len(scripts)}/{len(scripts)} 通过",
    )


def _check_uv_lock() -> StepResult:
    """校验 `uv.lock` 与 `pyproject.toml` 一致（对应验收 V1 的可复现性）。

    Args:
        无。

    Returns:
        结果；环境里没有 uv 时标记为 skipped。

    Raises:
        无。

    Note:
        ``uv lock --check`` 不写文件、不联网（有缓存时），是 V1 最轻量的判据；
        真正的 `uv sync --extra dev` 由用户首次初始化时执行。
    """
    started = time.monotonic()
    if not (REPO_ROOT / "uv.lock").exists():
        return StepResult(
            key="lock",
            title="依赖锁一致性（V1）",
            passed=False,
            skipped=True,
            seconds=time.monotonic() - started,
            detail="uv.lock 不存在（请先执行 uv sync --extra dev）",
        )

    uv = shutil.which("uv")
    if not uv:
        return StepResult(
            key="lock",
            title="依赖锁一致性（V1）",
            passed=False,
            skipped=True,
            seconds=time.monotonic() - started,
            detail="PATH 上找不到 uv，跳过锁校验",
        )

    result = _run_step(
        key="lock",
        title="依赖锁一致性（V1）",
        command=[uv, "lock", "--check"],
        timeout=180,
        verbose=False,
    )
    if result.passed:
        result.detail = "uv.lock 与 pyproject.toml 一致"
    return result


def _print_header() -> None:
    """打印环境信息头（不含任何密钥内容）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。

    Note:
        只报告 `.env` **是否存在**，绝不读取或打印其中的值。
    """
    env_state = "存在" if (REPO_ROOT / ".env").exists() else "不存在（仅 .env.example）"
    print("=" * 72)
    print("Modular RAG MCP Server —— 验收自检")
    print("=" * 72)
    print(f"仓库根      : {REPO_ROOT}")
    print(f"Python      : {sys.version.split()[0]}  ({sys.executable})")
    print(f".env        : {env_state}")
    print("-" * 72)


def _has_llm_credentials() -> bool:
    """判断环境里是否存在任何一组可用于真实 LLM 调用的密钥。

    Returns:
        True 表示至少配置了一组 provider 密钥（或选择了本地 ollama）。

    Raises:
        无。

    Note:
        只读环境变量、**不读 .env 的内容**：`.env` 由各 Provider 在构造时通过
        python-dotenv 加载，本函数只需要判断"是否有条件跑 llm 用例"。
        ollama 视为可用（本地模型无需 key，但需要 ollama serve 在跑）。
    """
    for name in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "AZURE_OPENAI_API_KEY"):
        if os.environ.get(name):
            return True
    # 配置里选了 ollama 时也允许尝试（真实可用性由用例自身决定）。
    try:
        import yaml  # 延迟导入：只有开启 --with-llm 时才需要

        with (REPO_ROOT / "config" / "settings.yaml").open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        provider = str((raw.get("llm") or {}).get("provider", "")).lower()
        return provider == "ollama"
    except (OSError, ImportError):
        return False


def _planned_total(args: argparse.Namespace) -> int:
    """按参数预估本次要执行的步骤数（用于进度条 ``[i/N]``）。

    Args:
        args: 命令行参数。

    Returns:
        步骤总数。

    Raises:
        无。

    Note:
        必须与 ``_run_all`` 实际 emit 的次数严格一致，否则进度显示会错位；
        两处都从同一组开关推导，改一处就要同步另一处。
    """
    total = 2  # 锁校验 + 注释审计
    if not args.no_quality:
        total += 2  # ruff + mypy
    total += 1  # 单元测试
    if not args.fast:
        total += 2  # 全量套件 + CLI 冒烟
    if args.with_llm:
        total += 1  # 真实 LLM 用例
    return total


def _run_all(args: argparse.Namespace, on_step=None) -> list[StepResult]:
    """按既定顺序执行全部检查步骤，并在每步结束时回调。

    Args:
        args: 命令行参数（控制 fast / no_quality / verbose）。
        on_step: 可选回调 ``(result, index)``；用于边跑边打印进度。

    Returns:
        有序的 StepResult 列表。

    Raises:
        无。单步失败不会抛出，由调用方汇总。

    Note:
        顺序经过刻意安排：先快后慢。锁校验与静态检查几秒内结束，跑挂了可以立刻修，
        不必等 30 秒的测试套件跑完才发现 ruff 有错。
    """
    results: list[StepResult] = []

    def emit(result: StepResult) -> None:
        """记录一步结果并触发进度回调。

        Args:
            result: 该步结果。

        Returns:
            None。

        Raises:
            无。
        """
        results.append(result)
        if on_step is not None:
            on_step(result, len(results))

    emit(_check_uv_lock())

    if not args.no_quality:
        emit(
            _run_step(
                key="ruff",
                title="Lint（ruff）",
                command=[*_tool_command("ruff"), "check", "src", "tests", "main.py", "scripts"],
                timeout=300,
                verbose=args.verbose,
            )
        )
        emit(
            _run_step(
                key="mypy",
                title="类型检查（mypy）",
                command=[*_tool_command("mypy"), "src"],
                timeout=600,
                verbose=args.verbose,
            )
        )

    emit(
        _run_step(
            key="unit",
            title="单元测试（V11，无需密钥）",
            command=[*_tool_command("pytest"), "tests/unit", "-q"],
            timeout=900,
            verbose=args.verbose,
        )
    )

    if args.fast:
        print("\n[--fast] 跳过集成/E2E 套件与 CLI 冒烟。\n")
    else:
        emit(
            _run_step(
                key="full",
                title='全量离线套件（-m "not llm"）',
                command=[*_tool_command("pytest"), "-m", "not llm", "-q"],
                timeout=1800,
                verbose=args.verbose,
            )
        )
        emit(_cli_smoke())

    if args.with_llm:
        # Step: 真实 LLM/Vision 用例。没有密钥时如实标 skipped，而不是让 pytest 全 skip
        # 后显示"通过"——那会把"没验"伪装成"验过了"。
        if not _has_llm_credentials():
            emit(
                StepResult(
                    key="llm",
                    title="真实 LLM 链路（-m llm）",
                    passed=False,
                    skipped=True,
                    detail="未配置任何 LLM 密钥（OPENAI/DEEPSEEK/AZURE）且未选择 ollama",
                )
            )
        else:
            emit(
                _run_step(
                    key="llm",
                    title="真实 LLM 链路（-m llm）",
                    command=[*_tool_command("pytest"), "-m", "llm", "-q"],
                    timeout=1800,
                    verbose=args.verbose,
                )
            )

    emit(_audit_docstrings())
    return results


def _print_progress(result: StepResult, index: int, total: int) -> None:
    """单步执行完立即打印一行进度。

    Args:
        result: 该步结果。
        index: 当前序号（1 基）。
        total: 步骤总数。

    Returns:
        None。

    Raises:
        无。
    """
    if result.skipped:
        icon = "⏭"
    elif result.passed:
        icon = "✅"
    else:
        icon = "❌"
    print(f"[{index}/{total}] {icon} {result.title}  ({result.seconds:.1f}s)  {result.detail}")
    if not result.passed and not result.skipped and result.output:
        print("-" * 72)
        print(_tail(result.output))
        print("-" * 72)


def _passed_count(result: StepResult) -> int | None:
    """从 pytest 输出里提取通过用例数（``"783 passed"`` → 783）。

    Args:
        result: 某一步的执行结果；其 ``output`` 里含 pytest 汇总行。

    Returns:
        通过数；解析不到（非 pytest 步骤或输出被裁剪）时返回 None。

    Raises:
        无。

    Note:
        Detail 文案里的数字必须来自真实输出，不能写死——否则用例数变化后
        清单会静默说谎。
    """
    import re

    match = re.search(r"(\d+) passed", result.output or "")
    return int(match.group(1)) if match else None


def _v_rows(results: list[StepResult]) -> list[tuple[str, str, str]]:
    """把步骤结果映射成 V1–V12 的验收清单行。

    Args:
        results: 全部步骤结果。

    Returns:
        ``(验收项, 状态图标, 说明)`` 三元组列表。

    Raises:
        无。

    Note:
        V2/V3 需要真实 Embedding/LLM 密钥与真实 PDF，无法在离线自检里判定，
        固定标记为"跳过（需真实密钥）"——这是如实报告，不是失败。
    """
    by_key = {result.key: result for result in results}

    def state(key: str, ok_text: str, skip_text: str = "未执行") -> tuple[str, str]:
        result = by_key.get(key)
        if result is None:
            return "⏭", skip_text
        if result.skipped:
            return "⏭", result.detail or skip_text
        return ("✅", ok_text) if result.passed else ("❌", result.detail or "失败")

    def count_text(key: str, template: str, fallback: str) -> str:
        """把 pytest 通过数拼进说明文字；拿不到数字时退回固定文案。"""
        result = by_key.get(key)
        if result is None or not result.passed:
            return fallback
        count = _passed_count(result)
        return template.format(count=count) if count is not None else fallback

    lock_state = state("lock", "uv.lock 与 pyproject 一致")
    unit_state = state(
        "unit", count_text("unit", "{count} 个单元用例通过", "单元测试通过")
    )
    full_state = state(
        "full", count_text("full", "单元 + 集成 + E2E 共 {count} 个用例通过", "全部通过")
    )
    doc_state = state("docstrings", "全部类/函数注释达标")
    ruff_state = state("ruff", "零告警")
    mypy_state = state("mypy", "零错误")
    cli_state = state("cli", "10 个 CLI 入口正常")

    return [
        ("V1  uv sync / 锁一致", *lock_state),
        ("V2  摄取 + SHA256 去重", "⏭", "需真实 Embedding API Key，人工执行 scripts/ingest.py"),
        ("V3  CLI 查询四段 + trace", "⏭", "需真实 Embedding API Key，人工执行 scripts/query.py -v"),
        ("V4  stdio stdout 纯净", *full_state),
        ("V5  tools/list 三工具", *full_state),
        ("V6  query 工具引用/图片", *full_state),
        ("V7  Dashboard 六页面", *full_state),
        ("V8  六阶段进度回调", *full_state),
        ("V9  Query Traces 字段", *full_state),
        ("V10 注释密度", *doc_state),
        ("V11 单元测试", *unit_state),
        ("V12 换配置零改码", *unit_state),
        ("+   真实 LLM 链路（-m llm）", *state("llm", "真实 LLM/Vision 用例通过", "未执行（加 --with-llm 开启）")),
        ("+   ruff（工具链）", *ruff_state),
        ("+   mypy（工具链）", *mypy_state),
        ("+   CLI 冒烟", *cli_state),
    ]


def _print_summary(results: list[StepResult], as_json: bool) -> None:
    """打印 V1–V12 清单与总体结论。

    Args:
        results: 全部步骤结果。
        as_json: True 时额外输出一段机器可读的 JSON。

    Returns:
        None。

    Raises:
        无。

    Note:
        JSON 输出放在最后并以 ``--- JSON ---`` 分隔，方便 CI 用 grep/sed 提取，
        同时不影响人读部分。
    """
    rows = _v_rows(results)
    width = max(len(name) for name, _, _ in rows)

    print()
    print("=" * 72)
    print("验收清单（离线可判定部分）")
    print("=" * 72)
    for name, icon, detail in rows:
        print(f"{icon}  {name.ljust(width)}  {detail}")

    failed = [result for result in results if not result.passed and not result.skipped]
    skipped = [result for result in results if result.skipped]
    print("-" * 72)
    if failed:
        print(f"结论：❌ 未通过（{len(failed)} 个步骤失败）")
    else:
        suffix = f"，{len(skipped)} 个步骤跳过" if skipped else ""
        print(f"结论：✅ 已执行的检查全部通过{suffix}")
    print("提示：V2/V3 需要真实密钥；配置 .env 后按 README 第 4 节手动执行即可。")
    print("=" * 72)

    if as_json:
        payload = {
            "passed": not failed,
            "steps": [
                {
                    "key": result.key,
                    "title": result.title,
                    "passed": result.passed,
                    "skipped": result.skipped,
                    "seconds": round(result.seconds, 2),
                    "detail": result.detail,
                }
                for result in results
            ],
            "checklist": [
                {"item": name, "status": icon, "detail": detail} for name, icon, detail in rows
            ],
        }
        print("\n--- JSON ---")
        print(json.dumps(payload, ensure_ascii=False, indent=2))


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；None 表示读取 ``sys.argv[1:]``。

    Returns:
        解析后的 Namespace（含 fast / no_quality / verbose / json 四个开关）。

    Raises:
        SystemExit: 参数非法时由 argparse 抛出（退出码 2）。

    Note:
        ``--fast`` 与 ``--no-quality`` 可组合：前者裁剪套件，后者跳过静态检查。
    """
    parser = argparse.ArgumentParser(
        description="一条命令跑完 Modular RAG MCP Server 的离线验收（V1–V12 可判定部分）"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="只跑依赖锁、静态检查、单元测试与注释审计（跳过集成/E2E 与 CLI 冒烟）",
    )
    parser.add_argument(
        "--no-quality",
        action="store_true",
        help="跳过 ruff 与 mypy（只关心行为/测试结果时使用）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="实时透传各子进程输出（默认只在失败时回显末尾若干行）",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="额外运行真实 LLM/Vision 用例（pytest -m llm）；无密钥时该步显示跳过",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="在结尾额外输出机器可读的 JSON 结果",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """脚本入口：执行验收序列并返回退出码。

    Args:
        argv: 参数列表；None 表示读取命令行。

    Returns:
        0 = 已执行检查全部通过；1 = 有步骤失败；2 = 环境错误（不在仓库根/缺 pytest）。

    Raises:
        无。所有可预期错误都翻译成返回值。

    Example:
        >>> main(["--fast", "--no-quality"])  # doctest: +SKIP
        0

    Note:
        main 不做任何 import 期的重依赖加载：所有检查都在子进程里跑，
        因此本脚本可以在缺少 chromadb/streamlit 的极简环境里给出可读的失败信息。
    """
    args = _parse_args(argv)

    # Step 1: 环境自检——不在仓库根就没有意义（所有相对路径都基于它）。
    if not (REPO_ROOT / "pyproject.toml").exists():
        print(f"[ERROR] 未找到 pyproject.toml，疑似不在仓库根：{REPO_ROOT}", file=sys.stderr)
        return 2
    if not (REPO_ROOT / "tests").exists():
        print(f"[ERROR] 未找到 tests/ 目录：{REPO_ROOT}", file=sys.stderr)
        return 2

    _print_header()
    started = time.monotonic()

    # Step 2: 逐步执行并即时打印进度——每步结束就能看到结果，不必等全套跑完。
    total = _planned_total(args)
    results = _run_all(
        args,
        on_step=lambda result, index: _print_progress(result, index, total),
    )

    _print_summary(results, args.json)
    print(f"总耗时：{time.monotonic() - started:.1f}s")

    failed = [result for result in results if not result.passed and not result.skipped]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
