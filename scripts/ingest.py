"""CLI 摄取入口：把一个 PDF 或一个目录下的全部 PDF 灌进四存储。

为什么存在这个模块
------------------
MCP Server 面向的是"查询侧"，而数据进入系统的唯一入口是 ``IngestionPipeline``（9.1/9.2）。
如果没有本脚本，用户就必须写一段临时 Python 才能摄取文档，也就没有"安装即用"的体验。
本脚本是流水线的**最薄外壳**：只负责参数解析、文件发现、逐文件调度与结果汇总，所有
业务逻辑（去重 / 解析 / 切分 / 清洗 / 编码 / 写库）都留在流水线里，保证 CLI 与 Dashboard
的 Ingestion Manager 走同一条代码路径。

设计原则：
- **薄壳**：不在这里做任何解析或写库，``IngestionPipeline`` 是唯一事实来源。
- **可继续**：单个文件失败只记为失败结果并继续处理后续文件——批量摄取不能因为一个坏
  PDF 而整体中止（规格 9.8 的硬性要求）。
- **可观测**：每个文件单独一条 ``TraceContext(trace_type="ingestion")``，落地到
  ``logs/traces.jsonl``，Dashboard 的 Ingestion Traces 页面据此逐阶段回放。
- **退出码即结论**：0 全部成功 / 1 部分失败 / 2 全部失败或配置、路径错误，便于 CI 与脚本
  用 ``&&`` 串联。

注意事项：
- ``--dry-run`` 仍然会加载配置（配置错误优先于"要处理哪些文件"暴露），只是不构造流水线、
  不写任何存储。
- 去重判定读 ``result.stages["integrity"]["skipped"]``（流水线 Stage 1 的产物），不要
  自己比对文件哈希——那样会绕过 ``ingestion_history`` 的既有记录。
- 本脚本会在 Windows 把 stdout/stderr 重包为 UTF-8；否则中文路径在 GBK 控制台上会直接
  抛 ``UnicodeEncodeError``，让"摄取成功"看起来像失败。
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

# ---------------------------------------------------------------------------
# 仓库根：scripts/ingest.py 的上一级即仓库根。
# 必须在 import src.* 之前插入 sys.path——否则从任意 CWD 直接
# `python scripts/ingest.py ...` 都会 ModuleNotFoundError: No module named 'src'。
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Windows 控制台默认 GBK：中文文件名 / 中文错误信息 print 会抛 UnicodeEncodeError。
# errors="replace" 是最后一道保险——极端字符宁可显示成 '?'，也不该让摄取结果丢在输出上。
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.core.llm_guard import reset as reset_llm_guard  # noqa: E402
from src.core.network import (  # noqa: E402
    DISABLE_PROXY_ENV,
    disable_proxy_for_process,
    proxy_policy_summary,
)
from src.core.settings import (  # noqa: E402  （必须在 sys.path 修好之后导入）
    Settings,
    SettingsError,
    load_settings,
    resolve_path,
)
from src.core.trace.trace_collector import TraceCollector  # noqa: E402
from src.core.trace.trace_context import TraceContext  # noqa: E402
from src.ingestion.pipeline import IngestionPipeline, PipelineResult  # noqa: E402
from src.observability.logger import configure_cli_logging, get_logger  # noqa: E402
from src.observability.usage import (  # noqa: E402
    flush_usage,
    reset_usage,
    usage_totals,
)

# 缺省集合名与 9.8 的规格一致；与 query.py 使用同一个常量值，保证"摄取到哪、查到哪"。
DEFAULT_COLLECTION = "default"

# 只接受 PDF：Loader 层目前只有 PdfLoader，把其它后缀放进来会在 Stage 2 才失败，太晚。
DEFAULT_EXTENSIONS: tuple[str, ...] = (".pdf",)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；None 表示取 ``sys.argv[1:]``（便于测试注入）。

    Returns:
        含 ``path`` / ``collection`` / ``force`` / ``config`` / ``verbose`` / ``dry_run``
        六个属性的 Namespace。``path`` 是用户原始输入（尚未 resolve）。

    Raises:
        SystemExit: ``--help`` 或参数非法时由 argparse 抛出（退出码 2，符合 CLI 惯例）。

    Note:
        ``--path`` 必填：没有输入路径就没有任何可做的事，让 argparse 直接拒绝比在业务里
        再判一次空更清晰。
    """
    parser = argparse.ArgumentParser(
        prog="ingest.py",
        description="把 PDF 文件/目录摄取进向量库、BM25 索引与图片库。",
    )
    # 输入路径：文件或目录都接受，目录会被递归扫描（见 discover_files）。
    parser.add_argument(
        "--path",
        "-p",
        required=True,
        help="待摄取的 PDF 文件或目录（目录会递归扫描子目录）。",
    )
    # 集合名决定 Chroma collection、BM25 目录与图片目录三处落点，必须由用户显式掌控。
    parser.add_argument(
        "--collection",
        "-c",
        default=DEFAULT_COLLECTION,
        help=f"目标 collection 名（默认 {DEFAULT_COLLECTION}）。",
    )
    # 强制重新摄取：跳过去重记录，用于"文件同名替换但内容需要重算"的场景。
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="忽略去重记录，强制重新摄取（会重新解析并重新调用 Embedding API）。",
    )
    # 备选配置文件：便于在同一仓库里切换不同 provider 的配置做对比。
    parser.add_argument(
        "--config",
        default=None,
        help="配置文件路径（默认 <repo>/config/settings.yaml）。",
    )
    # 打开全局 DEBUG 日志：排查 Stage 级失败时才能看到工厂选了哪个 provider。
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="输出 DEBUG 级日志（写 stderr）。",
    )
    # 只演练不落库：先确认"会处理哪些文件"，再决定是否真的花 API 配额。
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印将要处理的文件，不构造流水线、不写任何存储。",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="仅本进程直连：忽略 HTTP(S)_PROXY 环境变量（不影响机器上其它应用）",
    )
    return parser.parse_args(argv)


def discover_files(
    path: Path,
    extensions: Sequence[str] | None = None,
) -> list[Path]:
    """发现待摄取的 PDF 文件列表（文件直接返回，目录递归扫描）。

    Args:
        path: 已解析为绝对路径的文件或目录。
        extensions: 目标后缀列表，缺省 ``[".pdf"]``；大小写不敏感。

    Returns:
        按路径排序、已去重的 ``Path`` 列表。目录为空时返回 ``[]``（不是错误）。
        传入单个文件且后缀命中时返回 ``[path]``。

    Raises:
        FileNotFoundError: ``path`` 不存在时。
        ValueError: 传入单个文件但后缀不在 ``extensions`` 中时。

    Note:
        目录扫描对每个后缀**同时**做小写与大写两次 ``rglob``：``Path.rglob`` 的模式匹配
        在 POSIX 上大小写敏感，只写 ``"*.pdf"`` 会漏掉 ``REPORT.PDF``；而 Windows 上虽然
        文件系统不区分大小写，两次命中的是同一批文件，因此必须用 ``set`` 去重后再排序，
        否则同一个文件会被摄取两次（第二次会被去重跳过，但白算一次哈希）。
    """
    # Step 1: 归一化后缀（补前导点 + 转小写），让调用方可以传 "pdf" 这种简写。
    normalized: tuple[str, ...] = tuple(
        (ext if ext.startswith(".") else f".{ext}").lower()
        for ext in (extensions or DEFAULT_EXTENSIONS)
    )

    # Step 2: 单文件分支——后缀不对属于用户输入错误，必须显式报错而不是静默返回空。
    if path.is_file():
        if path.suffix.lower() not in normalized:
            raise ValueError(
                f"Unsupported file type '{path.suffix or '<none>'}': {path}. "
                f"Supported extensions: {', '.join(normalized)}"
            )
        return [path]

    # Step 3: 路径不存在时区分"打错路径"与"空目录"——前者必须失败（退出码 2）。
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    # Step 4: 目录分支——每个后缀各扫两次（原样 + 全大写），set 去重后排序。
    found: set[Path] = set()
    for ext in normalized:
        found.update(path.rglob(f"*{ext}"))
        found.update(path.rglob(f"*{ext.upper()}"))

    # Step 5: 只保留真实文件（rglob 也可能命中与后缀同名的目录），并排序保证输出稳定。
    return sorted(item for item in found if item.is_file())


def _make_failed_result(file_path: Path, exc: BaseException) -> PipelineResult:
    """把一次意外异常包装成失败的 ``PipelineResult``。

    Args:
        file_path: 出问题的源文件路径。
        exc: 捕获到的异常对象（消息会写进 ``error`` 字段）。

    Returns:
        ``success=False`` 且 ``error`` 为异常文本的 ``PipelineResult``；``stages`` 为空
        dict（异常可能发生在任何阶段之前，无法伪造阶段摘要）。

    Raises:
        无。本函数只是异常到结果的转换，不重新抛错。

    Note:
        流水线内部已经把所有可预期异常转成了失败结果，因此走到这里的只可能是"流水线自身
        的 bug / 环境级异常（如磁盘满）"。CLI 仍然只记录并继续——批量摄取的可用性优先于
        单文件的完整性，用户可以从失败列表里逐个重跑。
    """
    # Step 1: 只保留异常类型与消息，避免把 40 行 traceback 塞进汇总输出。
    message = f"{type(exc).__name__}: {exc}"

    # Step 2: stages 保持空 dict（PipelineResult 会把 None 归一为 {}，这里显式给更清楚）。
    return PipelineResult(success=False, file_path=str(file_path), error=message, stages={})


def _is_skipped(result: PipelineResult) -> bool:
    """判断一次摄取结果是否属于"被去重跳过"。

    Args:
        result: 流水线返回的结果。

    Returns:
        True 表示 Stage 1 命中 ``should_skip``（``stages["integrity"]["skipped"] is True``）。

    Raises:
        无。``stages`` 结构异常时按 False 处理（宁可当成正常成功，也不要误报为跳过）。

    Note:
        这是 9.8 明确规定的判定方式：跳过信息由流水线写入 Stage 1 摘要，而不是由 CLI 自己
        重新算哈希——CLI 重算会绕过 ``ingestion_history``（例如 force 场景下二者结论不同）。
    """
    # Step 1: 逐层安全取值：stages / integrity 都可能是 None 或非 dict（外部伪造的结果）。
    stages = result.stages if isinstance(result.stages, dict) else {}
    integrity = stages.get("integrity")

    # Step 2: 只有显式 True 才算跳过；缺失或 False 都视作"真的处理过"。
    return isinstance(integrity, dict) and integrity.get("skipped") is True


def print_summary(results: list[PipelineResult], elapsed_ms: float) -> None:
    """打印批量摄取的汇总结果。

    Args:
        results: 每个文件一条的 ``PipelineResult`` 列表（顺序与处理顺序一致）。
        elapsed_ms: 整批处理的墙钟耗时（毫秒）。

    Returns:
        None（只写 stdout）。

    Raises:
        无。所有统计字段都做了缺省值兜底，脏数据不会让汇总本身失败。

    Note:
        失败文件在这里逐条列出错误原因：用户跑完一批之后最需要的就是"哪几个文件、为什么"
        这两条信息，把它们埋在 DEBUG 日志里等于没有输出。
    """
    # Step 1: 三类计数——成功（真正处理）/ 跳过（去重命中）/ 失败。
    total = len(results)
    skipped = [item for item in results if item.success and _is_skipped(item)]
    succeeded = [item for item in results if item.success and not _is_skipped(item)]
    failed = [item for item in results if not item.success]

    # Step 2: chunk / image 总数只统计真正处理成功的项（跳过项的计数一定是 0）。
    chunk_total = sum(int(item.chunk_count or 0) for item in succeeded)
    image_total = sum(int(item.image_count or 0) for item in succeeded)

    # Step 3: 汇总头——先给结论（成功/跳过/失败各几个），再看明细。
    print("")
    print("=" * 64)
    print(
        f"摄取完成：共 {total} 个文件 | 成功 {len(succeeded)} | "
        f"跳过 {len(skipped)} | 失败 {len(failed)}"
    )
    print(f"累计写入 chunk {chunk_total} 条、图片 {image_total} 张；耗时 {elapsed_ms:.1f} ms")
    print("=" * 64)

    # Step 4: 失败明细逐条打印——这是用户唯一需要"采取动作"的部分。
    for item in failed:
        print(f"  [FAIL] {item.file_path}: {item.error or 'unknown error'}")
    if not failed:
        print("  [OK] 没有失败文件。")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主流程：配置 → 发现文件 → 逐文件摄取 → 汇总。

    Args:
        argv: 参数列表；None 表示取 ``sys.argv[1:]``。

    Returns:
        进程退出码：``0`` 全部成功（含 0 个文件与 dry-run）；``1`` 部分失败（至少一个文件
        成功）；``2`` 全部失败，或配置/路径/流水线构造失败。

    Raises:
        无。预期失败都被翻译成 stderr 提示 + 退出码；trace 落盘失败也只 warning，
        因为可观测性是旁路，不能成为摄取的失败原因。

    Note:
        配置加载放在文件发现之前：配置文件写错时应当立刻报错，而不是先扫一遍目录再失败。
        这也是 9.8 规定的顺序（配置 → 发现 → dry-run → 构造流水线 → 逐文件）。
    """
    args = _parse_args(argv)

    # Step 0: 网络策略——--no-proxy 只影响本进程（环境变量是进程私有的），
    # 机器上的代理/浏览器完全不受影响。
    if args.no_proxy:
        os.environ[DISABLE_PROXY_ENV] = "1"
    disable_proxy_for_process()

    # Step 1: 日志——控制台（stderr）+ 按日期落盘（logs/YYYY-MM-DD/ingest.log）。
    # 落盘的是"运行档案"：事后可以直接回看每个文件走到哪个阶段、耗时多少。
    level = "DEBUG" if args.verbose else "INFO"
    log_path = configure_cli_logging("ingest", level=level)
    log = get_logger("modular-rag.cli.ingest", level)
    print(f"[INFO] 运行日志：{log_path}")
    log.info("network | %s", proxy_policy_summary())
    log.info(
        "session start | collection=%s | force=%s | dry_run=%s | path=%s",
        args.collection,
        args.force,
        args.dry_run,
        args.path,
    )

    # Step 2: 加载配置。SettingsError 覆盖"文件缺失 / YAML 语法错 / 字段非法"三类问题。
    try:
        settings: Settings = load_settings(args.config)
    except (SettingsError, OSError) as exc:
        print(f"[ERROR] 配置加载失败：{exc}", file=sys.stderr)
        log.error("config load failed: %s", exc)
        return 2

    # Step 3: 解析输入路径。相对路径锚定仓库根（规格 2.4），保证从任意 CWD 运行一致。
    target = resolve_path(args.path)

    # Step 4: 发现文件。路径不存在 / 单文件后缀不对都属于"用户输入错误" → 退出码 2。
    try:
        files = discover_files(target)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        log.error("discover files failed: %s", exc)
        return 2

    # Step 5: 目录里没有 PDF 是合法输入（例如刚建好的空目录），打印提示后正常退出 0。
    if not files:
        print(f"[INFO] 未发现任何 PDF 文件：{target}")
        return 0

    # Step 6: dry-run 提前返回——只展示将要处理的文件，不构造流水线（不建目录、不连库）。
    if args.dry_run:
        print(f"[DRY-RUN] 将摄取 {len(files)} 个文件到 collection '{args.collection}'：")
        for index, file_path in enumerate(files, 1):
            print(f"  {index:>3}. {file_path}")
        return 0

    # Step 7: 构造流水线。构造期会建目录 / 连 Chroma / 懒加载组件，失败说明环境不可用 → 2。
    try:
        pipeline = IngestionPipeline(settings, collection=args.collection, force=args.force)
    except Exception as exc:  # noqa: BLE001 - 构造失败一律转成可操作的 CLI 错误
        print(f"[ERROR] 摄取流水线初始化失败：{exc}", file=sys.stderr)
        log.error("pipeline init failed: %s", exc)
        return 2

    # Step 8: trace 收集器构造一次即可复用；它写盘失败只 warning，因此允许降级为 None。
    collector: TraceCollector | None
    try:
        collector = TraceCollector()
    except OSError as exc:  # pragma: no cover - 磁盘/权限问题
        log.warning("无法初始化 TraceCollector，本次不落 trace：%s", exc)
        collector = None

    results: list[PipelineResult] = []
    started = time.perf_counter()
    try:
        # Step 9: 逐文件处理。每个文件独立 trace，Dashboard 才能按文件回放阶段耗时。
        for index, file_path in enumerate(files, 1):
            # 文件之间的分隔线：多文件批量跑时，日志里能一眼看出新文件从哪里开始。
            if index > 1:
                print("-" * 60)
                log.info("%s", "-" * 60)
            print(f"\n[{index}/{len(files)}] {file_path}")
            log.info(
                "file start | %d/%d | %s",
                index,
                len(files),
                file_path,
            )
            trace = TraceContext(trace_type="ingestion")
            # source_path 是 Dashboard 与 trace 断言的必备字段（见 TraceContext 注意事项）。
            trace.metadata["source_path"] = str(file_path)
            trace.metadata["collection"] = args.collection
            trace.metadata["source"] = "cli"

            result: PipelineResult
            try:
                # 每个文件开始时清空用量累加器与 LLM 熔断器：
                # 上一个文件余额不足不应影响下一个文件的首次尝试。
                reset_usage()
                reset_llm_guard()
                result = pipeline.run(str(file_path), trace=trace)
            except Exception as exc:  # noqa: BLE001 - 单文件意外异常不得中断整批
                log.exception("Unhandled error while ingesting %s", file_path)
                result = _make_failed_result(file_path, exc)

            # Step 10: trace 落盘放在 run 之后：即使 run 抛异常，trace 里也留下了上下文。
            if collector is not None:
                collector.collect(trace)

            # Step 10b: 把本文件的真实 token 用量追加到按日期的 usage.jsonl。
            usage_path = flush_usage(
                f"logs/{time.strftime('%Y-%m-%d')}/usage.jsonl",
                source_path=str(file_path),
                collection=args.collection,
                extra={"success": result.success},
            )
            if usage_path is not None:
                log.info("usage | %s | %s", file_path.name, usage_totals())

            # Step 11: 按结果分类打印一行状态，让用户能在滚动输出里立刻看到结论。
            if not result.success:
                print(f"  [FAIL] {result.error or 'unknown error'}")
                log.error(
                    "file failed | %d/%d | %s | %s",
                    index,
                    len(files),
                    file_path.name,
                    result.error,
                )
            elif _is_skipped(result):
                print("  [SKIP] 该文件已摄取过（内容哈希命中），如需强制重跑请加 --force")
                log.info("file skipped | %d/%d | %s", index, len(files), file_path.name)
            else:
                print(f"  [OK] chunks={result.chunk_count} images={result.image_count}")
                log.info(
                    "file done | %d/%d | %s | chunks=%d | images=%d",
                    index,
                    len(files),
                    file_path.name,
                    result.chunk_count,
                    result.image_count,
                )

            results.append(result)
    finally:
        # Step 12: 释放流水线资源。close() 内部已吞掉异常，不会掩盖上面的真实错误。
        pipeline.close()

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print_summary(results, elapsed_ms)
    log.info(
        "session done | files=%d | ok=%d | skipped=%d | failed=%d | %.1fs | log=%s",
        len(results),
        sum(1 for item in results if item.success and not _is_skipped(item)),
        sum(1 for item in results if item.success and _is_skipped(item)),
        sum(1 for item in results if not item.success),
        elapsed_ms / 1000.0,
        log_path,
    )

    # Step 13: 退出码决策——全成功 0；有成功也有失败 1；全军覆没 2（规格 9.8）。
    failed_count = sum(1 for item in results if not item.success)
    if failed_count == 0:
        return 0
    succeeded_count = sum(1 for item in results if item.success)
    return 1 if succeeded_count > 0 else 2


if __name__ == "__main__":
    # 用 SystemExit 携带退出码，让 shell / CI 能直接判定本批摄取是否可用。
    raise SystemExit(main())
