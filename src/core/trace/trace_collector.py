"""Trace 落盘器：把 TraceContext 追加成 JSONL 一行。

为什么存在这个模块
------------------
Dashboard 与测试都只依赖 ``logs/traces.jsonl`` 这一个文件：一行一条 trace，
``json.loads`` 即可读。把"写文件"从 TraceContext 里拆出来，是为了让 trace 的产生
（纯内存、可在测试里自由构造）与持久化（涉及磁盘、可能失败）解耦。

它在流水线中的位置
------------------
    TraceContext.finish() ──> TraceCollector.collect(trace) ──> logs/traces.jsonl
                                                                    ▲
                                            Dashboard TraceService ──┘（只读）

设计原则：
- **绝不打断业务**：写 trace 失败（磁盘满、权限、路径被占）只记日志，不向上抛。
  可观测性是旁路，不能成为新的故障源。
- **自动收尾**：调用方忘了 ``finish()`` 也能得到完整的一行（总耗时会算到 collect 时刻）。
- **追加写**：JSONL 天然支持追加，不需要读-改-写，多进程（MCP Server + Dashboard）
  并发追加也不会互相破坏已有行。

注意事项：
- Windows 上并发追加同一文件时，可能出现极短时间的共享冲突；本模块用
  "打开-写入-关闭"的最短持有时长来降低概率，失败时由调用方兜底（仅日志）。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from src.core.settings import resolve_path
from src.core.trace.trace_context import TraceContext

logger = logging.getLogger("modular-rag.trace")


class TraceCollector:
    """把 TraceContext 追加写入 JSONL 文件。

    Attributes:
        _path: 解析后的 trace 文件绝对路径。

    Example:
        >>> collector = TraceCollector()  # doctest: +SKIP
        >>> trace = TraceContext(trace_type="query")  # doctest: +SKIP
        >>> collector.collect(trace)  # doctest: +SKIP

    Note:
        构造时会 ``mkdir(parents=True, exist_ok=True)``，因此首次运行无需手工建 logs/ 目录。
    """

    def __init__(self, traces_path: str | Path | None = None) -> None:
        """初始化并确保目标目录存在。

        Args:
            traces_path: trace 文件路径；None 表示 ``<repo>/logs/traces.jsonl``。
                相对路径经 :func:`resolve_path` 锚定到仓库根。

        Returns:
            None。

        Raises:
            OSError: 目录创建失败时（例如磁盘只读）。构造期失败是合理的：
                调用方可以在创建 collector 时决定降级。
        """
        # Step 1: 解析路径——相对路径必须锚定仓库根，保证任何 CWD 都写同一份文件。
        candidate = traces_path if traces_path is not None else "logs/traces.jsonl"
        # resolve_path 同时接受 str 与 Path，并对绝对路径原样规范化返回。
        self._path: Path = resolve_path(candidate)

        # Step 2: 确保父目录存在；append 模式不会自动建目录。
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        """trace 文件的绝对路径。

        Args:
            无（property 无参数）。

        Returns:
            解析后的 ``Path``。

        Raises:
            无。
        """
        return self._path

    def collect(self, trace: TraceContext) -> None:
        """把一条 trace 追加为 JSONL 的一行。

        Args:
            trace: 已填充（理想情况下已 finish）的 TraceContext。

        Returns:
            None。

        Raises:
            无。任何 ``OSError`` 都被吞掉并记 warning —— 写 trace 失败绝不能打断业务。

        Note:
            ``ensure_ascii=False`` 保证中文按原文写入，Dashboard 与 ``less``/编辑器都能直接读；
            序列化失败（如有不可 JSON 化的对象混进 metadata）同样只记日志。
        """
        # Step 1: 未结束的 trace 自动收尾，保证 total_elapsed_ms 有意义。
        if trace.finished_at is None:
            trace.finish()

        # Step 2: 序列化为单行 JSON（不缩进：一行一 trace 是 JSONL 的硬约束）。
        try:
            line = json.dumps(trace.to_dict(), ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            # metadata 里混进了不可序列化对象（如 Path / dataclass）时降级为 str 兜底。
            logger.warning("Failed to serialize trace %s: %s", trace.trace_id, exc)
            return

        # Step 3: 追加写并立即释放文件句柄——Windows 上缩短共享冲突窗口。
        try:
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError as exc:
            # 旁路失败只告警：查询/摄取的主流程不应因为 trace 写不进去而报错。
            logger.warning("Failed to write trace to %s: %s", self._path, exc)
