"""Trace 读取服务：把 ``logs/traces.jsonl`` 解析成页面可直接消费的 dict 列表。

为什么存在这个模块
------------------
可观测性的源头是 :class:`src.core.trace.trace_context.TraceContext` 落盘的 JSONL，
一行一条 trace。Dashboard 的四个追踪类页面（Overview / Ingestion Traces /
Query Traces / Data Browser）都需要"按类型取最近的 trace""按 id 取单条""把 stages
展开成耗时列表"这三类读取动作。如果每个页面各写一遍读文件与排序逻辑，坏行处理、
时间倒序、limit 截断的语义必然分叉。本服务把这份读取契约收敛成唯一实现。

它在流水线中的位置
------------------
    TraceCollector.collect() ──追加──> logs/traces.jsonl
                                          │
                                          └──TraceService.list_traces()/get_trace()──> Streamlit 页面

设计原则：
- **只读**：本服务绝不写 trace 文件，也不会因为文件不存在而创建空文件。
- **容错**：坏行（JSON 解析失败、根节点不是对象）静默跳过，只记 debug 日志；文件缺失
  返回空列表——Dashboard 的首要目标是"任何时候都能打开"。
- **语义稳定**：``list_traces`` 永远按 ``started_at`` 字符串倒序（ISO-8601 可直接比较），
  保证"最新在前"与 limit 截断的组合在所有页面一致。
- **零导入成本**：模块级只依赖标准库与 settings，不触发 Chroma / Streamlit 等重依赖。

注意事项：
- ``started_at`` 缺失的 trace 被当作空串参与排序，因此会沉到列表末尾而不是报错。
- JSONL 文件可能被并发追加（MCP Server 与 Dashboard 同时运行），逐行读取 + 坏行跳过
  天然容忍"最后一行只写了一半"的瞬时状态。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.core.settings import resolve_path
from src.observability.logger import get_logger

# 与业务模块共用命名空间，方便通过 "modular-rag.dashboard" 统一调级。
logger = get_logger("modular-rag.dashboard.trace_service")

# 缺省 trace 路径：与 TraceCollector 的缺省值保持一致（规格 6.2 / 11.2）。
_DEFAULT_TRACES_PATH = "logs/traces.jsonl"


class TraceService:
    """只读 trace 服务（JSONL 文件门面）。

    职责：
        把一行一条的 trace JSONL 解析成 dict 列表，并提供按类型过滤、按 id 查找、
        按阶段展开耗时三类读取能力。

    设计原则：
        - 每次调用都重新读文件：Dashboard 与 MCP Server 是不同进程，缓存会看到过期数据；
          JSONL 体量小（一次查询一行），重读成本远低于"页面刷新却看不到新 trace"的代价。
        - 坏数据静默跳过：一条损坏的行不应该让整页白屏。

    Attributes:
        _traces_path: 解析后的绝对路径；文件可以不存在。

    Example:
        >>> service = TraceService("logs/traces.jsonl")
        >>> traces = service.list_traces(trace_type="query", limit=10)
        >>> [item["trace_id"] for item in traces]  # 最新在前
        [...]

    Note:
        ``get_stage_timings`` 的返回结构专供 ``st.bar_chart`` 与 ``st.dataframe`` 消费，
        键名固定为 ``stage_name`` / ``elapsed_ms`` / ``data``。
    """

    def __init__(self, traces_path: str | Path | None = None) -> None:
        """初始化服务并确定 trace 文件路径。

        Args:
            traces_path: 自定义 trace 文件路径；None 表示 ``logs/traces.jsonl``。
                相对路径会经 :func:`resolve_path` 锚定到仓库根。

        Returns:
            None。

        Raises:
            无。路径非法（如含 NUL 字符）时会在后续读取阶段以空结果降级。
        """
        # 缺省路径与 TraceCollector 对齐；显式传入时同样走 resolve_path，保证 CWD 无关。
        target = _DEFAULT_TRACES_PATH if traces_path is None else traces_path
        self._traces_path: Path = resolve_path(target)

    @property
    def traces_path(self) -> Path:
        """返回 trace 文件的绝对路径（只读属性）。

        Args:
            无。

        Returns:
            解析后的 ``Path``；文件不存在也照常返回。

        Raises:
            无。
        """
        # 属性本身不做 I/O，调用方（测试）常需要据此临时写入文件。
        return self._traces_path

    def _load_all(self) -> list[dict[str, Any]]:
        """读取并解析 trace 文件中的所有合法行。

        Args:
            无。

        Returns:
            trace dict 列表，保持文件中的原始顺序；文件不存在或全部坏行时返回 ``[]``。

        Raises:
            无。所有 I/O 与 JSON 异常都在内部降级为 debug 日志。

        Note:
            这是本服务唯一的文件读取点：``list_traces`` / ``get_trace`` 都复用它，
            避免出现两套"坏行怎么算"的不同语义。
        """
        # Step 1: 文件不存在是正常状态（新仓库、尚未跑过任何链路），直接返回空列表。
        if not self._traces_path.exists():
            return []

        records: list[dict[str, Any]] = []
        try:
            # Step 2: 逐行读取；errors="replace" 让偶发的非 UTF-8 字节不会中断整页。
            with self._traces_path.open("r", encoding="utf-8", errors="replace") as handle:
                for line_no, raw_line in enumerate(handle, start=1):
                    line = raw_line.strip()
                    # Step 3: 空行（文件末尾常见）不是坏数据，直接跳过且不记日志。
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except (json.JSONDecodeError, TypeError) as exc:
                        # Step 4: 坏行静默跳过——并发追加时最后一行可能只写了一半。
                        logger.debug("Skip malformed trace line %s: %s", line_no, exc)
                        continue
                    # Step 5: 顶层必须是 dict（一行一 trace 的契约），其余形态视为坏行。
                    if not isinstance(payload, dict):
                        logger.debug("Skip non-object trace line %s", line_no)
                        continue
                    records.append(payload)
        except OSError as exc:
            # Step 6: 权限/磁盘错误等也降级为空列表；Dashboard 不应因读日志失败而崩溃。
            logger.debug("Failed to read trace file %s: %s", self._traces_path, exc)
            return []
        return records

    def list_traces(
        self, trace_type: str | None = None, limit: int | None = 100
    ) -> list[dict[str, Any]]:
        """列出 trace，按开始时间倒序（最新在前）。

        Args:
            trace_type: 只保留该类型（``"query"`` / ``"ingestion"``）；None 表示不过滤。
            limit: 返回条数上限；None 表示不截断，0 返回空列表。

        Returns:
            trace dict 列表，``started_at`` 倒序；每条即 JSONL 原始对象。

        Raises:
            无。

        Note:
            排序用字符串比较而非 ``datetime.fromisoformat``：TraceContext 统一写 UTC
            ISO-8601，字典序与时间序一致；也避免个别历史坏时间戳让排序整体失败。
        """
        # Step 1: 全量解析（坏行已在 _load_all 内跳过）。
        records = self._load_all()

        # Step 2: 按 trace_type 过滤；缺字段的 trace 在指定类型时自然被排除。
        if trace_type is not None:
            records = [item for item in records if item.get("trace_type") == trace_type]

        # Step 3: started_at 倒序；缺失时间戳用空串兜底，稳定沉底。
        records.sort(key=lambda item: str(item.get("started_at") or ""), reverse=True)

        # Step 4: 截断。limit=None 表示调用方要全量（Overview 统计场景）。
        if limit is None:
            return records
        if limit <= 0:
            return []
        return records[:limit]

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        """按 trace_id 查找单条 trace。

        Args:
            trace_id: :class:`TraceContext` 生成的 uuid 字符串。

        Returns:
            命中的 trace dict；未命中返回 None。

        Raises:
            无。

        Note:
            线性查找（规格 11.2 明确要求）：trace 文件体量小，且这样无需维护索引缓存。
        """
        # Step 1: 复用 _load_all，保持坏行与文件缺失语义一致。
        for record in self._load_all():
            # Step 2: 统一 str 比较，避免调用方误传数字 id 时类型不匹配。
            if str(record.get("trace_id")) == str(trace_id):
                return record
        return None

    def get_stage_timings(self, trace: dict[str, Any]) -> list[dict[str, Any]]:
        """把一条 trace 的 stages 展开成耗时列表（保持记录顺序）。

        Args:
            trace: 单条 trace dict（来自本服务的其它方法）。

        Returns:
            列表，每项 ``{"stage_name": str, "elapsed_ms": float, "data": dict}``：
            ``data`` 若不是 dict 则置 ``{}``（页面据此安全取键）。

        Raises:
            无。``trace`` 不是 dict 或 ``stages`` 非列表时返回 ``[]``。

        Note:
            同一阶段名出现多次（重试/多批次）时**全部保留**——瀑布图需要看到每一次，
            与 TraceContext.get_stage_data 的 last-write-wins 语义刻意不同。
        """
        # Step 1: 非 dict 或 stages 形态不对时直接降级，页面不需要额外判空。
        if not isinstance(trace, dict):
            return []
        stages = trace.get("stages")
        if not isinstance(stages, list):
            return []

        timings: list[dict[str, Any]] = []
        # Step 2: 按记录顺序逐条提取，不排序、不去重（执行顺序本身就是信息）。
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            raw_data = stage.get("data")
            # Step 3: elapsed_ms 可能缺失（纯信息性阶段），统一补 0.0 方便页面算总和。
            try:
                elapsed = float(stage.get("elapsed_ms") or 0.0)
            except (TypeError, ValueError):
                elapsed = 0.0
            timings.append(
                {
                    "stage_name": str(stage.get("stage") or "unknown"),
                    "elapsed_ms": round(elapsed, 2),
                    # Step 4: data 只接受 dict；其它形态（None/str）一律置空，避免页面 .get 崩。
                    "data": raw_data if isinstance(raw_data, dict) else {},
                }
            )
        return timings
