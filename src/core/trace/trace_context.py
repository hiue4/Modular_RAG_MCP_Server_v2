"""请求级 trace 上下文：一次查询 / 一次摄取的全部阶段记录。

为什么存在这个模块
------------------
本项目的可观测性走"显式调用、零外部依赖"路线：不用装饰器魔法，也不接 LangSmith /
LangFuse，而是在业务代码的阶段边界显式调用 ``trace.record_stage()``。这样做的理由：

- **零外部依赖**：trace 只是内存里的一个 dict 列表，不需要额外服务即可工作。
- **零魔法**：哪一段耗时被记下来、``data`` 里有什么字段，读代码即可确定，便于测试断言。
- **可降级**：trace 写盘失败不影响业务（见 TraceCollector）。

它在流水线中的位置
------------------
    MCP 工具 / Pipeline.run 创建 TraceContext
        → 各阶段调用 record_stage(阶段名, data, elapsed_ms)
        → finish() → TraceCollector.collect() → logs/traces.jsonl
        → Dashboard TraceService 读取渲染

设计原则：
- 调用方负责计时：``elapsed_ms`` 由调用方用 ``time.monotonic()`` 差值计算后传入，
  本类不自己包计时器——业务代码常常需要在一个阶段里包住"取数 + 加工"，只有调用方
  知道边界在哪。
- 只追加不改写：``stages`` 是追加型列表，同一阶段可多次记录（如多次 LLM 重试），
  读取时 ``get_stage_data`` 采用 last-write-wins。
- 内部时钟不外泄：monotonic 计时字段全部 ``repr=False``，序列化时也不出现在 JSON 里。

注意事项：
- ``metadata`` 是自由字典：query 链路放 query/top_k/collection/source/final_results，
  ingestion 链路放 source_path/collection/source。Dashboard 直接读这些键。
- 时间戳统一 ISO-8601 UTC（``datetime.now(timezone.utc).isoformat()``），避免时区歧义。
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


def _utc_now_iso() -> str:
    """返回当前 UTC 时间的 ISO-8601 字符串。

    Args:
        无。

    Returns:
        形如 ``"2026-12-04T07:02:08.123456+00:00"`` 的字符串。

    Raises:
        无。

    Note:
        全项目时间戳格式统一在此产生，Dashboard 才能安全地按字符串排序比较。
    """
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TraceContext:
    """一条链路（查询或摄取）的追踪上下文。

    Attributes:
        trace_type: 链路类型，``"query"`` 或 ``"ingestion"``；Dashboard 按它分页。
        trace_id: 全局唯一 ID，默认 uuid4 字符串。
        started_at: 创建时刻（UTC ISO-8601）。
        finished_at: ``finish()`` 被调用时的时刻；未结束为 None。
        stages: 有序阶段记录列表，每项形如
            ``{"stage": str, "timestamp": ISO, "elapsed_ms": float, "data": dict}``。
        metadata: 任意附加键值（查询词、top_k、collection、final_results……）。

    Example:
        >>> trace = TraceContext(trace_type="query")
        >>> trace.record_stage("query_processing", {"method": "query_processor", "keywords": ["rag"]})
        >>> trace.finish()
        >>> trace.to_dict()["trace_type"]
        'query'

    Note:
        ``_start_mono`` / ``_finish_mono`` / ``_stage_timings`` 用 monotonic 时钟，
        不受系统时间调整影响；它们不参与序列化，仅用于 ``elapsed_ms()`` 计算。
    """

    trace_type: Literal["query", "ingestion"] = "query"
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    started_at: str = field(default_factory=_utc_now_iso)
    finished_at: str | None = None
    stages: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # --- 内部计时状态：monotonic 时钟，不参与 repr / 序列化 -------------------
    _start_mono: float = field(default_factory=time.monotonic, repr=False)
    _finish_mono: float | None = field(default=None, repr=False)
    _stage_timings: dict[str, float] = field(default_factory=dict, repr=False)

    def record_stage(
        self,
        stage_name: str,
        data: dict[str, Any],
        elapsed_ms: float | None = None,
    ) -> None:
        """追加一条阶段记录。

        Args:
            stage_name: 阶段名，约定枚举见规格 6.3（如 ``dense_retrieval`` / ``split``）。
            data: 该阶段的负载。**必须**含 ``method`` 字段标识具体实现，
                Dashboard 依赖它做动态渲染（换组件后页面自动适配）。
            elapsed_ms: 该阶段耗时（毫秒）。由调用方用 ``time.monotonic()`` 差值计算；
                None 表示调用方不关心计时（例如纯信息性阶段）。

        Returns:
            None。

        Raises:
            无。``data`` 刻意不做 schema 校验：不同阶段的字段差异很大，强校验会逼着
            调用方写大量样板；字段契约由规格 6.3 的表格与测试保证。

        Note:
            同一 stage_name 可以出现多次（重试、多批次），``get_stage_data`` 取最近一条。
        """
        # Step 1: 组装阶段条目——时间戳在入口处取，尽量贴近阶段结束时刻。
        entry: dict[str, Any] = {
            "stage": stage_name,
            "timestamp": _utc_now_iso(),
            "data": dict(data) if isinstance(data, dict) else {"value": data},
        }

        # Step 2: 调用方给了耗时才写入，并把该阶段的"最近一次耗时"登记到内部表。
        if elapsed_ms is not None:
            rounded = round(float(elapsed_ms), 2)
            entry["elapsed_ms"] = rounded
            self._stage_timings[stage_name] = rounded

        # Step 3: 追加到有序阶段列表（不排序、不去重：阶段顺序即执行顺序）。
        self.stages.append(entry)

    def finish(self) -> None:
        """标记 trace 结束，记录结束时刻与 monotonic 时间点。

        Args:
            无。

        Returns:
            None。

        Raises:
            无。

        Note:
            重复调用是安全的：以最后一次调用为准（``TraceCollector.collect`` 也会在
            未结束时自动 finish，所以这里的重复只是覆盖）。
        """
        # monotonic 只用于算总耗时；ISO 时间戳用于给人看与 Dashboard 排序。
        self._finish_mono = time.monotonic()
        self.finished_at = _utc_now_iso()

    def elapsed_ms(self, stage_name: str | None = None) -> float:
        """返回阶段耗时或整条 trace 的总耗时。

        Args:
            stage_name: 指定阶段名则返回该阶段耗时；None 表示整条 trace 总耗时。

        Returns:
            毫秒数（float）。总耗时在未 ``finish()`` 时算到当前时刻。

        Raises:
            KeyError: 传入的 stage_name 从未以 ``elapsed_ms`` 记录过时。

        Note:
            阶段耗时是调用方传入的"该阶段自身的墙钟耗时"，不是相邻阶段的时间差；
            因此不要把它们的和当成总耗时（并发阶段会重叠）。
        """
        # 分支一：查阶段耗时——未登记直接 KeyError，避免静默返回 0 掩盖埋点遗漏。
        if stage_name is not None:
            return self._stage_timings[stage_name]

        # 分支二：总耗时——已 finish 用固定终点，否则算到此刻。
        end = self._finish_mono if self._finish_mono is not None else time.monotonic()
        return (end - self._start_mono) * 1000.0

    def to_dict(self) -> dict[str, Any]:
        """序列化为可 JSON 化的 dict（JSONL 一行的内容）。

        Args:
            无。

        Returns:
            ``{"trace_id", "trace_type", "started_at", "finished_at",
            "total_elapsed_ms", "stages", "metadata"}``；``stages`` / ``metadata``
            为拷贝，调用方修改不会回写本对象。

        Raises:
            无。

        Note:
            这里刻意不输出内部 monotonic 字段：它们跨进程无意义，且会让 JSONL 里
            出现难以解释的大数字。
        """
        return {
            "trace_id": self.trace_id,
            "trace_type": self.trace_type,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            # 总耗时保留两位小数，Dashboard 直接展示，无需再格式化。
            "total_elapsed_ms": round(self.elapsed_ms(), 2),
            "stages": [dict(stage) for stage in self.stages],
            "metadata": dict(self.metadata),
        }

    def get_stage_data(self, stage_name: str) -> dict[str, Any] | None:
        """取某个阶段最近一次的 ``data`` 负载。

        Args:
            stage_name: 阶段名。

        Returns:
            该阶段的 ``data`` dict；从未记录过该阶段时返回 None。

        Raises:
            无。

        Note:
            倒序查找（last-write-wins）：多批次 / 重试场景下，调用方通常关心最后一次
            的实际结果；Dashboard 的"阶段详情"也遵循同一语义。
        """
        # 倒序遍历：命中第一条即最近一条，避免为"最后一次"付出额外排序成本。
        for stage in reversed(self.stages):
            if stage.get("stage") == stage_name:
                data = stage.get("data")
                return data if isinstance(data, dict) else {"value": data}
        return None
