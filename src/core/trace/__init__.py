"""Trace 子包：请求级追踪上下文与 JSONL 落盘器。

对外只暴露两个类：

- :class:`~src.core.trace.trace_context.TraceContext`：内存中的阶段记录容器。
- :class:`~src.core.trace.trace_collector.TraceCollector`：把上下文追加成 JSONL 一行。

设计原则：
- 子包导入不产生副作用（不建文件、不配置日志），调用方按需实例化。
- 两个类之间是**单向**依赖：collector 依赖 context，反之不成立。
"""

from src.core.trace.trace_collector import TraceCollector
from src.core.trace.trace_context import TraceContext

__all__ = ["TraceContext", "TraceCollector"]
