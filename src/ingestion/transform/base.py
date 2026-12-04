"""Transform 层统一契约：三件套（Refine / Enrich / Caption）的共同基类。

为什么存在这个模块
------------------
Stage 4 由三个可独立演进的处理步骤串成：规则/LLM 清洗、元数据增强、图片打标。
它们共享两条硬约束——**输出与输入等长且保序**（否则 Stage 5 的向量与 chunk 会错位）、
**单个 chunk 失败不得中断其他 chunk**（否则一张坏图或一次 LLM 超时就能毁掉整篇文档）。
把契约固化成抽象基类，任何新 Transform 只要实现 ``transform`` 就自动获得调用方的信任。

它在流水线中的位置
------------------
    List[Chunk] ──ChunkRefiner──> List[Chunk] ──MetadataEnricher──> List[Chunk]
                ──ImageCaptioner──> List[Chunk] ──> BatchProcessor

设计原则：
- **契约优先**：只约束"等长保序 + 单块隔离"，不约束实现内部是串行还是并行。
- **零依赖**：本文件只依赖标准库，避免基类把 LangChain/LLM SDK 拖进所有子模块。

注意事项：
- 子类必须在**任何**分支都返回与输入等长的列表；测试常用
  ``len(out) == len(in) and [c.id for c in out] == [c.id for c in inp]`` 断言。
- 本基类不提供并行工具函数：Refiner 用 5 线程、Captioner 用 3 线程，参数不同，
  强行抽公共实现反而会让"为什么是这个数"失去上下文。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.core.settings import Settings
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk


class BaseTransform(ABC):
    """所有 chunk 级 Transform 的抽象基类。

    Attributes:
        _settings: 全量配置，子类从中读取自己的子段（如 ``ingestion.chunk_refiner``）。

    Example:
        >>> class NoOpTransform(BaseTransform):
        ...     def transform(self, chunks, trace=None):
        ...         return chunks
        >>> NoOpTransform(settings).transform([chunk]) is not None  # doctest: +SKIP
        True

    Note:
        基类只保存 settings；不预构造 LLM/缓存等重资源，那些必须由子类按需懒加载，
        否则 import 流水线就会触发网络/文件副作用。
    """

    def __init__(self, settings: Settings) -> None:
        """保存配置，供子类按需读取自己的配置段。

        Args:
            settings: 全量配置对象（frozen，可安全跨线程共享）。

        Returns:
            None。

        Raises:
            无。配置缺失由子类在读取自己的子段时判定。
        """
        # 只做引用保存：Transform 不拥有配置，配置的合法性问题由 Settings 层负责。
        self._settings: Settings = settings

    @abstractmethod
    def transform(
        self, chunks: list[Chunk], trace: TraceContext | None = None
    ) -> list[Chunk]:
        """对一批 chunk 做本步骤的处理。

        Args:
            chunks: 输入块列表，顺序即文档顺序。
            trace: 可选链路追踪上下文；子类在阶段边界写 ``record_stage``。

        Returns:
            与输入**等长且保序**的新列表（或原列表）；元素 id 必须与输入一一对应。

        Raises:
            ValueError: 输入不合法（如空列表的处理策略由子类决定）时。
                单个 chunk 的处理异常**不得**向上抛——子类必须在内部兜底。

        Note:
            实现方通常返回新的 Chunk 对象（Refiner/Enricher），
            而 ImageCaptioner 有意就地改写 ``chunk.text``（见 9.4.3 的说明）。
        """
        raise NotImplementedError
