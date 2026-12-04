"""批处理器：把一批 chunk 同时跑出稠密向量与稀疏词频（Stage 5 总入口）。

为什么存在这个模块
------------------
Stage 5 需要两份对齐的输出：``dense_vectors[i]`` 与 ``sparse_stats[i]`` 必须属于
同一个 chunk。如果 pipeline 分别调用两个编码器，很容易在异常/过滤路径上把两份列表
弄错位。本模块把"分批 → 批内先 dense 后 sparse → 失败隔离 → 动态 trace"收在一处，
让 pipeline 只面对一个入口和一个结果对象。

它在流水线中的位置
------------------
    List[Chunk] ──BatchProcessor.process()──> BatchResult(dense_vectors, sparse_stats, ...)
                                    │
                                    ├─ DenseEncoder.encode（可能调用远程 Embedding）
                                    └─ SparseEncoder.encode（纯本地 CPU）

设计原则：
- **批内严格串行、先 dense 后 sparse（有意为之）**：dense 通常是远程调用，sparse 是本地
  CPU 计算；并发跑两者只会让错误归因变模糊（到底哪一步失败？），且 GIL 下本地分词
  并不会真正与网络等待重叠。批与批之间也不并发：Embedding 厂商的限流通常按并发算，
  串行批处理让吞吐可预测。
- **失败隔离**：一批失败只计 ``failed_chunks`` 并继续下一批，不让单个坏块毁掉整篇文档。
- **动态 stage 名**：``batch_0`` / ``batch_0_error`` / ``batch_processing``，
  Dashboard 可以按批展示耗时而不必事先知道批数。

注意事项：
- 失败批不会产出占位向量，因此 ``len(dense_vectors)`` 可能小于 ``len(chunks)``。
  这是有意暴露的信号：pipeline 的 ``VectorUpserter.upsert`` 会因长度不一致显式失败，
  而不是把"张冠李戴"的向量写进 Chroma。已成功批次的数据仍会落库（upsert 幂等），
  重跑时补齐即可。
- ``BatchResult.batch_count`` 是**尝试的批数**（含失败批），不是成功批数。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.ingestion.embedding.dense_encoder import DenseEncoder
from src.ingestion.embedding.sparse_encoder import SparseEncoder
from src.observability.logger import get_logger

logger = get_logger(__name__)

# 默认批大小，与 ingestion.batch_size 的默认语义对齐。
DEFAULT_BATCH_SIZE = 100


@dataclass
class BatchResult:
    """一次批处理的完整结果。

    Attributes:
        dense_vectors: 成功批次的稠密向量，顺序与成功 chunk 一致。
        sparse_stats: 成功批次的稀疏词频统计，与 ``dense_vectors`` 按索引对齐。
        batch_count: 尝试处理的批数（含失败批）。
        total_time: 总耗时（秒），含所有批与失败等待。
        successful_chunks: 成功编码的 chunk 数。
        failed_chunks: 失败批涉及的 chunk 数。

    Example:
        >>> result = BatchResult(dense_vectors=[[0.1]], sparse_stats=[{}], batch_count=1,
        ...                      total_time=0.01, successful_chunks=1, failed_chunks=0)
        >>> result.successful_chunks + result.failed_chunks
        1

    Note:
        ``dense_vectors`` / ``sparse_stats`` 的长度都等于 ``successful_chunks``；
        它们**不**与输入 ``chunks`` 等长（失败批被整体丢弃）。
    """

    dense_vectors: list[list[float]] = field(default_factory=list)
    sparse_stats: list[dict[str, Any]] = field(default_factory=list)
    batch_count: int = 0
    total_time: float = 0.0
    successful_chunks: int = 0
    failed_chunks: int = 0

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict（供日志/测试断言）。

        Args:
            无。

        Returns:
            六个字段的浅拷贝 dict；向量列表原样引用（不做深拷贝以避免大对象开销）。

        Raises:
            无。
        """
        # 手工组装而非 asdict：向量可能有上千维，深拷贝没有收益。
        return {
            "dense_vectors": self.dense_vectors,
            "sparse_stats": self.sparse_stats,
            "batch_count": self.batch_count,
            "total_time": self.total_time,
            "successful_chunks": self.successful_chunks,
            "failed_chunks": self.failed_chunks,
        }


class BatchProcessor:
    """分批执行稠密 + 稀疏编码，并输出对齐的结果对象。

    Attributes:
        _dense_encoder: 稠密编码器。
        _sparse_encoder: 稀疏编码器。
        _batch_size: 每批 chunk 数，必须为正整数。

    Example:
        >>> processor = BatchProcessor(dense_encoder, sparse_encoder, batch_size=100)
        >>> result = processor.process(chunks, trace)  # doctest: +SKIP
        >>> len(result.dense_vectors) == len(result.sparse_stats)  # doctest: +SKIP
        True

    Note:
        trace 里 ``batch_i`` 的 ``chunks_processed`` 是**该批成功**的条数：
        失败批记 0，Dashboard 据此区分"慢批"与"失败批"。
    """

    def __init__(
        self,
        dense_encoder: DenseEncoder,
        sparse_encoder: SparseEncoder,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        """保存两个编码器与批大小。

        Args:
            dense_encoder: 稠密编码器实例。
            sparse_encoder: 稀疏编码器实例。
            batch_size: 每批 chunk 数，默认 100；必须为正整数。

        Returns:
            None。

        Raises:
            ValueError: ``batch_size`` 小于等于 0 时。
        """
        # Step 1: 批大小必须为正，否则分批无法推进。
        if batch_size <= 0:
            raise ValueError(f"BatchProcessor batch_size must be positive, got {batch_size}")

        # Step 2: 依赖注入——两个编码器都可在测试中替换为假实现。
        self._dense_encoder: DenseEncoder = dense_encoder
        self._sparse_encoder: SparseEncoder = sparse_encoder
        self._batch_size: int = batch_size

    def process(
        self, chunks: list[Chunk], trace: TraceContext | None = None
    ) -> BatchResult:
        """分批编码全部 chunk。

        Args:
            chunks: 待编码块列表；不能为空。
            trace: 可选链路追踪上下文；写 ``batch_i`` / ``batch_i_error`` /
                ``batch_processing`` 三类动态阶段。

        Returns:
            ``BatchResult``：成功批次的向量与稀疏统计按索引对齐。

        Raises:
            ValueError: ``chunks`` 为空列表时——空输入说明上游断链，不应静默成功。

        Note:
            批内顺序固定为 dense → sparse：先做最可能失败、最耗时的远程调用，
            失败时立刻进入错误分支，省掉本批无意义的本地分词开销。
        """
        # Step 1: 空输入直接失败（与 DenseEncoder 的校验保持一致，错误信息更靠前）。
        if not chunks:
            raise ValueError("BatchProcessor.process requires at least one chunk")

        # Step 2: 按 batch_size 切批（最后一批可能不足 batch_size）。
        batches = self._create_batches(chunks)

        # Step 3: 初始化累计器；总体计时用于 trace 与日志。
        started = time.monotonic()
        dense_vectors: list[list[float]] = []
        sparse_stats: list[dict[str, Any]] = []
        successful_chunks = 0
        failed_chunks = 0

        # Step 4: 逐批串行处理——不在批间并发（见模块 docstring 的限流理由）。
        logger.info(
            "BatchProcessor: encoding %d chunk(s) in %d batch(es), batch_size=%d",
            len(chunks),
            len(batches),
            self._batch_size,
        )
        for batch_index, batch in enumerate(batches):
            batch_started = time.monotonic()
            processed = 0
            logger.info(
                "BatchProcessor batch %d/%d start | chunks=%d",
                batch_index + 1,
                len(batches),
                len(batch),
            )

            try:
                # Step 4a: 先稠密后稀疏，两者都成功才把结果并入总表。
                batch_dense = self._dense_encoder.encode(batch, trace=trace)
                batch_sparse = self._sparse_encoder.encode(batch, trace=trace)
                dense_vectors.extend(batch_dense)
                sparse_stats.extend(batch_sparse)
                successful_chunks += len(batch)
                processed = len(batch)
            except Exception as exc:  # noqa: BLE001 - 整批失败继续下一批
                # Step 4b: 整批计失败；不产出占位数据（见模块注意事项）。
                failed_chunks += len(batch)
                logger.error(
                    "BatchProcessor batch %d failed (%d chunks): %s",
                    batch_index,
                    len(batch),
                    exc,
                )
                if trace is not None:
                    trace.record_stage(
                        f"batch_{batch_index}_error",
                        {"error": str(exc), "batch_size": len(batch)},
                    )

            # Step 4c: 无论成败都记录本批耗时，Dashboard 才能画出"哪一批慢/失败"。
            duration = time.monotonic() - batch_started
            logger.info(
                "BatchProcessor batch %d/%d done | chunks=%d | %.2fs",
                batch_index + 1,
                len(batches),
                processed,
                duration,
            )
            if trace is not None:
                trace.record_stage(
                    f"batch_{batch_index}",
                    {
                        "batch_size": len(batch),
                        "duration_seconds": round(duration, 4),
                        "chunks_processed": processed,
                    },
                )

        # Step 5: 汇总耗时与计数。
        total_time = time.monotonic() - started
        result = BatchResult(
            dense_vectors=dense_vectors,
            sparse_stats=sparse_stats,
            batch_count=len(batches),
            total_time=total_time,
            successful_chunks=successful_chunks,
            failed_chunks=failed_chunks,
        )

        # Step 6: 写总计埋点——字段名与规格 9.5.3 一致。
        if trace is not None:
            trace.record_stage(
                "batch_processing",
                {
                    "total_chunks": len(chunks),
                    "batch_count": result.batch_count,
                    "batch_size": self._batch_size,
                    "successful_chunks": successful_chunks,
                    "failed_chunks": failed_chunks,
                    "total_time_seconds": round(total_time, 4),
                },
            )

        # Step 7: 汇总日志（成功/失败条数便于快速判断是否需要重跑）。
        logger.info(
            "BatchProcessor done: batches=%d success=%d failed=%d elapsed=%.2fs",
            result.batch_count,
            successful_chunks,
            failed_chunks,
            total_time,
        )
        return result

    def _create_batches(self, chunks: list[Chunk]) -> list[list[Chunk]]:
        """按 batch_size 把 chunk 列表切成连续批次。

        Args:
            chunks: 待切分的块列表。

        Returns:
            批列表；每批长度不超过 ``batch_size``，按输入顺序连续切片。

        Raises:
            无。空输入返回空列表。

        Note:
            用切片而不是 itertools.islice：切片返回新列表，后续编码器若原地修改
            元素也不会影响原 ``chunks`` 的列表结构。
        """
        # Step 1: range 步长为 batch_size，末尾自动截断。
        return [
            chunks[start : start + self._batch_size]
            for start in range(0, len(chunks), self._batch_size)
        ]
