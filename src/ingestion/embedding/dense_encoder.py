"""稠密向量编码器：把 Chunk 文本分批送进 Embedding 后端并做严格校验（Stage 5 前半）。

为什么存在这个模块
------------------
Embedding API 有单请求条数上限、按 token 计费、偶发超时；把"分批 + 校验"从
``BatchProcessor`` 里拆出来，是因为这两件事属于**编码器自身的职责**：
- 分批：避免一次请求塞进整篇文档导致 413/超时；
- 校验：Embedding 后端是外部黑盒，返回少一条、维度不一致都会让后续 Chroma 写入
  出现"向量与 chunk 错位"这种灾难性且难以定位的问题，必须在这里 fail-fast。

它在流水线中的位置
------------------
    List[Chunk] ──DenseEncoder.encode()──> List[List[float]]（与输入等长、同维）
                    ▲ 内部调用 src.libs.embedding 的任意实现（OpenAI/Azure/Ollama）

设计原则：
- **严格 fail-fast**：数量不符、维度不一致、空文本都抛错，绝不"尽力对齐"。
- **分批可控**：批大小来自配置（``ingestion.batch_size``），换后端只改配置。
- **可替换**：依赖 ``BaseEmbedding`` 抽象，测试用固定向量的假实现即可端到端验证。

注意事项：
- 返回值的元素顺序必须与输入 chunk 顺序严格一致——``BatchProcessor`` 直接按下标
  与 ``sparse_stats`` 对齐，顺序错一位就意味着"正文 A 配上向量 B"。
- 本模块不做批间重试：重试策略属于 Provider 的职责，在编码层重试会放大限流。
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.observability.logger import get_logger

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查期需要，避免运行期拖入 Provider
    from src.libs.embedding import BaseEmbedding

logger = get_logger(__name__)

# 默认批大小：与 Settings.ingestion.batch_size 的默认语义一致（100 条/请求）。
DEFAULT_BATCH_SIZE = 100

# 单条文本送 embedding 的最大字符数：bge-m3 上限 8192 token，中文约 1 字≈1 token，
# 4000 字符留足安全余量；超长文本截断后编码，避免整批 400 拖垮整个文件。
MAX_EMBED_CHARS = 4000


class DenseEncoder:
    """把一批 chunk 编码为稠密向量（带数量与维度校验）。

    Attributes:
        _embedding: 底层 Embedding 实现（任何 ``BaseEmbedding`` 子类）。
        _batch_size: 每批文本条数，必须为正整数。

    Example:
        >>> encoder = DenseEncoder(embedding, batch_size=100)  # doctest: +SKIP
        >>> vectors = encoder.encode(chunks, trace)  # doctest: +SKIP
        >>> len(vectors) == len(chunks)  # doctest: +SKIP
        True

    Note:
        维度以**第一条向量**为基准校验后续全部向量：Embedding 后端在混用模型/网关
        路由不一致时可能返回不同维度，这种错误必须在入库前暴露。
    """

    def __init__(self, embedding: BaseEmbedding, batch_size: int = DEFAULT_BATCH_SIZE) -> None:
        """保存 Embedding 实现与批大小。

        Args:
            embedding: 已构造的 Embedding 后端（依赖注入，便于测试替换）。
            batch_size: 每批条数，默认 100；必须为正整数。

        Returns:
            None。

        Raises:
            ValueError: ``batch_size`` 小于等于 0 时——0 会导致 ``range`` 步长为 0，
                Python 会直接报错，提前给出语义化信息更容易排查。
        """
        # Step 1: 批大小必须为正，否则分批循环无法推进。
        if batch_size <= 0:
            raise ValueError(f"DenseEncoder batch_size must be positive, got {batch_size}")

        # Step 2: 保存依赖；本类不关心具体 Provider。
        self._embedding: BaseEmbedding = embedding
        self._batch_size: int = batch_size

    def encode(
        self, chunks: list[Chunk], trace: TraceContext | None = None
    ) -> list[list[float]]:
        """按批编码全部 chunk。

        Args:
            chunks: 待编码块列表；不能为空，且每块正文不能为空白。
            trace: 可选链路追踪上下文，透传给 ``embedding.embed``。

        Returns:
            与 ``chunks`` 等长、顺序一致的稠密向量列表，所有向量维度相同。

        Raises:
            ValueError: ``chunks`` 为空，或任一 chunk 文本为空白（错误信息含下标与 id）。
            RuntimeError: 某批调用失败、批返回数量不符、总数量不符或维度不一致时。

        Note:
            错误信息里带 ``start-end`` 批区间与 chunk id：Embedding 的问题通常与
            具体文本（超长/非法字符）相关，没有定位信息就只能靠猜。
        """
        # Step 1: 空输入是上游逻辑错误，直接抛错（不能返回空向量让 Chroma 静默跳过）。
        if not chunks:
            raise ValueError("DenseEncoder.encode requires at least one chunk")

        # Step 2: 先整体校验空文本——把"第几个块、哪个 id"写进错误信息，便于修复上游。
        for index, chunk in enumerate(chunks):
            if not chunk.text or not chunk.text.strip():
                raise ValueError(
                    f"Chunk at index {index} (id={chunk.id!r}) has empty text; "
                    "cannot encode"
                )

        vectors: list[list[float]] = []
        total = len(chunks)

        # Step 3: 按 batch_size 顺序切片，逐批调用后端。
        for start in range(0, total, self._batch_size):
            end = min(start + self._batch_size, total)
            batch = chunks[start:end]

            # 单条文本过长（精修模型跑飞/表格异常）会超过 embedding 模型输入上限，
            # 导致整批 400。这里截断到安全长度再送编码；存库正文仍是完整版本。
            batch_texts: list[str] = []
            for chunk in batch:
                text = chunk.text
                if len(text) > MAX_EMBED_CHARS:
                    logger.warning(
                        "Chunk %s text too long for embedding (%d chars); truncating to %d",
                        chunk.id,
                        len(text),
                        MAX_EMBED_CHARS,
                    )
                    text = text[:MAX_EMBED_CHARS]
                batch_texts.append(text)

            # Step 4: 调用后端；瞬时错误（限流/网关 400）先重试，避免整份文件因一次抖动失败。
            attempts = 3
            last_error: BaseException | None = None
            for attempt in range(1, attempts + 1):
                try:
                    batch_vectors = self._embedding.embed(texts=batch_texts, trace=trace)
                    last_error = None
                    break
                except Exception as exc:  # noqa: BLE001 - 统一重试后包装
                    last_error = exc
                    if attempt < attempts:
                        # 退避 0.5s / 1.0s：给网关/限流一点恢复时间，且不打爆日志。
                        logger.warning(
                            "Embedding batch %d-%d failed (attempt %d/%d): %s; retrying",
                            start,
                            end,
                            attempt,
                            attempts,
                            exc,
                        )
                        time.sleep(0.5 * attempt)
            if last_error is not None:
                raise RuntimeError(
                    f"Failed to encode batch {start}-{end} after {attempts} attempts: {last_error}"
                ) from last_error

            # Step 5: 数量校验——少一条/多一条都会导致后续按索引对齐错位。
            if not isinstance(batch_vectors, list) or len(batch_vectors) != len(batch_texts):
                returned = len(batch_vectors) if isinstance(batch_vectors, list) else "non-list"
                raise RuntimeError(
                    f"Embedding batch {start}-{end} returned {returned} vectors "
                    f"for {len(batch_texts)} texts"
                )

            vectors.extend(batch_vectors)

        # Step 6: 总数校验——理论上由逐批校验保证，作为最终不变量的兜底。
        if len(vectors) != total:
            raise RuntimeError(
                f"DenseEncoder produced {len(vectors)} vectors for {total} chunks"
            )

        # Step 7: 维度校验——以第一条为基准，任何一条不同维都意味着后端路由不一致。
        first_dimension = len(vectors[0])
        for index, vector in enumerate(vectors):
            if not isinstance(vector, list) or len(vector) != first_dimension:
                raise RuntimeError(
                    f"Vector dimension mismatch at index {index}: expected "
                    f"{first_dimension}, got {len(vector) if isinstance(vector, list) else 'non-list'}"
                )

        # Step 8: 记录调试日志（批数 + 维度），便于对账 Embedding 厂商的计费条数。
        logger.debug(
            "DenseEncoder encoded %d chunks in %d batch(es), dimension=%d",
            total,
            (total + self._batch_size - 1) // self._batch_size,
            first_dimension,
        )
        return vectors
