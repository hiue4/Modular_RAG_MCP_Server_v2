"""Ingestion 流水线编排：一次 ``run()`` = 六阶段串行 + 全程 trace + 三重幂等。

为什么存在这个模块
------------------
摄取不是"调一个函数把 PDF 塞进数据库"，而是六个职责完全不同的步骤：文件级去重、
PDF 解析（含图片落盘）、切分、三件套 Transform、双路编码、四存储写入。每一步都有
自己的失败模式与降级策略（LLM 失败→规则、Vision 失败→跳过、图片失败→纯文本）。
本模块是唯一知道"顺序、依赖、失败后如何处理"的地方，也是 trace 埋点与进度回调的
唯一产生点；各子组件保持纯粹、可独立测试。

它在流水线中的位置
------------------
    CLI（scripts/ingest.py）/ Dashboard（ingestion_manager）
        └─> IngestionPipeline.run(file, trace, on_progress)
              integrity → load → split → transform → embed → upsert

设计原则：
- **三重幂等**：文件 SHA256 前置去重（``should_skip``）+ 确定性 chunk ID +
  Chroma upsert 语义；同一文件重复摄取不产生重复数据。
- **失败可重试**：任何阶段异常都 ``mark_failed``（不写 success），返回失败结果而不是
  向上抛——调用方（CLI 批处理、Streamlit 回调）需要继续处理下一个文件。
- **踏脚石式进度**：``on_progress(stage, current, total=6)`` 在**每个阶段开始时**触发，
  UI 的进度条因此能覆盖"阶段内耗时"而不是"阶段完成后才跳一格"。
- **观测旁路**：trace 记录失败不影响业务；回调异常同样被吞掉并记日志。

注意事项：
- **ID 对齐不变量（Stage 6）**：BM25 的 ``chunk_id`` 必须被覆写为 Chroma 的
  ``vector_id``，否则 SparseRetriever 命中后无法 ``get_by_ids`` 回查正文。
  顺序必须是"先 upsert 拿到 vector_ids → 覆写 sparse_stats → 再 add_documents"。
- Stage 1 命中跳过时**不写任何 trace**（规格 9.2）：跳过是零成本路径，
  如果记一条空 trace，Dashboard 会把它误判为"摄取成功但内容为空"。
- ``PipelineResult.stages`` 是**结果摘要**（供 CLI 判断 skip），不是 trace；
  完整阶段数据在 ``TraceContext`` 里，由调用方 collect。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.settings import Settings, load_settings, resolve_path
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk, Document
from src.ingestion.chunking import DocumentChunker
from src.ingestion.embedding import BatchProcessor, DenseEncoder, SparseEncoder
from src.ingestion.storage import BM25Indexer, ImageStorage, VectorUpserter
from src.ingestion.transform import (
    ChunkRefiner,
    Contextualizer,
    ImageCaptioner,
    MetadataEnricher,
)
from src.libs.embedding import EmbeddingFactory
from src.libs.loader import PdfLoader, SQLiteIntegrityChecker
from src.observability.logger import get_logger

logger = get_logger(__name__)

# 六阶段总数（on_progress 的 total 参数固定为它）。
TOTAL_STAGES = 6

# 进度回调签名：stage 名、当前阶段序号（1 基）、总阶段数。
ProgressCallback = Callable[[str, int, int], None]

# 默认批大小：与 IngestionSettings.batch_size 的默认语义保持一致。
DEFAULT_BATCH_SIZE = 100


@dataclass
class PipelineResult:
    """一次摄取运行的结果摘要。

    Attributes:
        success: 是否成功（Stage 1 跳过也算成功）。
        file_path: 源文件路径字符串。
        doc_id: 文件 SHA256 全量（64 hex）；Stage 1 之前失败时为 None。
        chunk_count: 最终写入的 chunk 数。
        image_count: 成功登记进 ImageStorage 的图片数。
        vector_ids: Chroma 主键列表；None 归一为 []。
        error: 失败原因；成功时为 None。
        stages: 阶段摘要 ``{stage: {...}}``；Stage 1 跳过时为
            ``{"integrity": {"skipped": True, "reason": "already_processed"}}``。
        vector_ids_count: 仅出现在 ``to_dict()`` 输出中的派生字段（数量而非列表）。

    Example:
        >>> result = PipelineResult(success=True, file_path="a.pdf", doc_id="a" * 64)
        >>> result.to_dict()["vector_ids_count"]
        0

    Note:
        ``doc_id`` 是**文件哈希全量**（与 ``Document.id`` 的 ``doc_<hash16>`` 不同）：
        前者用于去重与删除，后者用于 chunk ID 命名与引用展示。
    """

    success: bool
    file_path: str = ""
    doc_id: str | None = None
    chunk_count: int = 0
    image_count: int = 0
    vector_ids: list[str] | None = None
    error: str | None = None
    stages: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """把可选集合字段归一为空容器（规格 9.1：None→[] / None→{}）。

        Args:
            无。

        Returns:
            None。

        Raises:
            无。

        Note:
            归一放在构造期而不是 ``to_dict``，是为了让所有读取方（CLI/Dashboard/测试）
            都不必再写 ``result.vector_ids or []``。
        """
        # Step 1: vector_ids 归一为列表。
        if self.vector_ids is None:
            self.vector_ids = []

        # Step 2: stages 归一为 dict。
        if self.stages is None:
            self.stages = {}

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict（``vector_ids`` 输出为 ``vector_ids_count``）。

        Args:
            无。

        Returns:
            含 ``success`` / ``file_path`` / ``doc_id`` / ``chunk_count`` /
            ``image_count`` / ``vector_ids_count`` / ``error`` / ``stages`` 的 dict。

        Raises:
            无。

        Note:
            ``vector_ids`` 可能很长（每 chunk 一个 24 字符 ID），CLI 汇总与 Dashboard
            展示只需要数量，因此对外只暴露计数；完整 ID 列表保留在对象上供程序使用。
        """
        # Step 1: 组装输出；stages 直接引用（调用方通常只读）。
        return {
            "success": self.success,
            "file_path": self.file_path,
            "doc_id": self.doc_id,
            "chunk_count": self.chunk_count,
            "image_count": self.image_count,
            "vector_ids_count": len(self.vector_ids or []),
            "error": self.error,
            "stages": self.stages,
        }


class IngestionPipeline:
    """六阶段摄取流水线：按规格 9.1 装配 12 个组件，按 9.2 串行执行。

    Attributes:
        integrity_checker: SQLite 文件完整性/去重检查器。
        loader: PDF 解析器（MarkItDown + 图片提取）。
        chunker: 文档分块器。
        chunk_refiner: 规则/LLM 清洗器。
        metadata_enricher: 规则/LLM 元数据增强器。
        image_captioner: Vision 图片打标器（不可用时 no-op）。
        dense_encoder: 稠密向量编码器。
        sparse_encoder: BM25 词频编码器。
        batch_processor: 双路批处理器。
        vector_upserter: 向量库写入器。
        bm25_indexer: BM25 倒排索引器。
        image_storage: 图片索引（SQLite）存储。

    Example:
        >>> pipeline = IngestionPipeline(settings, collection="papers")
        >>> result = pipeline.run("documents/demo.pdf")  # doctest: +SKIP
        >>> result.success  # doctest: +SKIP
        True

    Note:
        ``close()`` 只关闭 ``image_storage``：Chroma client 由工厂层按路径共享缓存，
        BM25 是纯文件写入，SQLiteIntegrityChecker 使用短连接，均无需在此关闭。
        这样 MCP Server 里"一个长生命周期 pipeline + 多次 run"不会互相踢掉连接。
    """

    def __init__(
        self,
        settings: Settings | None,
        collection: str = "default",
        force: bool = False,
    ) -> None:
        """按依赖顺序构造 12 个组件并存为实例属性。

        Args:
            settings: 全量配置；None 表示从默认 ``config/settings.yaml`` 加载。
            collection: 目标 collection 名（影响向量库、BM25 目录、图片目录）。
            force: True 时跳过文件级去重，强制重新摄取。

        Returns:
            None。

        Raises:
            SettingsError: ``settings`` 为 None 且配置文件缺失/非法时。
            ValueError: ``settings.ingestion`` 缺失（没有切分/批处理参数）时。
            RuntimeError: 任一组件构造失败时（如 Chroma 目录不可写、PdfLoader 缺依赖）。

        Note:
            构造顺序即 9.1 表格顺序：先基础设施（目录/数据库/解析器），再算法组件，
            最后存储写入器。这个顺序保证依赖都已就绪（如 BatchProcessor 依赖两个编码器）。
        """
        # Step 1: 配置解析——允许传 None 以走默认配置文件（依赖注入规范的兜底路径）。
        self._settings: Settings = settings if settings is not None else load_settings()

        # Step 2: ingestion 段是切分与批处理参数的唯一来源，缺失则无法继续。
        ingestion = self._settings.ingestion
        if ingestion is None:
            raise ValueError("IngestionPipeline requires settings.ingestion configuration")

        # Step 3: 保存运行参数（force 决定 Stage 1 是否跳过去重查询）。
        self._collection: str = collection
        self._force: bool = force
        batch_size = int(ingestion.batch_size or DEFAULT_BATCH_SIZE)

        # Step 4（组件 1）: 文件完整性检查器——去重表的唯一入口。
        self.integrity_checker = SQLiteIntegrityChecker(
            db_path=resolve_path("data/db/ingestion_history.db")
        )

        # Step 5（组件 2）: PDF 解析器；图片目录按 collection 隔离，避免同名文件互踩。
        self.loader = PdfLoader(
            extract_images=True,
            image_storage_dir=resolve_path(f"data/images/{collection}"),
        )

        # Step 6（组件 3）: 分块器（内部自建 Splitter）。
        self.chunker = DocumentChunker(self._settings)

        # Step 7（组件 4-6）: Transform 三件套——各自懒加载 LLM，构造期不联网。
        self.chunk_refiner = ChunkRefiner(self._settings)
        self.metadata_enricher = MetadataEnricher(self._settings)
        self.image_captioner = ImageCaptioner(self._settings)

        # Step 7b（组件 6b）: 上下文感知前缀；配置缺失时 enabled=False，等价于不启用。
        self.contextualizer = Contextualizer(self._settings)

        # Step 8（组件 7-9）: 编码三件套；DenseEncoder 需要已构造的 Embedding 后端。
        self.dense_encoder = DenseEncoder(
            EmbeddingFactory.create(self._settings), batch_size=batch_size
        )
        self.sparse_encoder = SparseEncoder()
        self.batch_processor = BatchProcessor(
            self.dense_encoder, self.sparse_encoder, batch_size
        )

        # Step 9（组件 10）: 向量写入器（内部创建向量库实例）。
        self.vector_upserter = VectorUpserter(self._settings, collection_name=collection)

        # Step 10（组件 11）: BM25 索引器，索引文件位于 collection 专属目录。
        self.bm25_indexer = BM25Indexer(
            index_dir=resolve_path(f"data/db/bm25/{collection}")
        )

        # Step 11（组件 12）: 图片索引；所有 collection 共用同一个 SQLite 库。
        self.image_storage = ImageStorage(
            db_path=resolve_path("data/db/image_index.db"),
            images_root=resolve_path("data/images"),
        )

        # Step 12: 构造完成日志（INFO 级别便于 CLI 确认 collection/force）。
        logger.debug(
            "IngestionPipeline initialized: collection=%s force=%s batch_size=%d",
            collection,
            force,
            batch_size,
        )

    def close(self) -> None:
        """释放流水线持有的资源（仅关闭 ``image_storage``）。

        Args:
            无。

        Returns:
            None。

        Raises:
            无。关闭失败只记日志——进程退出路径不应因清理失败而报错。
        """
        # Step 1: 只关 image_storage（见类 docstring 的说明）。
        try:
            self.image_storage.close()
        except Exception as exc:  # noqa: BLE001 - 清理阶段不抛错
            logger.warning("Failed to close ImageStorage: %s", exc)

    def run(
        self,
        file_path: str | Path,
        trace: TraceContext | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> PipelineResult:
        """执行六阶段摄取。

        Args:
            file_path: 待摄取的 PDF 路径；相对路径经 ``resolve_path`` 锚定仓库根
                （与 Loader 的路径规则一致），建议直接传绝对路径。
            trace: 可选链路追踪上下文；成功链路会依次记录
                ``load`` / ``split`` / ``transform`` / ``embed`` / ``upsert`` 五个阶段。
            on_progress: 可选进度回调 ``(stage, current, total)``，在每个阶段**开始时**调用：
                integrity(1)→load(2)→split(3)→transform(4)→embed(5)→upsert(6)。

        Returns:
            ``PipelineResult``：成功时含 chunk/图片/向量计数；失败时 ``success=False``
            且 ``error`` 为异常信息；Stage 1 命中跳过时 ``stages["integrity"]["skipped"]``
            为 True。

        Raises:
            无。所有阶段异常都在内部转换失败结果，保证调用方（CLI/Dashboard）可以继续。

        Note:
            失败不写 success 记录，因此同一个文件可以直接重试；已成功批次的数据
            （Chroma upsert 幂等、BM25 原子写）不会造成重复。
        """
        # Step 1: 统一解析为绝对路径——哈希、加载器与图片路径必须指向同一个文件；
        # 相对路径按 resolve_path 锚定仓库根，与 Loader 的路径规则保持一致。
        path = resolve_path(file_path)
        run_started = time.monotonic()
        file_name = path.name
        logger.info(
            "[%s] START | collection=%s | force=%s",
            file_name,
            self._collection,
            self._force,
        )
        stages: dict[str, Any] = {}
        file_hash: str | None = None
        document: Document | None = None
        chunks: list[Chunk] = []
        dense_vectors: list[list[float]] = []
        sparse_stats: list[dict[str, Any]] = []
        vector_ids: list[str] = []
        registered_images: list[dict[str, Any]] = []
        current_stage = "integrity"

        try:
            # ------------------------------------------------------------------
            # Stage 1 — integrity：文件级去重（零成本增量更新的根基）
            # ------------------------------------------------------------------
            self._notify_progress(on_progress, "integrity", 1)
            file_hash = self.integrity_checker.compute_sha256(str(path))

            # 命中 success 且非 force → 直接返回，不解析、不编码、不写 trace。
            if not self._force and self.integrity_checker.should_skip(file_hash):
                logger.info("Skipping already-processed file: %s", path)
                return PipelineResult(
                    success=True,
                    file_path=str(path),
                    doc_id=file_hash,
                    stages={
                        "integrity": {"skipped": True, "reason": "already_processed"}
                    },
                )

            # 文件大小只用于摘要展示；stat 失败不影响摄取（哈希已成功说明可读）。
            file_size: int | None = None
            try:
                file_size = path.stat().st_size
            except OSError:
                file_size = None
            stages["integrity"] = {
                "file_hash": file_hash,
                "skipped": False,
                "file_size": file_size,
            }
            logger.info(
                "[%s] integrity ok | hash=%s | size=%s KB",
                file_name,
                (file_hash or "")[:16],
                f"{file_size / 1024:.0f}" if file_size else "?",
            )

            # ------------------------------------------------------------------
            # Stage 2 — load：解析 PDF（MarkItDown + 图片落盘）
            # ------------------------------------------------------------------
            current_stage = "load"
            self._notify_progress(on_progress, "load", 2)
            load_started = time.monotonic()
            document = self.loader.load(str(path))
            load_elapsed = self._elapsed_ms(load_started)

            document_images = document.metadata.get("images") or []
            stages["load"] = {
                "doc_id": document.id,
                "text_length": len(document.text),
                "image_count": len(document_images),
            }
            if trace is not None:
                trace.record_stage(
                    "load",
                    {
                        "method": "markitdown",
                        "doc_id": document.id,
                        "text_length": len(document.text),
                        "image_count": len(document_images),
                        # 规格要求 text_preview 为全文（Dashboard 用只读滚动区展示）。
                        "text_preview": document.text,
                        "images": [
                            {"id": image.get("id"), "page": image.get("page")}
                            for image in document_images
                            if isinstance(image, dict)
                        ],
                    },
                    elapsed_ms=load_elapsed,
                )
            logger.info(
                "[%s] load done | text=%d chars | images=%d | %.1fs",
                file_name,
                len(document.text),
                len(document_images),
                load_elapsed / 1000.0,
            )

            # ------------------------------------------------------------------
            # Stage 3 — split：切分为 Chunk
            # ------------------------------------------------------------------
            current_stage = "split"
            self._notify_progress(on_progress, "split", 3)
            split_started = time.monotonic()
            chunks = self.chunker.split_document(document)
            split_elapsed = self._elapsed_ms(split_started)

            # 平均块长用整除（规格 9.2 明确 avg_chunk_size 为整除结果）。
            avg_chunk_size = (
                sum(len(chunk.text) for chunk in chunks) // len(chunks) if chunks else 0
            )
            stages["split"] = {"chunk_count": len(chunks), "avg_chunk_size": avg_chunk_size}
            if trace is not None:
                trace.record_stage(
                    "split",
                    {
                        "method": self.chunker.splitter_name,
                        "chunk_count": len(chunks),
                        "avg_chunk_size": avg_chunk_size,
                        "chunks": [
                            {
                                "chunk_id": chunk.id,
                                "char_len": len(chunk.text),
                                "text": chunk.text,
                                "chunk_index": index,
                            }
                            for index, chunk in enumerate(chunks)
                        ],
                    },
                    elapsed_ms=split_elapsed,
                )
            logger.info(
                "[%s] split done | chunks=%d | avg=%d chars | %.1fs",
                file_name,
                len(chunks),
                avg_chunk_size,
                split_elapsed / 1000.0,
            )

            # ------------------------------------------------------------------
            # Stage 4 — transform：4a 清洗 → 4b 元数据增强 → 4c 图片打标（串行）
            # ------------------------------------------------------------------
            current_stage = "transform"
            self._notify_progress(on_progress, "transform", 4)
            transform_started = time.monotonic()

            # 清洗前快照：trace 需要前后对比，ImageCaptioner 会就地改 text，不能事后取。
            pre_refine_texts = {chunk.id: chunk.text for chunk in chunks}

            # 4a: 清洗（规则必跑，LLM 可选）。
            chunks = self.chunk_refiner.transform(chunks, trace)
            refined_by_llm = sum(
                1 for chunk in chunks if chunk.metadata.get("refined_by") == "llm"
            )
            refined_by_rule = sum(
                1 for chunk in chunks if chunk.metadata.get("refined_by") == "rule"
            )
            logger.info(
                "[%s] refine done | llm=%d rule=%d",
                file_name,
                refined_by_llm,
                refined_by_rule,
            )

            # 4b: 元数据增强（title/summary/tags）。
            chunks = self.metadata_enricher.transform(chunks, trace)
            enriched_by_llm = sum(
                1 for chunk in chunks if chunk.metadata.get("enriched_by") == "llm"
            )
            enriched_by_rule = sum(
                1 for chunk in chunks if chunk.metadata.get("enriched_by") == "rule"
            )
            logger.info(
                "[%s] enrich done | llm=%d rule=%d",
                file_name,
                enriched_by_llm,
                enriched_by_rule,
            )

            # 4c: 图片打标（Vision 不可用时原样返回；就地改 text）。
            chunks = self.image_captioner.transform(chunks, trace)
            captioned_chunks = sum(
                1 for chunk in chunks if chunk.metadata.get("image_captions")
            )
            logger.info(
                "[%s] caption done | chunks_with_captions=%d",
                file_name,
                captioned_chunks,
            )

            # 4d: 上下文感知前缀（可关闭；关闭时零成本原样返回）。
            chunks = self.contextualizer.transform(
                chunks,
                title=str(document.metadata.get("title") or path.stem),
                trace=trace,
            )
            contextualized = sum(1 for chunk in chunks if chunk.metadata.get("context_prefix"))
            if self.contextualizer.enabled:
                logger.info("[%s] contextualize done | prefixed=%d", file_name, contextualized)

            transform_elapsed = self._elapsed_ms(transform_started)
            stages["transform"] = {
                "refined_by_llm": refined_by_llm,
                "refined_by_rule": refined_by_rule,
                "enriched_by_llm": enriched_by_llm,
                "enriched_by_rule": enriched_by_rule,
                "captioned_chunks": captioned_chunks,
                "contextualized_chunks": contextualized,
            }
            if trace is not None:
                trace.record_stage(
                    "transform",
                    {
                        "method": "refine+enrich+caption",
                        "refined_by_llm": refined_by_llm,
                        "refined_by_rule": refined_by_rule,
                        "enriched_by_llm": enriched_by_llm,
                        "enriched_by_rule": enriched_by_rule,
                        "captioned_chunks": captioned_chunks,
                        "chunks": [
                            {
                                "chunk_id": chunk.id,
                                "text_before": pre_refine_texts.get(chunk.id, ""),
                                "text_after": chunk.text,
                                "char_len": len(chunk.text),
                                "refined_by": chunk.metadata.get("refined_by"),
                                "enriched_by": chunk.metadata.get("enriched_by"),
                                "title": chunk.metadata.get("title"),
                                "tags": chunk.metadata.get("tags") or [],
                                "summary": chunk.metadata.get("summary") or "",
                            }
                            for chunk in chunks
                        ],
                    },
                    elapsed_ms=transform_elapsed,
                )
            logger.info(
                "[%s] transform done | %.1fs",
                file_name,
                transform_elapsed / 1000.0,
            )

            # ------------------------------------------------------------------
            # Stage 5 — embed：双路编码（稠密向量 + BM25 词频）
            # ------------------------------------------------------------------
            current_stage = "embed"
            self._notify_progress(on_progress, "embed", 5)
            embed_started = time.monotonic()
            batch_result = self.batch_processor.process(chunks, trace)
            dense_vectors = batch_result.dense_vectors
            sparse_stats = batch_result.sparse_stats
            embed_elapsed = self._elapsed_ms(embed_started)

            dense_dimension = len(dense_vectors[0]) if dense_vectors else 0
            stages["embed"] = {
                "dense_vector_count": len(dense_vectors),
                "dense_dimension": dense_dimension,
                "sparse_doc_count": len(sparse_stats),
            }
            if trace is not None:
                embed_chunks: list[dict[str, Any]] = []
                for index, chunk in enumerate(chunks):
                    # 失败批会导致统计不足；这里按索引做防御，trace 不能因缺数据而崩。
                    stat = sparse_stats[index] if index < len(sparse_stats) else {}
                    dense_dim = len(dense_vectors[index]) if index < len(dense_vectors) else 0
                    term_frequencies = stat.get("term_frequencies") or {}
                    # 词频 Top-10：先按频次降序，同频按词字典序，保证结果稳定可断言。
                    top_terms = sorted(
                        term_frequencies.items(), key=lambda item: (-item[1], item[0])
                    )[:10]
                    embed_chunks.append(
                        {
                            "chunk_id": chunk.id,
                            "char_len": len(chunk.text),
                            "dense_dim": dense_dim,
                            "doc_length": stat.get("doc_length", 0),
                            "unique_terms": stat.get("unique_terms", 0),
                            "top_terms": [
                                {"term": term, "freq": freq} for term, freq in top_terms
                            ],
                        }
                    )

                trace.record_stage(
                    "embed",
                    {
                        "method": "batch_processor",
                        "dense_vector_count": len(dense_vectors),
                        "dense_dimension": dense_dimension,
                        "sparse_doc_count": len(sparse_stats),
                        "chunks": embed_chunks,
                    },
                    elapsed_ms=embed_elapsed,
                )
            logger.info(
                "[%s] embed done | vectors=%d | dim=%d | sparse=%d | %.1fs",
                file_name,
                len(dense_vectors),
                dense_dimension,
                len(sparse_stats),
                embed_elapsed / 1000.0,
            )

            # ------------------------------------------------------------------
            # Stage 6 — upsert：6a 向量库 → 6b BM25（ID 对齐）→ 6c 图片登记
            # ------------------------------------------------------------------
            current_stage = "upsert"
            self._notify_progress(on_progress, "upsert", 6)
            upsert_started = time.monotonic()

            # 6a: 写入向量库，拿到 Chroma 主键（注意：与 chunk.id 是两套 ID）。
            vector_ids = self.vector_upserter.upsert(chunks, dense_vectors, trace)

            # 6b: **ID 对齐不变量（关键）**。SparseRetriever 命中后只能拿到 BM25 的
            # chunk_id，它必须能直接喂给 ChromaStore.get_by_ids 回查正文；而 postings
            # 里当前存的是 Chunk.id（`doc_xxx_0001_hash`），Chroma 主键却是
            # `sourceHash_0001_contentHash`。若不对齐，稀疏检索会"命中但取不到正文"，
            # 且不会报错。顺序也不能颠倒：必须先用 upsert 的返回值覆写，再落 BM25，
            # 否则索引里会永久留下无法回查的旧 ID。
            for stat, vector_id in zip(sparse_stats, vector_ids):
                stat["chunk_id"] = vector_id

            # 6c-1: BM25 增量落盘（doc_id 用于移除该文档旧版本，见 9.6.2 的已知边界）。
            self.bm25_indexer.add_documents(
                sparse_stats, self._collection, doc_id=document.id, trace=trace
            )

            # 6c-2: 图片登记——文件在 Stage 2 已落盘，这里只写 SQLite 索引。
            for image in document.metadata.get("images") or []:
                if not isinstance(image, dict):
                    continue
                image_id = str(image.get("id") or "").strip()
                image_path_value = str(image.get("path") or "").strip()
                if not image_id or not image_path_value:
                    continue
                image_path = Path(image_path_value).expanduser()
                if not image_path.is_absolute():
                    image_path = resolve_path(image_path)
                # 文件缺失（Loader 落盘失败/被清理）时跳过，绝不让登记失败中断摄取。
                if not image_path.is_file():
                    logger.warning("Skip missing image during upsert: %s", image_path)
                    continue
                try:
                    resolved_path = self.image_storage.register_image(
                        image_id,
                        str(image_path),
                        collection=self._collection,
                        doc_hash=file_hash,
                        page_num=image.get("page"),
                    )
                except Exception as exc:  # noqa: BLE001 - 单图登记失败不影响文档入库
                    logger.error("Failed to register image %s: %s", image_id, exc)
                    continue
                registered_images.append(
                    {
                        "image_id": image_id,
                        "file_path": resolved_path,
                        "page": image.get("page"),
                        "doc_hash": file_hash,
                    }
                )

            upsert_elapsed = self._elapsed_ms(upsert_started)
            stages["upsert"] = {
                "vector_count": len(vector_ids),
                "image_count": len(registered_images),
            }
            if trace is not None:
                trace.record_stage(
                    "upsert",
                    {
                        "vector_count": len(vector_ids),
                        "dense_store": {
                            "backend": "ChromaDB",
                            "collection": self._collection,
                            "count": len(vector_ids),
                            "path": "data/db/chroma/",
                        },
                        "sparse_store": {
                            "backend": "BM25",
                            "collection": self._collection,
                            "count": len(sparse_stats),
                            "path": str(self.bm25_indexer.index_path(self._collection)),
                        },
                        "image_store": {
                            "backend": "ImageStorage (JSON index)",
                            "count": len(registered_images),
                            "images": registered_images,
                        },
                        "chunk_mapping": [
                            {
                                "chunk_id": chunks[index].id,
                                "vector_id": vector_id,
                                "store": "ChromaDB",
                                "collection": self._collection,
                            }
                            for index, vector_id in enumerate(vector_ids)
                        ],
                    },
                    elapsed_ms=upsert_elapsed,
                )
            logger.info(
                "[%s] upsert done | vectors=%d | images=%d | %.1fs",
                file_name,
                len(vector_ids),
                len(registered_images),
                upsert_elapsed / 1000.0,
            )

            # ------------------------------------------------------------------
            # 收尾：写 success（与 Stage 1 的前置查询闭环）
            # ------------------------------------------------------------------
            self.integrity_checker.mark_success(file_hash, str(path), self._collection)

            logger.info(
                "Ingestion succeeded: %s chunks=%d images=%d vectors=%d total=%.1fs",
                path,
                len(chunks),
                len(registered_images),
                len(vector_ids),
                time.monotonic() - run_started,
            )
            return PipelineResult(
                success=True,
                file_path=str(path),
                doc_id=file_hash,
                chunk_count=len(chunks),
                image_count=len(registered_images),
                vector_ids=vector_ids,
                stages=stages,
            )

        except Exception as exc:  # noqa: BLE001 - 任何阶段失败都转失败结果
            # Step 1: 记录完整堆栈（含阶段名），便于定位是哪个阶段炸的。
            logger.exception(
                "Ingestion failed at stage %s for %s: %s", current_stage, path, exc
            )

            # Step 2: trace 补一条 error 阶段（Dashboard 的诊断面板依赖 error 字段）；
            # trace 写入本身失败也只是旁路问题，不能覆盖原始异常。
            if trace is not None:
                try:
                    trace.record_stage(current_stage, {"error": str(exc)})
                except Exception:  # noqa: BLE001 - 观测旁路不得影响失败返回
                    logger.warning("Failed to record ingestion error into trace")

            # Step 3: 阶段摘要里标记错误（keep skipped 等既有字段）。
            stage_summary = stages.get(current_stage)
            if isinstance(stage_summary, dict):
                stage_summary["error"] = str(exc)
            else:
                stages[current_stage] = {"error": str(exc)}

            # Step 4: 写 failed 记录（失败不写 success，允许直接重试）。
            if file_hash:
                try:
                    self.integrity_checker.mark_failed(file_hash, str(path), str(exc))
                except Exception as mark_exc:  # noqa: BLE001 - 标记失败不改变返回值
                    logger.error("Failed to record failure in integrity history: %s", mark_exc)

            # Step 5: 返回失败结果（携带已完成的计数，便于 CLI 汇总）。
            return PipelineResult(
                success=False,
                file_path=str(path),
                doc_id=file_hash,
                chunk_count=len(chunks),
                image_count=len(registered_images),
                vector_ids=vector_ids,
                error=str(exc),
                stages=stages,
            )

    @staticmethod
    def _notify_progress(
        on_progress: ProgressCallback | None,
        stage: str,
        current: int,
        total: int = TOTAL_STAGES,
    ) -> None:
        """安全触发进度回调（UI 异常不得中断摄取）。

        Args:
            on_progress: 进度回调或 None。
            stage: 阶段名（integrity/load/split/transform/embed/upsert）。
            current: 当前阶段序号（1 基）。
            total: 总阶段数，默认 6。

        Returns:
            None。

        Raises:
            无。回调异常被吞掉并记 warning。

        Note:
            Streamlit 的进度条回调可能因 session 失效抛异常；把这类 UI 问题变成
            一条 warning，比让整篇文档摄取失败合理得多。
        """
        # Step 1: 没有回调时直接返回。
        if on_progress is None:
            return

        # Step 2: 调用回调；任何异常只记日志。
        try:
            on_progress(stage, current, total)
        except Exception as exc:  # noqa: BLE001 - UI 回调异常不影响业务
            logger.warning("on_progress callback failed for stage %s: %s", stage, exc)

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        """计算自 ``started_at`` 起经过的毫秒数。

        Args:
            started_at: ``time.monotonic()`` 起点。

        Returns:
            毫秒数（float）。

        Raises:
            无。

        Note:
            使用 monotonic 而不是墙钟，避免系统时间调整导致耗时出现负数/跳变。
        """
        # Step 1: 当前 monotonic 与起点的差值即耗时（秒），乘 1000 转毫秒。
        return (time.monotonic() - started_at) * 1000.0


def run_pipeline(
    file_path: str | Path,
    settings_path: str | Path | None = None,
    collection: str = "default",
    force: bool = False,
) -> PipelineResult:
    """便捷函数：加载配置 → 构造流水线 → 摄取单个文件 → 关闭资源。

    Args:
        file_path: 待摄取的 PDF 路径。
        settings_path: 可选配置文件路径；None 表示默认 ``config/settings.yaml``。
        collection: 目标 collection，默认 ``"default"``。
        force: 是否强制重新摄取，默认 False。

    Returns:
        ``PipelineResult``。

    Raises:
        SettingsError: 配置文件缺失/非法时（构造流水线前即抛出）。

    Note:
        本函数**不**创建/收集 trace：需要 trace 的调用方（CLI/Dashboard）应自行构造
        ``TraceContext`` 并调用 ``IngestionPipeline.run``，这样才能在 ``finally`` 中
        统一 collect。这里只适合脚本化的"一次性摄入一个文件"。
    """
    # Step 1: 加载配置（显式路径优先，否则走默认配置文件）。
    settings = load_settings(settings_path) if settings_path is not None else load_settings()

    # Step 2: 构造流水线；force/collection 透传。
    pipeline = IngestionPipeline(settings, collection=collection, force=force)

    try:
        # Step 3: 执行摄取并返回结果。
        return pipeline.run(str(file_path))
    finally:
        # Step 4: 无论成败都释放 image_storage。
        pipeline.close()
