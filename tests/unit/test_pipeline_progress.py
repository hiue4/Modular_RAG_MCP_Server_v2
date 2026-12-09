"""``IngestionPipeline`` 的 ``on_progress`` 进度回调测试（规格 9.2 / 15.3）。

覆盖点：

- 成功链路：回调严格按六阶段顺序触发 ``(integrity,1)→…→(upsert,6)``，``total`` 恒为 6。
- Stage 1 命中跳过：只回调 ``integrity`` 一次，后续阶段与组件调用全部不发生。
- 阶段失败：回调停在失败阶段，返回失败结果并写 ``mark_failed``。
- 回调自身抛异常被吞掉，不中断摄取。
- 附加断言：trace 五阶段名、BM25 chunk_id 被覆写为向量 ID。

设计原则：

- 用 ``IngestionPipeline.__new__`` + 12 个假组件组装对象，绕开构造函数里的
  Chroma/PDF 依赖；只测 ``run`` 的编排与回调契约。
- 所有路径落在 ``tmp_path``，不读写仓库数据目录。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk, Document
from src.ingestion.embedding import BatchResult
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.transform.contextualizer import Contextualizer

pytestmark = pytest.mark.unit

FILE_HASH = "a" * 64
DOC_ID = "doc_0123456789abcdef"


class FakeIntegrity:
    """记录 compute/should_skip/mark_* 调用的假完整性检查器。"""

    def __init__(self, skip: bool = False) -> None:
        """保存跳过开关。

        Args:
            skip: ``should_skip`` 的返回值。
        """
        self.skip = skip
        self.should_skip_calls = 0
        self.successes: list[tuple[str, str, str]] = []
        self.failures: list[tuple[str, str, str]] = []

    def compute_sha256(self, path: str) -> str:
        """返回固定哈希。

        Args:
            path: 文件路径（忽略）。

        Returns:
            固定 64 位哈希。
        """
        return FILE_HASH

    def should_skip(self, file_hash: str) -> bool:
        """返回构造时的跳过开关。

        Args:
            file_hash: 文件哈希（忽略）。

        Returns:
            ``self.skip``。
        """
        self.should_skip_calls += 1
        return self.skip

    def mark_success(self, file_hash: str, path: str, collection: str) -> None:
        """记录成功落库。

        Args:
            file_hash: 文件哈希。
            path: 文件路径。
            collection: collection 名。
        """
        self.successes.append((file_hash, path, collection))

    def mark_failed(self, file_hash: str, path: str, error: str) -> None:
        """记录失败。

        Args:
            file_hash: 文件哈希。
            path: 文件路径。
            error: 错误信息。
        """
        self.failures.append((file_hash, path, error))


class FakeLoader:
    """返回固定 Document 或抛错的假 Loader。"""

    def __init__(self, document: Document | None = None, error: Exception | None = None) -> None:
        """保存返回文档与错误。

        Args:
            document: ``load`` 返回的文档。
            error: 非 None 时直接抛出。
        """
        self.document = document
        self.error = error
        self.calls: list[str] = []

    def load(self, path: str) -> Document:
        """记录路径并返回文档。

        Args:
            path: 文件路径。

        Returns:
            构造时给定的 Document。

        Raises:
            Exception: 构造时传入了 ``error`` 则原样抛出。
        """
        self.calls.append(path)
        if self.error is not None:
            raise self.error
        assert self.document is not None
        return self.document


class FakeChunker:
    """返回固定 chunk 列表的假分块器。"""

    splitter_name = "recursive"

    def __init__(self, chunks: list[Chunk]) -> None:
        """保存切分结果。

        Args:
            chunks: ``split_document`` 的返回值。
        """
        self.chunks = chunks
        self.calls = 0

    def split_document(self, document: Document) -> list[Chunk]:
        """返回固定 chunk 列表。

        Args:
            document: 输入文档（忽略）。

        Returns:
            ``self.chunks`` 的浅拷贝。
        """
        self.calls += 1
        return list(self.chunks)


class FakeTransform:
    """给每个 chunk 打上指定来源标记的假 Transform。"""

    def __init__(self, key: str, value: str) -> None:
        """保存要写入的 metadata 键值。

        Args:
            key: metadata 键（如 ``refined_by``）。
            value: 键值。
        """
        self.key = key
        self.value = value
        self.calls = 0

    def transform(self, chunks: list[Chunk], trace: TraceContext | None = None) -> list[Chunk]:
        """就地写入标记并原样返回列表。

        Args:
            chunks: 输入块。
            trace: 可选 trace（忽略）。

        Returns:
            同一个列表对象。
        """
        self.calls += 1
        for chunk in chunks:
            chunk.metadata[self.key] = self.value
        return chunks


class FakeBatchProcessor:
    """返回对齐的 dense/sparse 结果的假批处理器。"""

    def __init__(self) -> None:
        """初始化调用记录。"""
        self.calls = 0

    def process(
        self, chunks: list[Chunk], trace: TraceContext | None = None
    ) -> BatchResult:
        """为每个 chunk 生成一条向量与一份词频统计。

        Args:
            chunks: 输入块。
            trace: 可选 trace（忽略）。

        Returns:
            ``BatchResult``。
        """
        self.calls += 1
        return BatchResult(
            dense_vectors=[[0.1, 0.2] for _ in chunks],
            sparse_stats=[
                {
                    "chunk_id": chunk.id,
                    "term_frequencies": {"term": 1},
                    "doc_length": 1,
                    "unique_terms": 1,
                }
                for chunk in chunks
            ],
            batch_count=1,
            total_time=0.001,
            successful_chunks=len(chunks),
            failed_chunks=0,
        )


class FakeVectorUpserter:
    """返回固定 vector_id 列表的假向量写入器。"""

    def __init__(self) -> None:
        """初始化调用记录。"""
        self.calls: list[dict[str, Any]] = []

    def upsert(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        trace: TraceContext | None = None,
    ) -> list[str]:
        """记录入参并返回等长 ID 列表。

        Args:
            chunks: 输入块。
            vectors: 与 chunks 对齐的向量。
            trace: 可选 trace。

        Returns:
            形如 ``vec_0000_deadbeef`` 的 ID 列表。
        """
        self.calls.append({"chunks": chunks, "vectors": vectors, "trace": trace})
        return [f"vec_{index:04d}_deadbeef" for index in range(len(chunks))]


class FakeBM25Indexer:
    """记录 add_documents 的假 BM25 索引器。"""

    def __init__(self, index_path: Path) -> None:
        """保存索引路径（pipeline 的 trace 会读取它）。

        Args:
            index_path: ``index_path()`` 的返回值。
        """
        self._index_path = index_path
        self.calls: list[dict[str, Any]] = []

    def add_documents(
        self,
        term_stats: list[dict[str, Any]],
        collection: str = "default",
        doc_id: str | None = None,
        trace: TraceContext | None = None,
    ) -> None:
        """记录本次增量写入。

        Args:
            term_stats: 词频统计。
            collection: collection 名。
            doc_id: 文档 ID。
            trace: 可选 trace。
        """
        self.calls.append(
            {
                "term_stats": term_stats,
                "collection": collection,
                "doc_id": doc_id,
                "trace": trace,
            }
        )

    def index_path(self, collection: str = "default") -> Path:
        """返回预置索引路径。

        Args:
            collection: collection 名（忽略）。

        Returns:
            构造时给定的路径。
        """
        return self._index_path


class FakeImageStorage:
    """记录图片登记与 close 的假图片存储。"""

    def __init__(self) -> None:
        """初始化登记列表。"""
        self.registered: list[dict[str, Any]] = []
        self.closed = False

    def register_image(
        self,
        image_id: str,
        file_path: str,
        collection: str = "default",
        doc_hash: str | None = None,
        page_num: int | None = None,
    ) -> str:
        """记录登记请求并回显路径。

        Args:
            image_id: 图片 ID。
            file_path: 图片路径。
            collection: collection 名。
            doc_hash: 文档哈希。
            page_num: 页码。

        Returns:
            传入的 ``file_path``。
        """
        self.registered.append(
            {
                "image_id": image_id,
                "file_path": file_path,
                "collection": collection,
                "doc_hash": doc_hash,
                "page_num": page_num,
            }
        )
        return file_path

    def close(self) -> None:
        """标记已关闭。"""
        self.closed = True


def _document(path: Path) -> Document:
    """构造 pipeline 使用的测试文档。

    Args:
        path: 源文件路径（写入 metadata）。

    Returns:
        含两段正文的 Document。
    """
    return Document(
        id=DOC_ID,
        text="第一段\n\n第二段",
        metadata={"source_path": str(path), "doc_type": "pdf", "images": []},
    )


def _chunks(document: Document) -> list[Chunk]:
    """构造与文档对应的两个 chunk。

    Args:
        document: 父文档。

    Returns:
        两个满足契约的 Chunk。
    """
    return [
        Chunk(
            id=f"{document.id}_{index:04d}_deadbeef",
            text=f"chunk {index}",
            metadata={"source_path": document.metadata["source_path"], "chunk_index": index},
            source_ref=document.id,
        )
        for index in range(2)
    ]


def _assemble(
    tmp_path: Path,
    *,
    skip: bool = False,
    loader_error: Exception | None = None,
) -> tuple[IngestionPipeline, dict[str, Any]]:
    """组装一个全部依赖都是假实现的 pipeline。

    Args:
        tmp_path: pytest 临时目录（用于文档与索引路径）。
        skip: Stage 1 是否命中跳过。
        loader_error: 传给假 Loader 的异常。

    Returns:
        ``(pipeline, parts)``：parts 暴露各假组件供断言。
    """
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4 fake")
    document = _document(path)
    chunks = _chunks(document)
    parts: dict[str, Any] = {
        "path": path,
        "integrity": FakeIntegrity(skip=skip),
        "loader": FakeLoader(document=document, error=loader_error),
        "chunker": FakeChunker(chunks),
        "refiner": FakeTransform("refined_by", "rule"),
        "enricher": FakeTransform("enriched_by", "rule"),
        "captioner": FakeTransform("image_captions", ""),
        "batch": FakeBatchProcessor(),
        "upserter": FakeVectorUpserter(),
        "bm25": FakeBM25Indexer(tmp_path / "demo_bm25.json"),
        "images": FakeImageStorage(),
    }

    pipeline = IngestionPipeline.__new__(IngestionPipeline)
    pipeline._settings = None  # noqa: SLF001
    pipeline._collection = "demo"  # noqa: SLF001
    pipeline._force = False  # noqa: SLF001
    pipeline.integrity_checker = parts["integrity"]
    pipeline.loader = parts["loader"]
    pipeline.chunker = parts["chunker"]
    pipeline.chunk_refiner = parts["refiner"]
    pipeline.metadata_enricher = parts["enricher"]
    pipeline.image_captioner = parts["captioner"]
    # 上下文前缀默认关闭：这里注入一个"关"的实例，保持既有断言（不新增阶段）不变。
    pipeline.contextualizer = Contextualizer(settings=None)
    pipeline.batch_processor = parts["batch"]
    pipeline.vector_upserter = parts["upserter"]
    pipeline.bm25_indexer = parts["bm25"]
    pipeline.image_storage = parts["images"]
    return pipeline, parts


def test_progress_callback_fires_six_stages_in_order(tmp_path: Path) -> None:
    """成功链路：回调严格六次，阶段名/序号/total 全部符合规格。"""
    pipeline, parts = _assemble(tmp_path)
    progress: list[tuple[str, int, int]] = []

    result = pipeline.run(
        parts["path"], on_progress=lambda stage, current, total: progress.append(
            (stage, current, total)
        )
    )

    assert progress == [
        ("integrity", 1, 6),
        ("load", 2, 6),
        ("split", 3, 6),
        ("transform", 4, 6),
        ("embed", 5, 6),
        ("upsert", 6, 6),
    ]
    assert result.success is True
    assert result.chunk_count == 2
    assert result.vector_ids == ["vec_0000_deadbeef", "vec_0001_deadbeef"]
    assert result.doc_id == FILE_HASH
    assert parts["integrity"].successes == [(FILE_HASH, str(parts["path"]), "demo")]


def test_progress_callback_skip_path_only_reports_integrity(tmp_path: Path) -> None:
    """Stage 1 命中跳过时只回调 integrity，且不调用任何后续组件。"""
    pipeline, parts = _assemble(tmp_path, skip=True)
    progress: list[tuple[str, int, int]] = []

    result = pipeline.run(
        parts["path"], on_progress=lambda stage, current, total: progress.append(
            (stage, current, total)
        )
    )

    assert progress == [("integrity", 1, 6)]
    assert result.success is True
    assert result.chunk_count == 0
    assert result.stages["integrity"] == {
        "skipped": True,
        "reason": "already_processed",
    }
    assert parts["loader"].calls == []
    assert parts["chunker"].calls == 0
    assert parts["batch"].calls == 0
    assert parts["integrity"].successes == []


def test_progress_callback_stops_at_failing_stage(tmp_path: Path) -> None:
    """load 阶段抛错时回调只到 load，并返回失败结果 + mark_failed。"""
    pipeline, parts = _assemble(tmp_path, loader_error=RuntimeError("loader boom"))
    progress: list[tuple[str, int, int]] = []

    result = pipeline.run(
        parts["path"], on_progress=lambda stage, current, total: progress.append(
            (stage, current, total)
        )
    )

    assert progress == [("integrity", 1, 6), ("load", 2, 6)]
    assert result.success is False
    assert "loader boom" in (result.error or "")
    assert result.stages["load"]["error"] == "loader boom"
    assert parts["integrity"].failures == [(FILE_HASH, str(parts["path"]), "loader boom")]
    assert parts["integrity"].successes == []


def test_progress_callback_exception_does_not_break_ingestion(tmp_path: Path) -> None:
    """回调抛异常（如 Streamlit session 失效）只记 warning，摄取照常完成。"""
    pipeline, parts = _assemble(tmp_path)
    calls: list[tuple[str, int, int]] = []

    def _raising_callback(stage: str, current: int, total: int) -> None:
        calls.append((stage, current, total))
        raise RuntimeError("ui gone")

    result = pipeline.run(parts["path"], on_progress=_raising_callback)

    assert len(calls) == 6
    assert result.success is True
    assert parts["integrity"].successes


def test_success_trace_and_bm25_id_alignment(tmp_path: Path) -> None:
    """trace 记录五阶段；BM25 的 chunk_id 必须被覆写为 Chroma vector_id。"""
    pipeline, parts = _assemble(tmp_path)
    trace = TraceContext(trace_type="ingestion")

    result = pipeline.run(parts["path"], trace=trace)

    assert [stage["stage"] for stage in trace.stages] == [
        "load",
        "split",
        "transform",
        "embed",
        "upsert",
    ]
    assert trace.get_stage_data("load")["doc_id"] == DOC_ID
    assert trace.get_stage_data("split")["chunk_count"] == 2
    assert trace.get_stage_data("embed")["dense_vector_count"] == 2

    bm25_call = parts["bm25"].calls[0]
    assert [stat["chunk_id"] for stat in bm25_call["term_stats"]] == result.vector_ids
    assert bm25_call["doc_id"] == DOC_ID
    assert bm25_call["collection"] == "demo"


def test_pipeline_close_only_closes_image_storage(tmp_path: Path) -> None:
    """close 只关闭 image_storage（其余存储无长连接）。"""
    pipeline, parts = _assemble(tmp_path)

    pipeline.close()

    assert parts["images"].closed is True
