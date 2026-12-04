"""文档生命周期管理：跨 Chroma / BM25 / ImageStorage / SQLite 的查询与删除。

为什么存在这个模块
------------------
一篇文档在系统里同时存在于四个存储：Chroma（向量 + 正文）、BM25（倒排索引）、
ImageStorage（图片索引与文件）、ingestion_history（去重记录）。Dashboard 的
"文档管理"页需要把四者聚合成"一篇文档一行"；删除时若只删其中一两个，就会留下
孤儿向量/孤儿索引/无法重新摄取的记录。本模块是唯一知道"四存储如何拼成一篇文档、
删除要按什么顺序"的地方。

它在流水线中的位置
------------------
    Dashboard DataService ──构造四存储──> DocumentManager
        ├─ list_documents / get_collection_stats / get_document_detail（只读）
        └─ delete_document（写：Chroma → BM25 → ImageStorage → FileIntegrity）

设计原则：
- **构造注入**：四个存储实例全部由调用方传入，本模块 own 生命周期但不负责创建，
  便于 Dashboard 按 collection 切换实例、也便于单测注入假实现。
- **每步独立 try/except**：跨存储删除没有分布式事务，任何一步失败都要继续尝试其余步骤，
  并把错误收集进 ``errors``——"删掉 90% 并报告剩下 10% 的原因"远好于"删到一半崩掉"。
- **只读不改**：``list_documents`` / ``get_document_detail`` 绝不写库，Dashboard 刷新
  是高频操作。
- **以哈希为锚点**：所有存储之间靠 ``doc_hash``（文件 SHA256 全量）关联；路径只用于
  反查哈希。

注意事项：
- 删除顺序有讲究：先删向量（主数据），再删 BM25（索引），再删图片（附属文件），
  最后删 ingestion_history（**删掉后文件才能重新摄取**）。若先删 history 再删主数据，
  中途失败会让"文件可重摄但旧数据仍在"，产生重复内容。
- ``get_document_detail`` 的 ``doc_id`` 参数就是文件哈希全量（与 ``PipelineResult.doc_id``
  同源），不是 ``Document.id``（``doc_<hash16>``）。
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.observability.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DocumentInfo:
    """文档列表中的一行（聚合自 ingestion_history + 两个索引的计数）。

    Attributes:
        source_path: 源文件路径（ingestion_history.file_path）。
        source_hash: 文件 SHA256 全量（四存储的关联键）。
        collection: 所属 collection；历史记录可能为空。
        chunk_count: Chroma 中该文档的 chunk 数。
        image_count: ImageStorage 中该文档的图片数。
        processed_at: 首次成功摄取时间（UTC ISO-8601）。

    Example:
        >>> info = DocumentInfo(source_path="a.pdf", source_hash="f" * 64, chunk_count=3)
        >>> info.to_dict()["chunk_count"]
        3

    Note:
        ``chunk_count`` / ``image_count`` 是**查询时实时统计**，不是持久化字段：
        文档可能被部分删除，实时统计才能反映真实状态。
    """

    source_path: str
    source_hash: str
    collection: str | None = None
    chunk_count: int = 0
    image_count: int = 0
    processed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict。

        Args:
            无。

        Returns:
            六个字段的 dict。

        Raises:
            无。
        """
        # asdict 对纯数据 dataclass 足够（全部是标量字段）。
        return asdict(self)


@dataclass
class DocumentDetail(DocumentInfo):
    """文档详情：在列表行基础上附带全部 chunk / 图片 ID。

    Attributes:
        chunk_ids: Chroma 中该文档的向量 ID 列表。
        image_ids: ImageStorage 中该文档的图片 ID 列表。

    Example:
        >>> detail = DocumentDetail(source_path="a.pdf", source_hash="f" * 64,
        ...                         chunk_ids=["x_0000_y"], image_ids=["f_1_1"])
        >>> detail.chunk_ids
        ['x_0000_y']

    Note:
        ID 列表只含标识、不含正文：Dashboard 需要正文时按 chunk_id 单独查询，
        避免详情接口一次传输整篇文档。
    """

    chunk_ids: list[str] = field(default_factory=list)
    image_ids: list[str] = field(default_factory=list)


@dataclass
class DeleteResult:
    """跨四存储删除的结果汇总。

    Attributes:
        success: 是否四步全部成功（任何一步报错即 False）。
        chunks_deleted: Chroma 删除的向量数。
        bm25_removed: BM25 是否删除了该文档的 postings。
        images_deleted: 成功删除的图片数。
        integrity_removed: 是否删除了 ingestion_history 记录（True 才能重新摄取）。
        errors: 各步骤的失败原因列表；空列表表示全成功。

    Example:
        >>> result = DeleteResult(success=True, chunks_deleted=3, bm25_removed=True)
        >>> result.errors
        []

    Note:
        ``success=False`` 不代表"什么都没删"：可能已成功删除部分存储，
        失败的步骤会列在 ``errors`` 里，重试时删除操作是幂等的。
    """

    success: bool
    chunks_deleted: int = 0
    bm25_removed: bool = False
    images_deleted: int = 0
    integrity_removed: bool = False
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict。

        Args:
            无。

        Returns:
            六个字段的 dict（``errors`` 为列表拷贝）。

        Raises:
            无。
        """
        # errors 是可变列表，拷贝一份避免调用方修改影响本对象。
        payload = asdict(self)
        payload["errors"] = list(self.errors)
        return payload


@dataclass
class CollectionStats:
    """一个 collection 的聚合统计。

    Attributes:
        collection: collection 名；None 表示未指定（聚合全部）。
        document_count: 文档数（ingestion_history 记录数）。
        chunk_count: 所有文档的 chunk 总数。
        image_count: 所有文档的图片总数。

    Example:
        >>> stats = CollectionStats(collection="papers", document_count=2, chunk_count=10)
        >>> stats.to_dict()["document_count"]
        2

    Note:
        统计口径基于 ``list_documents`` 的实时结果，因此与 Chroma/BM25 的物理条目数
        可能有差异（如孤儿向量），这是"以文档为中心"的 Dashboard 想要的视角。
    """

    collection: str | None = None
    document_count: int = 0
    chunk_count: int = 0
    image_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict。

        Args:
            无。

        Returns:
            四个字段的 dict。

        Raises:
            无。
        """
        return asdict(self)


class DocumentManager:
    """文档查询与跨存储删除的统一入口（Dashboard 数据层的后盾）。

    Attributes:
        _chroma: 向量库实例（需要 ``collection`` / ``delete_by_metadata``）。
        _bm25: BM25 索引器（需要 ``remove_document``）。
        _images: 图片存储（需要 ``list_images`` / ``delete_image``）。
        _integrity: 文件完整性检查器（需要 ``list_processed`` / ``remove_record``）。

    Example:
        >>> manager = DocumentManager(chroma, bm25, images, integrity)
        >>> docs = manager.list_documents("papers")  # doctest: +SKIP
        >>> result = manager.delete_document("a.pdf", "papers")  # doctest: +SKIP

    Note:
        本类不缓存任何查询结果：Dashboard 每次 rerun 都会重新统计，
        缓存反而会让"刚删完的文档还在列表里"。
    """

    def __init__(
        self,
        chroma_store: Any,
        bm25_indexer: Any,
        image_storage: Any,
        file_integrity: Any,
    ) -> None:
        """保存四个存储实例（依赖注入）。

        Args:
            chroma_store: 向量库实例（``ChromaStore``）。
            bm25_indexer: BM25 索引器实例。
            image_storage: 图片存储实例。
            file_integrity: 文件完整性检查器实例（``SQLiteIntegrityChecker``）。

        Returns:
            None。

        Raises:
            无。本类不校验实例的具体类型，只按协议调用（便于测试替身）。

        Note:
            四个实例都由调用方（Dashboard DataService / 测试）组装，本类不负责
            它们的生命周期，也不调用它们的 ``close``。
        """
        # Step 1: 原样保存依赖；不在这里做任何 IO，保证构造是纯操作。
        self._chroma: Any = chroma_store
        self._bm25: Any = bm25_indexer
        self._images: Any = image_storage
        self._integrity: Any = file_integrity

    def list_documents(self, collection: str | None = None) -> list[DocumentInfo]:
        """列出已成功摄取的文档，并实时统计 chunk/图片数。

        Args:
            collection: 可选过滤；None 表示全部 collection。

        Returns:
            ``List[DocumentInfo]``，顺序与 ``list_processed`` 一致（processed_at 升序）。

        Raises:
            RuntimeError: 读 ingestion_history 失败时（无法列出文档，属于致命错误）。

        Note:
            chunk/image 计数失败不会让整行消失：单文档统计异常降级为 0 并记 warning，
            Dashboard 仍能展示文档本身。
        """
        # Step 1: 从去重表取全部成功记录（已按 processed_at 升序）。
        records = self._integrity.list_processed(collection)

        documents: list[DocumentInfo] = []

        # Step 2: 逐条聚合成 DocumentInfo（计数走独立的只读查询）。
        for record in records:
            source_hash = str(record.get("file_hash") or "")
            source_path = str(record.get("file_path") or "")

            documents.append(
                DocumentInfo(
                    source_path=source_path,
                    source_hash=source_hash,
                    collection=record.get("collection"),
                    chunk_count=self._count_chunks(source_hash),
                    image_count=self._count_images(source_hash),
                    processed_at=record.get("processed_at") or record.get("updated_at"),
                )
            )

        # Step 3: 记录条数便于对账（INFO 以下，避免 Dashboard 日志刷屏）。
        logger.debug("DocumentManager listed %d document(s)", len(documents))
        return documents

    def get_document_detail(self, doc_id: str) -> DocumentDetail | None:
        """按文件哈希取文档详情（含 chunk/图片 ID 列表）。

        Args:
            doc_id: 文件 SHA256 全量（64 hex）。

        Returns:
            ``DocumentDetail``；文档不存在时返回 None。

        Raises:
            RuntimeError: 读 ingestion_history 失败时。

        Note:
            ``list_processed()`` **全量拉取后在内存里线性匹配**（规格 9.7 明确如此）：
            SQLite 侧没有为 file_hash 之外的单条查询提供下推接口，文档量在本地知识库
            规模下（数千级）线性扫描完全可接受，换来的是与 list 接口完全一致的字段。
        """
        # Step 1: 全量拉取后线性匹配 file_hash——无 SQL 下推，有意为之（见 Note）。
        records = self._integrity.list_processed()
        record = next(
            (item for item in records if str(item.get("file_hash")) == doc_id), None
        )
        if record is None:
            return None

        # Step 2: 取 chunk ID 与图片 ID（两者都只回显标识，不拉正文）。
        chunk_ids = self._fetch_chunk_ids(doc_id)
        image_ids = self._fetch_image_ids(doc_id)

        # Step 3: 组装详情；计数直接复用 ID 列表长度，避免重复查询。
        return DocumentDetail(
            source_path=str(record.get("file_path") or ""),
            source_hash=doc_id,
            collection=record.get("collection"),
            chunk_count=len(chunk_ids),
            image_count=len(image_ids),
            processed_at=record.get("processed_at") or record.get("updated_at"),
            chunk_ids=chunk_ids,
            image_ids=image_ids,
        )

    def delete_document(
        self,
        source_path: str,
        collection: str = "default",
        source_hash: str | None = None,
    ) -> DeleteResult:
        """跨四存储删除一篇文档（每步独立容错，失败不中断）。

        Args:
            source_path: 源文件路径；用于在缺少 ``source_hash`` 时反查哈希。
            collection: 文档所属 collection（BM25 删除需要）。
            source_hash: 可选的文件 SHA256（调用方已知时直接传，避免读源文件）。

        Returns:
            ``DeleteResult``：汇总各存储的删除结果与错误列表。

        Raises:
            无。所有异常都被收敛进 ``DeleteResult.errors``。

        Note:
            删除顺序（见模块 docstring）：Chroma → BM25 → ImageStorage → FileIntegrity。
            最后删去重记录，使"删除后文件可以重新摄取"且不会与残留主数据冲突。
        """
        # Step 1: 解析哈希——这是四存储共同的锚点，拿不到就无法安全删除。
        resolved_hash = self._resolve_document_hash(source_path, collection, source_hash)
        if resolved_hash is None:
            message = f"Cannot identify document: {source_path}"
            logger.warning(message)
            return DeleteResult(success=False, errors=[message])

        # Step 2: 累计器——每步独立 try/except，失败只记 errors。
        chunks_deleted = 0
        bm25_removed = False
        images_deleted = 0
        integrity_removed = False
        errors: list[str] = []

        # Step 3: 删 Chroma（主数据）。
        try:
            deleted = self._chroma.delete_by_metadata({"doc_hash": resolved_hash})
            chunks_deleted = int(deleted or 0)
        except Exception as exc:  # noqa: BLE001 - 单存储失败继续后续步骤
            errors.append(f"Chroma delete failed: {exc}")
            logger.error("Chroma delete failed for %s: %s", resolved_hash, exc)

        # Step 4: 删 BM25 倒排（索引数据）。
        try:
            bm25_removed = bool(self._bm25.remove_document(resolved_hash, collection))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"BM25 delete failed: {exc}")
            logger.error("BM25 delete failed for %s: %s", resolved_hash, exc)

        # Step 5: 删图片记录与文件（先列后逐个删，单张失败不中断其余图片）。
        try:
            images = self._images.list_images(doc_hash=resolved_hash)
            for image in images:
                image_id = str(image.get("image_id") or "")
                if not image_id:
                    continue
                try:
                    if self._images.delete_image(image_id):
                        images_deleted += 1
                except Exception as exc:  # noqa: BLE001 - 单图失败继续
                    errors.append(f"Image delete failed for {image_id}: {exc}")
                    logger.error("Image delete failed for %s: %s", image_id, exc)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"ImageStorage list failed: {exc}")
            logger.error("ImageStorage list failed for %s: %s", resolved_hash, exc)

        # Step 6: 最后删去重记录——删除后该文件才能重新摄取。
        try:
            integrity_removed = bool(self._integrity.remove_record(resolved_hash))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Integrity record delete failed: {exc}")
            logger.error("Integrity delete failed for %s: %s", resolved_hash, exc)

        # Step 7: 汇总结果；任一步报错即 success=False。
        return DeleteResult(
            success=not errors,
            chunks_deleted=chunks_deleted,
            bm25_removed=bm25_removed,
            images_deleted=images_deleted,
            integrity_removed=integrity_removed,
            errors=errors,
        )

    def get_collection_stats(self, collection: str | None = None) -> CollectionStats:
        """聚合某个 collection 的文档/chunk/图片数量。

        Args:
            collection: collection 名；None 表示全部。

        Returns:
            ``CollectionStats``，三个计数均为 ``list_documents`` 结果的求和。

        Raises:
            RuntimeError: 读 ingestion_history 失败时（由 ``list_documents`` 抛出）。

        Note:
            没有直接在 SQL 里 SUM：chunk/图片计数来自不同存储，只能逐文档查询后累加。
        """
        # Step 1: 复用 list_documents，保证统计口径与列表页完全一致。
        documents = self.list_documents(collection)

        # Step 2: 求和并返回。
        return CollectionStats(
            collection=collection,
            document_count=len(documents),
            chunk_count=sum(document.chunk_count for document in documents),
            image_count=sum(document.image_count for document in documents),
        )

    def _count_chunks(self, source_hash: str) -> int:
        """统计 Chroma 中某文档的 chunk 数。

        Args:
            source_hash: 文件 SHA256。

        Returns:
            chunk 数量；查询失败时返回 0（降级，不让列表整体失败）。

        Raises:
            无。异常被捕获并记 warning。

        Note:
            直接使用 ``collection.get(..., include=[])``（规格 9.7）：只取 ids、
            不拉 metadata/documents，是 Chroma 支持的最轻量计数方式。
        """
        # Step 1: 空哈希直接返回 0（历史记录损坏时的防御）。
        if not source_hash:
            return 0

        try:
            # Step 2: 按 doc_hash 过滤，只取 ids。
            result = self._chroma.collection.get(where={"doc_hash": source_hash}, include=[])
            return len(result.get("ids") or [])
        except Exception as exc:  # noqa: BLE001 - 计数失败降级为 0
            logger.warning("Failed to count chunks for %s: %s", source_hash, exc)
            return 0

    def _count_images(self, source_hash: str) -> int:
        """统计 ImageStorage 中某文档的图片数。

        Args:
            source_hash: 文件 SHA256。

        Returns:
            图片数量；查询失败时返回 0。

        Raises:
            无。异常被捕获并记 warning。
        """
        # Step 1: 空哈希直接返回 0。
        if not source_hash:
            return 0

        try:
            # Step 2: 按 doc_hash 过滤；list_images 已按 created_at 升序。
            return len(self._images.list_images(doc_hash=source_hash))
        except Exception as exc:  # noqa: BLE001 - 计数失败降级为 0
            logger.warning("Failed to count images for %s: %s", source_hash, exc)
            return 0

    def _fetch_chunk_ids(self, source_hash: str) -> list[str]:
        """取 Chroma 中某文档的全部向量 ID。

        Args:
            source_hash: 文件 SHA256。

        Returns:
            ID 字符串列表；查询失败时返回空列表。

        Raises:
            无。异常被捕获并记 warning。
        """
        # Step 1: 空哈希没有查询意义。
        if not source_hash:
            return []

        try:
            # Step 2: 只取 ids；显式转 str 防止 Chroma 返回非字符串类型。
            result = self._chroma.collection.get(where={"doc_hash": source_hash}, include=[])
            return [str(identifier) for identifier in (result.get("ids") or [])]
        except Exception as exc:  # noqa: BLE001 - 详情查询降级为空列表
            logger.warning("Failed to fetch chunk ids for %s: %s", source_hash, exc)
            return []

    def _fetch_image_ids(self, source_hash: str) -> list[str]:
        """取 ImageStorage 中某文档的全部图片 ID。

        Args:
            source_hash: 文件 SHA256。

        Returns:
            图片 ID 列表；查询失败时返回空列表。

        Raises:
            无。异常被捕获并记 warning。
        """
        # Step 1: 空哈希没有查询意义。
        if not source_hash:
            return []

        try:
            # Step 2: 复用 list_images 的过滤能力，只保留非空 image_id。
            images = self._images.list_images(doc_hash=source_hash)
            return [
                str(image.get("image_id"))
                for image in images
                if image.get("image_id")
            ]
        except Exception as exc:  # noqa: BLE001 - 详情查询降级为空列表
            logger.warning("Failed to fetch image ids for %s: %s", source_hash, exc)
            return []

    def _resolve_document_hash(
        self,
        source_path: str,
        collection: str,
        source_hash: str | None,
    ) -> str | None:
        """解析文档哈希（入参优先 → 读源文件 → 按路径反查历史记录）。

        Args:
            source_path: 源文件路径。
            collection: collection 名（反查时优先在该集合内匹配）。
            source_hash: 调用方已提供的哈希；非空则直接采用。

        Returns:
            64 位十六进制哈希；显式入参、重算、跨 collection 反查全部失败时返回 None。

        Raises:
            无。所有异常都转换为 None（由调用方生成 "Cannot identify" 错误）。

        Note:
            文件已被删除时无法重算哈希，只能靠 ingestion_history 里记录的路径反查；
            路径比较做 ``resolve + normcase``，兼容 Windows 大小写与 ``..`` 差异。
        """
        # Step 1: 显式传入的哈希最可信，直接用。
        if source_hash:
            return source_hash

        # Step 2: 源文件仍在 → 重新计算（权威且能覆盖"文件被移动后同名"的情况）。
        try:
            return str(self._integrity.compute_sha256(source_path))
        except Exception:  # noqa: BLE001 - 文件缺失/不可读 → 进入路径反查
            pass

        # Step 3: 文件已删 → 在历史记录里按路径反查；先查指定 collection，再查全部。
        target = self._normalize_path(source_path)
        try:
            records = self._integrity.list_processed(collection)
        except Exception:  # noqa: BLE001 - 反查失败等价于"找不到"
            records = []

        for record in records:
            recorded_path = str(record.get("file_path") or "")
            if recorded_path and self._normalize_path(recorded_path) == target:
                return str(record.get("file_hash") or "") or None

        # Step 4: 指定 collection 内没找到时，再跨 collection 兜底一次
        # （文件可能被重新摄取到别的集合，路径反查不应因 collection 不同而失效）。
        if collection is not None:
            try:
                all_records = self._integrity.list_processed()
            except Exception:  # noqa: BLE001
                all_records = []
            for record in all_records:
                recorded_path = str(record.get("file_path") or "")
                if recorded_path and self._normalize_path(recorded_path) == target:
                    return str(record.get("file_hash") or "") or None

        # Step 5: 三步都失败。
        return None

    @staticmethod
    def _normalize_path(path_value: str) -> str:
        """把路径规范化为可比较的字符串（resolve + normcase）。

        Args:
            path_value: 任意路径字符串。

        Returns:
            规范化后的路径字符串；解析失败时退回原始字符串的 normcase 形式。

        Raises:
            无。

        Note:
            Windows 下同一文件可能写成 ``D:\\A\\b.pdf`` 与 ``d:/a/B.PDF``，
            ``normcase`` 统一大小写与分隔符，避免"文件明明删过却反查不到"。
        """
        # Step 1: 尝试 resolve；文件不存在时 resolve 仍可用（strict=False 默认）。
        try:
            return os.path.normcase(str(Path(path_value).expanduser().resolve()))
        except (OSError, ValueError):
            # Step 2: 非法路径退回字符串规范化。
            return os.path.normcase(str(path_value))
