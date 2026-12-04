"""图片存储与索引：登记图片元数据、提供路径回查与清理（Stage 6c / 检索侧）。

为什么存在这个模块
------------------
PdfLoader 在 Stage 2 已把图片落盘到 ``data/images/{collection}/{doc_hash}/``，但"文件在磁盘上"
不等于"系统知道它属于哪篇文档、哪一页"。检索命中一个 chunk 后要回显图片、删除文档时要
连带清理图片、Dashboard 要按 collection 统计，都需要一份**可查询的图片索引**。
本模块用一张 SQLite 表承担这个职责：它只登记、不搬移文件（文件布局由 Loader 决定）。

它在流水线中的位置
------------------
    PdfLoader（落盘图片） ──> IngestionPipeline Stage 6c ──> ImageStorage.register_image()
    DocumentManager.delete_document() ──> list_images() + delete_image()
    MultimodalAssembler / Dashboard ──> get_image_path() / list_images()

设计原则：
- **短连接**：每次操作新建连接、用完即关（``finally``），跨进程/跨线程都不共享句柄，
  避免 SQLite 句柄泄漏与"database is locked"长事务。
- **WAL**：建库即开 ``journal_mode=WAL``，让 Dashboard 的读与摄取的写可以并发。
- **索引即真相**：文件存在与否不改变登记事实；``delete_image`` 才会同时清行与删文件。
- **容错清理**：文件删除失败静默（可能被其它进程占用），DB 行仍删除，保证下次可重试。

注意事项：
- 图片 ID 由 Loader 按 ``{doc_hash[:8]}_{page}_{seq}`` 生成（页码/序号 1 基），
  本模块不做格式校验，只要求非空。
- ``register_image`` **不复制文件**：它只把"已存在的绝对路径"登记进索引；
  需要"从 bytes/源文件写入图片库"时用 ``save_image``。
"""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.settings import resolve_path
from src.observability.logger import get_logger

logger = get_logger(__name__)

# 默认数据库路径与图片根目录（相对仓库根，经 resolve_path 解析）。
DEFAULT_DB_PATH = "data/db/image_index.db"
DEFAULT_IMAGES_ROOT = "data/images"

# 表结构（规格 9.6.3）：image_id 为主键，INSERT OR REPLACE 天然幂等。
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS image_index (
    image_id   TEXT PRIMARY KEY,
    file_path  TEXT NOT NULL,
    collection TEXT,
    doc_hash   TEXT,
    page_num   INTEGER,
    created_at TEXT NOT NULL
)
"""

# 两个查询索引：Dashboard/检索侧主要按 collection 或 doc_hash 过滤。
_CREATE_INDEX_SQLS = (
    "CREATE INDEX IF NOT EXISTS idx_collection ON image_index(collection)",
    "CREATE INDEX IF NOT EXISTS idx_doc_hash ON image_index(doc_hash)",
)

# list_images 的统一输出列顺序，避免各方法各写一套 SELECT 字段。
_SELECT_COLUMNS = "image_id, file_path, collection, doc_hash, page_num, created_at"


def _utc_now_iso() -> str:
    """返回当前 UTC 时间的 ISO-8601 字符串。

    Args:
        无。

    Returns:
        形如 ``"2026-12-04T07:02:08.123456+00:00"`` 的字符串。

    Raises:
        无。

    Note:
        与 ingestion_history / trace 使用同一时间格式，Dashboard 才能安全地按字符串排序。
    """
    # 统一带时区，避免不同机器本地时区导致的顺序错乱。
    return datetime.now(timezone.utc).isoformat()


class ImageStorage:
    """图片索引（SQLite）与图片文件路径管理。

    Attributes:
        _db_path: ``image_index.db`` 的绝对路径。
        _images_root: 图片根目录绝对路径（``save_image`` 的写入基准）。

    Example:
        >>> storage = ImageStorage(db_path="data/db/image_index.db",
        ...                        images_root="data/images")  # doctest: +SKIP
        >>> path = storage.register_image("ab12_1_1", "/abs/pic.png",  # doctest: +SKIP
        ...                               collection="demo", doc_hash="a"*64, page_num=1)
        >>> storage.image_exists("ab12_1_1")  # doctest: +SKIP
        True

    Note:
        ``list_images`` 的动态 WHERE 只对**非 None** 参数过滤：传 None 表示不过滤，
        而不是"找该字段为 NULL 的记录"。
    """

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        images_root: str | Path = DEFAULT_IMAGES_ROOT,
    ) -> None:
        """解析路径、创建目录并确保表/索引存在。

        Args:
            db_path: SQLite 文件路径；相对路径经 ``resolve_path`` 锚定仓库根。
            images_root: 图片根目录；相对路径同样经 ``resolve_path`` 解析。

        Returns:
            None。

        Raises:
            RuntimeError: 目录创建失败或建库 SQL 执行失败时。

        Note:
            构造期就建表而不是"首次写入时再建"：把 schema 问题暴露在启动阶段，
            而不是等摄取到一半才因为缺表失败。
        """
        # Step 1: 解析路径（CWD 无关），并确保父目录存在。
        self._db_path: Path = resolve_path(db_path)
        self._images_root: Path = resolve_path(images_root)

        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._images_root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(f"Failed to create image storage directories: {exc}") from exc

        # Step 2: 建表 + 建索引（连接内会先开 WAL）。
        self._ensure_database()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """提供一个短生命周期的 SQLite 连接（WAL、自动提交/关闭）。

        Args:
            无。

        Yields:
            已设置 ``row_factory`` 的连接对象。

        Returns:
            无（上下文管理器本身返回 ``contextlib._GeneratorContextManager``）。

        Raises:
            RuntimeError: 任何 ``sqlite3.Error``（统一包装，保留原始异常为 cause）。

        Note:
            ``yield`` 之后的 ``commit`` 只在正常退出时执行；异常路径直接关闭连接
            （未提交事务自动回滚），因此**不要**在 ``with`` 块里吞掉数据库异常。
        """
        # Step 1: 新建连接；row_factory 让结果可按列名访问。
        connection = sqlite3.connect(str(self._db_path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        try:
            # Step 2: 每个连接都声明 WAL（已持久的库会立即返回当前模式）。
            connection.execute("PRAGMA journal_mode=WAL")
            yield connection
            # Step 3: 正常退出才提交。
            connection.commit()
        except sqlite3.Error as exc:
            # Step 4: 数据库错误一律包装为 RuntimeError，并保留原始异常链。
            connection.rollback()
            raise RuntimeError(f"SQLite operation failed on {self._db_path}: {exc}") from exc
        finally:
            # Step 5: 无论成败都关闭，短连接策略的核心。
            connection.close()

    def _ensure_database(self) -> None:
        """创建图片索引表与两个查询索引。

        Args:
            无。

        Returns:
            None。

        Raises:
            RuntimeError: 建表/建索引 SQL 失败时（由 ``_connection`` 包装）。
        """
        # Step 1: 一个连接内完成建表 + 建索引，减少一次 IO。
        with self._connection() as connection:
            connection.execute(_CREATE_TABLE_SQL)
            for index_sql in _CREATE_INDEX_SQLS:
                connection.execute(index_sql)

        # Step 2: 调试日志确认库位置（Dashboard 首次启动时排查很有用）。
        logger.debug("ImageStorage ready at %s", self._db_path)

    def save_image(
        self,
        image_id: str,
        image_data: bytes | Path | str,
        collection: str = "default",
        doc_hash: str | None = None,
        page_num: int | None = None,
        extension: str = "png",
    ) -> str:
        """把图片写入图片库并登记索引（幂等）。

        Args:
            image_id: 图片唯一 ID（非空）。
            image_data: ``bytes`` 直接写盘；``Path``/``str`` 视为源文件并复制。
            collection: 目标 collection，默认 ``"default"``。
            doc_hash: 所属文档哈希（可选）。
            page_num: 页码（可选，1 基）。
            extension: 目标文件扩展名（不含点），默认 ``"png"``。

        Returns:
            写入后的绝对路径字符串。

        Raises:
            ValueError: ``image_id`` 为空，或 ``image_data`` 类型不支持时。
            FileNotFoundError: 源文件不存在时（属于 ``OSError``/``IOError`` 子类）。
            OSError: 写盘/复制失败时（``IOError`` 是它的别名）。
            RuntimeError: SQLite 写入失败时。

        Note:
            ``INSERT OR REPLACE`` 保证同一 ``image_id`` 重复保存不会产生重复行；
            文件本身会被同名覆盖。
        """
        # Step 1: ID 校验——空 ID 会生成 ``.png`` 这种无法回查的文件名。
        if not isinstance(image_id, str) or not image_id.strip():
            raise ValueError("image_id must be a non-empty string")

        # Step 2: 规范化 collection 与扩展名。
        normalized_collection = collection or "default"
        suffix = extension.lstrip(".")

        # Step 3: 目标路径 = images_root/{collection}/{image_id}.{ext}。
        target_dir = self._images_root / normalized_collection
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OSError(f"Failed to create image directory {target_dir}: {exc}") from exc
        target_path = target_dir / f"{image_id}.{suffix}"

        # Step 4: bytes 直写 / 文件复制，两条路径分开处理并统一包装 IO 错误。
        if isinstance(image_data, bytes):
            try:
                target_path.write_bytes(image_data)
            except OSError as exc:
                raise OSError(f"Failed to write image {target_path}: {exc}") from exc
        elif isinstance(image_data, (str, Path)):
            source = Path(image_data).expanduser()
            # Step 4a: 相对源路径同样锚定仓库根，保证与 CWD 无关。
            if not source.is_absolute():
                source = resolve_path(source)
            if not source.is_file():
                raise FileNotFoundError(f"Image source not found: {source}")
            try:
                shutil.copy2(source, target_path)
            except OSError as exc:
                raise OSError(f"Failed to copy image {source} -> {target_path}: {exc}") from exc
        else:
            raise ValueError(
                "image_data must be bytes, Path or str, got "
                f"{type(image_data).__name__}"
            )

        # Step 5: 登记索引（absolutepath）；SQLite 错误由 _connection 包装。
        resolved = str(target_path.resolve())
        self._upsert_row(
            image_id=image_id,
            file_path=resolved,
            collection=normalized_collection,
            doc_hash=doc_hash,
            page_num=page_num,
        )

        # Step 6: 调试日志（不打印图片内容，只记录路径与大小）。
        logger.debug("Image saved: %s -> %s", image_id, resolved)
        return resolved

    def register_image(
        self,
        image_id: str,
        file_path: str | Path,
        collection: str = "default",
        doc_hash: str | None = None,
        page_num: int | None = None,
    ) -> str:
        """登记一张已存在的图片（不复制文件，pipeline Stage 6c 使用）。

        Args:
            image_id: 图片唯一 ID（非空）。
            file_path: 图片文件路径（相对路径经 ``resolve_path`` 解析）。
            collection: 所属 collection，默认 ``"default"``。
            doc_hash: 所属文档哈希（可选）。
            page_num: 页码（可选，1 基）。

        Returns:
            登记后的绝对路径字符串。

        Raises:
            ValueError: ``image_id`` 为空时。
            FileNotFoundError: 图片文件不存在时。
            RuntimeError: SQLite 写入失败时。

        Note:
            只登记不搬移：Loader 的目录布局（含 ``{doc_hash}/`` 子目录）保持不变，
            ImageStorage 的目录约定只约束 ``save_image`` 的写入位置。
        """
        # Step 1: ID 校验（文件路径的校验放在解析之后，报错信息更具体）。
        if not isinstance(image_id, str) or not image_id.strip():
            raise ValueError("image_id must be a non-empty string")

        # Step 2: 解析为绝对路径；相对路径锚定仓库根，避免 CWD 差异。
        path = Path(file_path).expanduser()
        if not path.is_absolute():
            path = resolve_path(path)
        resolved_path = path.resolve()

        # Step 3: 只登记真实存在的文件，避免索引里出现悬空路径。
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Image file not found: {resolved_path}")

        # Step 4: INSERT OR REPLACE 登记（幂等）。
        self._upsert_row(
            image_id=image_id,
            file_path=str(resolved_path),
            collection=collection or "default",
            doc_hash=doc_hash,
            page_num=page_num,
        )

        # Step 5: 返回绝对路径，调用方可直接用于回显/统计。
        return str(resolved_path)

    def get_image_path(self, image_id: str) -> str | None:
        """按图片 ID 查登记的文件路径。

        Args:
            image_id: 图片 ID。

        Returns:
            登记时的绝对路径；不存在时返回 None。

        Raises:
            RuntimeError: SQLite 查询失败时。
        """
        # Step 1: 单行查询即可；不存在返回 None（不抛 KeyError，便于调用方兜底）。
        with self._connection() as connection:
            row = connection.execute(
                "SELECT file_path FROM image_index WHERE image_id = ?", (image_id,)
            ).fetchone()
        return str(row["file_path"]) if row is not None else None

    def image_exists(self, image_id: str) -> bool:
        """判断图片 ID 是否已登记。

        Args:
            image_id: 图片 ID。

        Returns:
            True 表示索引中存在该 ID。

        Raises:
            RuntimeError: SQLite 查询失败时。

        Note:
            只查索引、不查磁盘：文件可能被外部删除，那是 ``get_image_path`` 之后
            调用方该处理的事，索引层不替它做存在性判断。
        """
        # Step 1: SELECT 1 比取整行更省（虽然数据量小，语义也更明确）。
        with self._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM image_index WHERE image_id = ? LIMIT 1", (image_id,)
            ).fetchone()
        return row is not None

    def list_images(
        self, collection: str | None = None, doc_hash: str | None = None
    ) -> list[dict[str, Any]]:
        """按可选条件列出图片，按登记时间升序。

        Args:
            collection: 可选，按 collection 精确过滤；None 表示不过滤。
            doc_hash: 可选，按文档哈希精确过滤；None 表示不过滤。

        Returns:
            ``[{image_id, file_path, collection, doc_hash, page_num, created_at}, ...]``。

        Raises:
            RuntimeError: SQLite 查询失败时。

        Note:
            动态拼接 WHERE 只使用固定列名与占位符参数，不存在 SQL 注入面。
        """
        # Step 1: 按非 None 参数构造 WHERE 子句（None = 不过滤，而不是 IS NULL）。
        clauses: list[str] = []
        parameters: list[Any] = []
        if collection is not None:
            clauses.append("collection = ?")
            parameters.append(collection)
        if doc_hash is not None:
            clauses.append("doc_hash = ?")
            parameters.append(doc_hash)

        sql = f"SELECT {_SELECT_COLUMNS} FROM image_index"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at ASC"

        # Step 2: 执行并转成普通 dict（sqlite3.Row 不便 JSON 序列化）。
        with self._connection() as connection:
            rows = connection.execute(sql, parameters).fetchall()
        return [dict(row) for row in rows]

    def delete_image(self, image_id: str, remove_file: bool = True) -> bool:
        """删除图片登记（可选连带删除磁盘文件）。

        Args:
            image_id: 图片 ID。
            remove_file: 是否删除磁盘文件，默认 True。

        Returns:
            True 表示确实删除了索引行；False 表示该 ID 不存在。

        Raises:
            RuntimeError: SQLite 删除失败时。

        Note:
            文件删除失败只记 debug：文件可能被 Dashboard/其它进程占用，
            索引行已删，下次不会再次登记，残留文件可由运维清理。
        """
        # Step 1: 先查路径（删除后就拿不到了），再删行。
        with self._connection() as connection:
            row = connection.execute(
                "SELECT file_path FROM image_index WHERE image_id = ?", (image_id,)
            ).fetchone()
            if row is None:
                return False
            file_path = str(row["file_path"])
            connection.execute("DELETE FROM image_index WHERE image_id = ?", (image_id,))

        # Step 2: 事务提交后再删文件，避免"文件没了但 DB 回滚"。
        if remove_file and file_path:
            try:
                Path(file_path).unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("Failed to remove image file %s: %s", file_path, exc)

        # Step 3: 记录删除结果。
        logger.debug("Image deleted: %s (file removed=%s)", image_id, remove_file)
        return True

    def get_collection_stats(self, collection: str) -> dict[str, int]:
        """统计某个 collection 的图片数量与总字节数。

        Args:
            collection: collection 名。

        Returns:
            ``{"total_images": int, "total_size_bytes": int}``；缺失文件不计入大小。

        Raises:
            RuntimeError: SQLite 查询失败时。

        Note:
            逐个 ``stat`` 累加而不是 SQL 统计：文件大小不在 DB 里，且文件可能已被
            外部删除，逐个 stat 并跳过缺失项最稳妥。
        """
        # Step 1: 取出该 collection 的全部登记记录。
        images = self.list_images(collection=collection)

        # Step 2: 逐文件累加大小；stat 失败（文件缺失）跳过，不影响计数。
        total_size = 0
        for image in images:
            try:
                total_size += Path(str(image.get("file_path", ""))).stat().st_size
            except OSError:
                continue

        # Step 3: 返回两个指标（Dashboard 的 metric 卡片直接消费）。
        return {"total_images": len(images), "total_size_bytes": total_size}

    def close(self) -> None:
        """释放资源（当前实现为短连接，没有常驻连接需要关闭）。

        Args:
            无。

        Returns:
            None。

        Raises:
            无。

        Note:
            保留该方法是为了与其它存储组件（Pipeline.close / DocumentManager）
            的生命周期接口一致；``__del__`` 也会调用它兜底。
        """
        # 短连接策略下没有可关闭的句柄，这里只做一次调试记录。
        logger.debug("ImageStorage closed (short-lived connections, nothing to release)")

    def __del__(self) -> None:
        """对象销毁时兜底关闭（异常一律吞掉，析构期不允许抛错）。

        Args:
            无。

        Returns:
            None。

        Raises:
            无。
        """
        try:
            self.close()
        except Exception:  # noqa: BLE001 - 析构期不得抛异常
            pass

    def _upsert_row(
        self,
        image_id: str,
        file_path: str,
        collection: str | None,
        doc_hash: str | None,
        page_num: int | None,
    ) -> None:
        """向索引表写入/覆盖一行（内部唯一写入口）。

        Args:
            image_id: 图片 ID（主键）。
            file_path: 绝对路径。
            collection: collection 名。
            doc_hash: 文档哈希。
            page_num: 页码。

        Returns:
            None。

        Raises:
            RuntimeError: SQLite 写入失败时。

        Note:
            ``INSERT OR REPLACE`` 会先删后插，因此 ``created_at`` 每次都会刷新；
            对"重复登记同一图片"来说，这等价于一次"重新确认"，可接受。
        """
        # Step 1: 统一生成 UTC 时间戳。
        created_at = _utc_now_iso()

        # Step 2: 单条 upsert；主键冲突时整行替换（幂等）。
        with self._connection() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO image_index
                    (image_id, file_path, collection, doc_hash, page_num, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (image_id, file_path, collection, doc_hash, page_num, created_at),
            )
