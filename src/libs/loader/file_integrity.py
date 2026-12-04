"""文件完整性检查器：基于 SHA256 的摄取幂等性根基。

为什么存在这个模块
------------------
摄取流水线每次运行都可能面对同一批文件。若每次都重新解析、切分、编码、入库，代价高且
会产生重复数据。本模块用一个 SQLite 表记录"每个文件哈希处理到了哪一步"：

    SHA256(file) ──> ingestion_history(status='success') ──> should_skip()=True ──> 零成本跳过

它同时是"失败可重试"的保障：只有 ``success`` 才会让文件被跳过，``failed`` 记录只是留痕，
下一次仍会重新处理。因此它是 V2 验收项"同文件重复摄取零重复数据"的根基。

它在流水线中的位置
------------------
    IngestionPipeline Stage 1 (integrity) ──> 本模块 ──> Loader / Splitter / ... 全部跳过或继续
    Dashboard DataService.list_documents ──> list_processed() 读取文档清单

设计原则：
- **内容寻址**：以文件内容哈希（而非路径/修改时间）作为主键，文件改名、移动都不会
  导致重复摄取。
- **短连接**：每次操作即连即关。MCP Server 会经 ``asyncio.to_thread`` 并发跑管道，
  长连接跨线程共享会触发 SQLite 的线程限制；短连接 + WAL 是最省心的并发模型。
- **失败可重试**：``should_skip`` 只认 success，failed 记录不会阻止下一次尝试。
- **幂等 upsert**：``mark_success`` 重复调用只会更新一行，且保留首次 ``processed_at``
  （Dashboard 的"处理时间"语义必须是首次时间，而不是最后一次重跑时间）。

注意事项：
- 表结构、索引名、字段名是 Dashboard / DocumentManager / 测试共同依赖的契约，不允许
  改名（规格 8.3.2）。
- WAL 是**数据库文件的持久属性**：只需建库时设置一次，后续短连接自动沿用。
- 时间戳统一 UTC ISO-8601 字符串，按 ``processed_at ASC`` 排序依赖其字典序可比性。
- 本模块的 SHA256 是 **64KB** 分块；PdfLoader 计算同类哈希时用 8KB 分块（规格 8.9
  第 9 条）——两者算的都是全文哈希，结果必然一致，只是分块大小不同，**不要"统一"**。
- 相对路径一律经 :func:`resolve_path` 解析，保证从任意 CWD 启动都写同一个库。
"""

from __future__ import annotations

import hashlib
import sqlite3
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.settings import resolve_path
from src.observability.logger import get_logger

logger = get_logger("modular-rag.libs.loader.integrity")

# 默认数据库位置（相对路径，写盘前经 resolve_path 解析到仓库根）。
DEFAULT_DB_PATH = "data/db/ingestion_history.db"

# 计算 SHA256 时的读取分块大小：64KB。大文件（上百 MB 的 PDF）不能一次性读入内存，
# 而 64KB 是磁盘顺序读的甜点区间，兼顾吞吐与内存占用（规格 8.3.2 明确要求）。
_HASH_CHUNK_SIZE = 65536

# 建表语句：字段名与注释都来自规格 8.3.2，Dashboard / DocumentManager 直接依赖。
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS ingestion_history (
    file_hash    TEXT PRIMARY KEY,   -- SHA256，幂等键
    file_path    TEXT NOT NULL,
    status       TEXT NOT NULL,      -- 'success' | 'failed'
    collection   TEXT,
    error_msg    TEXT,               -- 成功时置 NULL
    processed_at TEXT NOT NULL,      -- 首次时间（UPDATE 保留）
    updated_at   TEXT NOT NULL
)
"""

# 状态索引：should_skip / list_processed 都会按 status 过滤，数据量大时避免全表扫描。
_CREATE_INDEX_SQL = "CREATE INDEX IF NOT EXISTS idx_status ON ingestion_history(status)"


def _utc_now_iso() -> str:
    """返回当前 UTC 时间戳（ISO-8601 字符串）。

    Args:
        无。

    Returns:
        形如 ``2026-01-31T08:00:00.123456+00:00`` 的字符串。

    Raises:
        无。

    Note:
        统一带时区偏移（``+00:00``）而不是 ``utcnow()`` 裸时间：裸时间无法区分时区，
        跨机器/夏令时场景下排序与展示都会出问题。
    """
    # 显式指定 UTC 时区，Python 3.12 起 datetime.utcnow() 已标记为过期用法。
    return datetime.now(timezone.utc).isoformat()


class FileIntegrityChecker(ABC):
    """文件完整性检查器的抽象契约（六方法）。

    职责：以文件内容哈希为键，维护"是否已成功处理"的持久化记录，为摄取提供
    文件级去重与失败重试能力。

    设计原则：
    - **接口最小化**：只暴露流水线与 Dashboard 真正需要的六个动作，实现可替换为
      SQLite / Redis / 远端服务而不影响调用方。
    - **语义清晰**：``should_skip=True`` 只代表"此前成功处理过"，不代表文件当前可读；
      failed 记录一律不阻止重试。

    Attributes:
        无。基类不定义存储形态；实现类自行决定连接、表结构与并发策略。

    Example:
        >>> class AlwaysSkipChecker(FileIntegrityChecker):
        ...     def compute_sha256(self, file_path):
        ...         return "0" * 64
        ...     def should_skip(self, file_hash):
        ...         return True
        ...     def mark_success(self, file_hash, file_path, collection=None):
        ...         return None
        ...     def mark_failed(self, file_hash, file_path, error_msg):
        ...         return None
        ...     def remove_record(self, file_hash):
        ...         return False
        ...     def list_processed(self, collection=None):
        ...         return []
        >>> AlwaysSkipChecker().should_skip("0" * 64)
        True

    Note:
        ``mark_failed`` 存在的意义不是"标记后不再处理"，而是给 Dashboard / 日志留痕；
        若语义改成"失败也跳过"，坏文件将永远无法被修复后的重跑救回来。
    """

    @abstractmethod
    def compute_sha256(self, file_path: str | Path) -> str:
        """计算文件的 SHA256 摘要（64 位小写 hex）。

        Args:
            file_path: 文件路径；相对路径按仓库根解析。

        Returns:
            64 个字符的小写十六进制摘要字符串。

        Raises:
            FileNotFoundError: 文件不存在时。
            OSError: 文件读取失败时（``IOError`` 是它在 Python 3 中的别名）。
        """
        # 抽象方法：具体分块策略由实现决定（SQLite 实现固定 64KB）。
        raise NotImplementedError

    @abstractmethod
    def should_skip(self, file_hash: str) -> bool:
        """判断该文件是否可跳过（此前是否已成功处理）。

        Args:
            file_hash: ``compute_sha256`` 返回的 64 位 hex 摘要。

        Returns:
            True 表示记录状态为 success，可零成本跳过；False 表示需要（重新）处理。

        Raises:
            RuntimeError: 底层存储访问失败时。
        """
        # 抽象方法：只认 success，failed 记录必须返回 False 以允许重试。
        raise NotImplementedError

    @abstractmethod
    def mark_success(
        self, file_hash: str, file_path: str | Path, collection: str | None = None
    ) -> None:
        """写入/更新一条成功记录（幂等 upsert）。

        Args:
            file_hash: 文件 SHA256，主键。
            file_path: 源文件路径，仅用于展示与按路径反查。
            collection: 目标集合名；None 表示未指定集合。

        Returns:
            None。

        Raises:
            RuntimeError: 底层存储访问失败时。

        Note:
            已存在记录时必须**保留首次** ``processed_at``，只更新 ``updated_at``。
        """
        # 抽象方法：唯一性与时间戳保留策略由实现保证。
        raise NotImplementedError

    @abstractmethod
    def mark_failed(self, file_hash: str, file_path: str | Path, error_msg: str) -> None:
        """写入/更新一条失败记录（失败不阻止下次重试）。

        Args:
            file_hash: 文件 SHA256，主键。
            file_path: 源文件路径。
            error_msg: 失败原因（通常是异常字符串）。

        Returns:
            None。

        Raises:
            RuntimeError: 底层存储访问失败时。
        """
        # 抽象方法：失败记录仅留痕，should_skip 不会因它返回 True。
        raise NotImplementedError

    @abstractmethod
    def remove_record(self, file_hash: str) -> bool:
        """删除指定文件的处理记录（用于"删除文档后可重新摄取"）。

        Args:
            file_hash: 文件 SHA256，主键。

        Returns:
            True 表示确实删除了一行；False 表示本就不存在。

        Raises:
            RuntimeError: 底层存储访问失败时。
        """
        # 抽象方法：返回值必须能区分"删掉了"与"本来就没有"。
        raise NotImplementedError

    @abstractmethod
    def list_processed(self, collection: str | None = None) -> list[dict[str, Any]]:
        """列出全部 success 记录，按 ``processed_at`` 升序。

        Args:
            collection: 可选集合过滤；None 表示返回全部集合。

        Returns:
            记录字典列表，每个字典的键固定为 ``file_hash`` / ``file_path`` /
            ``collection`` / ``processed_at`` / ``updated_at``。

        Raises:
            RuntimeError: 底层存储访问失败时。
        """
        # 抽象方法：键名与排序是 Dashboard 的硬契约，不能由实现随意增删。
        raise NotImplementedError


class SQLiteIntegrityChecker(FileIntegrityChecker):
    """基于 SQLite + WAL 的文件完整性检查器实现。

    职责：把摄取历史持久化到 ``data/db/ingestion_history.db``，提供 SHA256 计算、
    成功/失败记录写入、跳过判断与记录删除。

    设计原则：
    - **短连接**：每个方法内部新建连接并 ``finally`` 关闭，MCP Server 的多线程调用
      不会共享同一个 Connection（sqlite3 连接默认禁止跨线程使用）。
    - **WAL 模式**：构建时设置一次，之后跨进程读写（Dashboard 读、pipeline 写）互不
      阻塞，这是规格 14 节的统一约定。
    - **错误归一**：所有 ``sqlite3.Error`` 统一包成 ``RuntimeError``，调用方只需处理
      项目自己的异常体系。
    - **幂等 upsert**：``mark_success`` 先查 ``processed_at`` 再分支，保证重复摄取时
      "首次处理时间"不被覆盖。

    Attributes:
        db_path: 已解析的数据库绝对路径。
        _connection: 预留的持久连接槽位；本实现的短连接策略下通常为 None，仅供
            ``close``/``__del__`` 兜底使用。

    Example:
        >>> checker = SQLiteIntegrityChecker("data/db/ingestion_history.db")
        >>> digest = checker.compute_sha256("README.md")
        >>> checker.mark_success(digest, "README.md", collection="default")
        >>> checker.should_skip(digest)
        True
        >>> checker.remove_record(digest)
        True
        >>> checker.close()

    Note:
        ``mark_failed`` 的 UPDATE 分支**有意不修改** ``collection``：一次失败不该抹掉
        此前归属的集合信息；而 INSERT 分支的 ``collection`` 为 NULL（规格 8.9 第 7 条）。
        这个不对称是规格的既定行为，不是遗漏。
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        """初始化检查器并确保数据库/表/索引存在。

        Args:
            db_path: 数据库路径；None 表示 ``data/db/ingestion_history.db``。
                相对路径经 :func:`resolve_path` 解析到仓库根，绝对路径原样使用。

        Returns:
            无（构造函数返回实例本身）。

        Raises:
            RuntimeError: 建库、建表或设置 WAL 失败时（如磁盘只读、路径被目录占用）。

        Note:
            构造期就建库建表，而不是懒初始化：让配置/权限问题在流水线启动时暴露，
            而不是处理到一半才失败。
        """
        # Step 1: 解析数据库路径——相对路径锚定仓库根，避免 CWD 不同写散到多个位置。
        resolved = db_path if db_path is not None else DEFAULT_DB_PATH
        self.db_path: Path = resolve_path(resolved)

        # Step 2: 连接槽位先置 None；短连接策略下它只在 close() 兜底时有意义。
        self._connection: sqlite3.Connection | None = None

        # Step 3: 确保父目录存在（SQLite 不会自动创建目录），再建库建表。
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_database()

    def _ensure_database(self) -> None:
        """建库、建表、建索引并开启 WAL 模式（幂等）。

        Args:
            无。

        Returns:
            None。

        Raises:
            RuntimeError: 任何 SQL 执行失败时（统一包装 ``sqlite3.Error``）。

        Note:
            ``PRAGMA journal_mode=WAL`` 返回一行结果但不需要读取；WAL 记在数据库文件头，
            之后所有连接自动生效，所以只需在这里设置一次。
        """
        connection: sqlite3.Connection | None = None
        try:
            # Step 1: 建立一次性连接（建库本身也依赖连接）。
            connection = self._connect()

            # Step 2: 用事务包住 DDL：WAL 设置与建表要么一起生效，要么一起回滚。
            with connection:
                # WAL 允许"一写多读"并发，是 Dashboard 与 pipeline 同时访问的前提。
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute(_CREATE_TABLE_SQL)
                connection.execute(_CREATE_INDEX_SQL)
        except sqlite3.Error as exc:
            # Step 3: SQLite 底层错误统一转成项目异常，附带库路径便于定位权限/占用问题。
            raise RuntimeError(
                f"Failed to initialise ingestion history database at '{self.db_path}': {exc}"
            ) from exc
        finally:
            # Step 4: 无论成败都关闭连接；短连接是并发安全的基石。
            if connection is not None:
                connection.close()

    def _connect(self) -> sqlite3.Connection:
        """创建一个新的 SQLite 连接（短生命周期，由调用方负责关闭）。

        Args:
            无。

        Returns:
            新的 :class:`sqlite3.Connection`，``row_factory`` 设为 ``sqlite3.Row``
            以便按列名取值。

        Raises:
            sqlite3.Error: 打开数据库失败时（由调用方统一包装为 RuntimeError）。

        Note:
            ``timeout=30`` 让并发写入遇到锁时等待而不是立刻抛
            ``database is locked``；WAL 下写锁冲突窗口很短，30 秒足够。
        """
        # Step 1: isolation_level 保持默认（Python 的隐式事务），配合 `with connection:` 提交。
        connection = sqlite3.connect(str(self.db_path), timeout=30.0)

        # Step 2: Row 工厂让 `row["status"]` / `dict(row)` 可用，避免依赖列序号。
        connection.row_factory = sqlite3.Row
        return connection

    def compute_sha256(self, file_path: str | Path) -> str:
        """计算文件的 SHA256 摘要（64KB 分块流式读取）。

        Args:
            file_path: 文件路径；相对路径按仓库根解析。

        Returns:
            64 位小写十六进制摘要。

        Raises:
            FileNotFoundError: 文件不存在时。
            OSError: 文件读取失败时（``IOError`` 在 Python 3 是 ``OSError`` 的别名）。

        Note:
            使用 ``iter(lambda: f.read(65536), b"")`` 直到读到空字节串，保证上百 MB 的
            PDF 也只占用 64KB 缓冲，不会把整个文件读进内存。
        """
        # Step 1: 解析路径并做存在性检查，给出比 open() 的 FileNotFoundError 更明确的路径。
        path = resolve_path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        # Step 2: 流式读取并增量更新哈希；任何 IO 异常原样抛出（OSError 语义清晰）。
        hasher = hashlib.sha256()
        try:
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE), b""):
                    hasher.update(chunk)
        except OSError as exc:
            # IOError 在 Python 3 中就是 OSError，这里显式包一层以带上文件路径上下文。
            raise OSError(f"Failed to read file for hashing '{path}': {exc}") from exc

        # Step 3: hexdigest 小写、定长 64，作为主键可直接跨平台比较。
        return hasher.hexdigest()

    def should_skip(self, file_hash: str) -> bool:
        """判断文件是否已成功处理过（仅 success 才可跳过）。

        Args:
            file_hash: 文件 SHA256 摘要。

        Returns:
            True 表示命中 success 记录；False 表示未处理过或上次失败。

        Raises:
            RuntimeError: 查询失败时。

        Note:
            没有记录和记录为 failed 都返回 False——失败必须允许重试。
        """
        connection: sqlite3.Connection | None = None
        try:
            # Step 1: 短连接 + 参数化查询，杜绝 SQL 注入（哈希本身也是外部输入）。
            connection = self._connect()
            row = connection.execute(
                "SELECT status FROM ingestion_history WHERE file_hash = ?", (file_hash,)
            ).fetchone()

            # Step 2: 只有明确的 'success' 才跳过；None / 'failed' 一律返回 False。
            return row is not None and row["status"] == "success"
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to check ingestion status (hash={file_hash}): {exc}") from exc
        finally:
            # Step 3: 无论成功与否都释放连接。
            if connection is not None:
                connection.close()

    def mark_success(
        self, file_hash: str, file_path: str | Path, collection: str | None = None
    ) -> None:
        """写入或更新一条成功记录（保留首次 ``processed_at``）。

        Args:
            file_hash: 文件 SHA256 摘要，主键。
            file_path: 源文件路径，转为字符串存储（展示与按路径反查用）。
            collection: 目标集合名；None 表示未指定集合。

        Returns:
            None。

        Raises:
            RuntimeError: 写入失败时。

        Note:
            存在记录走 UPDATE：只刷新 ``status`` / ``error_msg`` / ``updated_at`` 与
            本次路径、集合，``processed_at`` 保持首建时间——Dashboard 展示的"处理时间"
            因此是首次成功时间，重复摄取不会让它漂移。
        """
        # Step 1: 同一事务内统一时间戳，避免 processed_at 与 updated_at 出现微秒级不一致。
        now = _utc_now_iso()
        normalized_path = str(file_path)
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            with connection:
                # Step 2: 先查首建时间——这是"幂等 upsert 且保留首次时间"的关键分支依据。
                existing = connection.execute(
                    "SELECT processed_at FROM ingestion_history WHERE file_hash = ?",
                    (file_hash,),
                ).fetchone()

                if existing is None:
                    # Step 3a: 首次成功 → INSERT；成功记录的 error_msg 必须为 NULL。
                    connection.execute(
                        """
                        INSERT INTO ingestion_history
                            (file_hash, file_path, status, collection, error_msg,
                             processed_at, updated_at)
                        VALUES (?, ?, 'success', ?, NULL, ?, ?)
                        """,
                        (file_hash, normalized_path, collection, now, now),
                    )
                else:
                    # Step 3b: 已有记录 → UPDATE；processed_at 不在 SET 列表里即被保留。
                    connection.execute(
                        """
                        UPDATE ingestion_history
                        SET file_path = ?, status = 'success', collection = ?,
                            error_msg = NULL, updated_at = ?
                        WHERE file_hash = ?
                        """,
                        (normalized_path, collection, now, file_hash),
                    )
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to mark file success (hash={file_hash}): {exc}") from exc
        finally:
            # Step 4: 短连接必须关闭，否则 WAL 文件会随连接泄漏持续增长。
            if connection is not None:
                connection.close()

    def mark_failed(self, file_hash: str, file_path: str | Path, error_msg: str) -> None:
        """写入或更新一条失败记录（不阻止下次重试）。

        Args:
            file_hash: 文件 SHA256 摘要，主键。
            file_path: 源文件路径。
            error_msg: 失败原因文本。

        Returns:
            None。

        Raises:
            RuntimeError: 写入失败时。

        Note:
            UPDATE 分支**不修改** ``collection``：一次失败不应抹掉此前归属的集合信息；
            INSERT 分支 ``collection`` 固定为 NULL。该不对称是规格 8.9 第 7 条的既定行为。
        """
        # Step 1: 统一时间戳；失败记录的 processed_at 语义是"首次见到该文件的时间"。
        now = _utc_now_iso()
        normalized_path = str(file_path)
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            with connection:
                # Step 2: 同样先判断是否已有记录，决定 UPDATE 还是 INSERT。
                existing = connection.execute(
                    "SELECT processed_at FROM ingestion_history WHERE file_hash = ?",
                    (file_hash,),
                ).fetchone()

                if existing is None:
                    # Step 3a: 首次即失败 → INSERT，collection 无信息故置 NULL。
                    connection.execute(
                        """
                        INSERT INTO ingestion_history
                            (file_hash, file_path, status, collection, error_msg,
                             processed_at, updated_at)
                        VALUES (?, ?, 'failed', NULL, ?, ?, ?)
                        """,
                        (file_hash, normalized_path, error_msg, now, now),
                    )
                else:
                    # Step 3b: UPDATE 分支只刷新路径/状态/错误/更新时间，collection 保持不变。
                    connection.execute(
                        """
                        UPDATE ingestion_history
                        SET file_path = ?, status = 'failed', error_msg = ?, updated_at = ?
                        WHERE file_hash = ?
                        """,
                        (normalized_path, error_msg, now, file_hash),
                    )
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to mark file failure (hash={file_hash}): {exc}") from exc
        finally:
            # Step 4: 释放短连接。
            if connection is not None:
                connection.close()

    def remove_record(self, file_hash: str) -> bool:
        """删除指定文件的处理记录。

        Args:
            file_hash: 文件 SHA256 摘要，主键。

        Returns:
            True 表示删除了一行；False 表示记录本就不存在。

        Raises:
            RuntimeError: 删除失败时。

        Note:
            删除记录后该文件即可被重新摄取（DocumentManager.delete_document 依赖此语义）。
        """
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            with connection:
                # Step 1: 参数化 DELETE，rowcount 是区分"删掉了/本来没有"的唯一可靠依据。
                cursor = connection.execute(
                    "DELETE FROM ingestion_history WHERE file_hash = ?", (file_hash,)
                )
                deleted = cursor.rowcount

            # Step 2: sqlite3 的 rowcount 可能为 -1（未知），只有 >0 才算真正删除。
            return bool(deleted > 0)
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to remove ingestion record (hash={file_hash}): {exc}") from exc
        finally:
            # Step 3: 释放短连接。
            if connection is not None:
                connection.close()

    def list_processed(self, collection: str | None = None) -> list[dict[str, Any]]:
        """列出全部成功记录，按首次处理时间升序。

        Args:
            collection: 可选集合过滤；None 表示不过滤。

        Returns:
            字典列表，键为 ``file_hash`` / ``file_path`` / ``collection`` /
            ``processed_at`` / ``updated_at``。

        Raises:
            RuntimeError: 查询失败时。

        Note:
            只返回 success：failed 记录是排障信息，不是"已入库文档"，不应出现在
            Dashboard 的文档清单里。
        """
        connection: sqlite3.Connection | None = None
        # Step 1: 基础 SQL 固定列顺序与键名，保证返回结构稳定。
        statement = (
            "SELECT file_hash, file_path, collection, processed_at, updated_at "
            "FROM ingestion_history WHERE status = 'success'"
        )
        params: list[Any] = []

        # Step 2: collection 非 None 时追加过滤条件；None 是"全部"而不是"collection IS NULL"。
        if collection is not None:
            statement += " AND collection = ?"
            params.append(collection)

        # Step 3: 按首次处理时间升序——Dashboard 文档列表按摄取先后展示。
        statement += " ORDER BY processed_at ASC"

        try:
            connection = self._connect()
            rows = connection.execute(statement, params).fetchall()

            # Step 4: Row → dict，去掉 sqlite3.Row 的实现细节，返回纯 JSON 可序列化结构。
            return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to list processed files: {exc}") from exc
        finally:
            # Step 5: 释放短连接。
            if connection is not None:
                connection.close()

    def close(self) -> None:
        """关闭可能存在的持久连接（幂等，可重复调用）。

        Args:
            无。

        Returns:
            None。

        Raises:
            无。关闭失败只记 warning——清理阶段的异常不应影响主流程。

        Note:
            本实现的每个操作都用短连接，正常情况下 ``_connection`` 为 None，此方法等价于
            空操作。保留它是为了满足规格 8.3.2 的 ``close()`` 契约，并为将来引入长连接
            （如批量导入优化）留一个统一出口。
        """
        # Step 1: 先摘掉引用再关闭，保证 close() 重入时不会二次关闭同一连接。
        connection = self._connection
        self._connection = None
        if connection is None:
            return

        try:
            connection.close()
        except sqlite3.Error as exc:
            # Step 2: 清理失败只能记录，不能抛出——析构路径上抛异常会被解释器吞掉并告警。
            logger.warning(f"Failed to close ingestion history connection: {exc}")

    def __del__(self) -> None:
        """析构兜底：确保任何遗留连接最终被关闭。

        Args:
            无。

        Returns:
            None。

        Raises:
            无。解释器退出阶段模块全局可能已被清空，因此这里吞掉所有异常。

        Note:
            依赖 ``__del__`` 做资源管理并不可靠（循环引用、解释器退出顺序），
            显式调用 ``close()`` 仍是首选；这里只是最后一道保险。
        """
        # Step 1: 直接调用 close，任何异常都静默——析构期不允许再制造新的错误。
        try:
            self.close()
        except Exception:
            pass
