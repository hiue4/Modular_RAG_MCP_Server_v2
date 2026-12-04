"""Dashboard 数据门面：惰性组装四存储并代理 DocumentManager 的读取能力。

为什么存在这个模块
------------------
Data Browser 与 Ingestion Manager 需要"列出集合 / 列出文档 / 读 chunk 正文 / 预览图片 /
删除文档 / 统计 / 一键清空"。这些动作背后是四个异构存储（ChromaDB、BM25 JSON 索引、
ImageStorage SQLite、FileIntegrity SQLite）加一个 :class:`DocumentManager` 编排器。
如果每个页面各自组装，连接与 collection 切换的规则必然分叉；更糟的是导入页面就会
打开数据库。本模块把这份组装收敛成唯一入口，并保证**导入零成本**。

它在流水线中的位置
------------------
    pages/data_browser.py / pages/ingestion_manager.py
        └── DataService ──> VectorStoreFactory / BM25Indexer / ImageStorage / Integrity
                        └──> DocumentManager（跨四存储的文档生命周期）

设计原则：
- **惰性实例化**：构造 DataService 不碰任何存储；第一次取数才 ``_ensure_stores``。
- **collection 变化才重建**：ChromaStore / BM25Indexer 都绑定 collection；切集合必须
  重建，切回来也重建（换回时旧客户端已释放，避免持有过期句柄）。
- **UI 友好**：DocumentManager 的 dataclass 结果统一 ``asdict`` 成 dict，页面不需要
  认识业务 dataclass。
- **异常外抛、页面兜底**：读方法不吞异常；页面用 try/except 转成 ``st.error``，
  这样排障时能看到真实原因，而不是空列表。

注意事项：
- 重依赖（chromadb / ingestion / libs）全部在方法内部导入。其它 agent 并行实现这些
  模块时，本文件仍可独立 import、独立单测。
- ``reset_all()`` 是唯一的全量破坏性操作，步骤与规格 11.2 一一对应，每步独立 try，
  单步失败只记 ``errors`` 不中断后续清理。
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from src.core.settings import Settings, load_settings, resolve_path
from src.observability.logger import get_logger

logger = get_logger("modular-rag.dashboard.data_service")

# 存储相对路径常量：所有路径都经 resolve_path 锚定仓库根（规格 2.4 / 14）。
_BM25_ROOT = "data/db/bm25"
_IMAGE_DB = "data/db/image_index.db"
_IMAGES_ROOT = "data/images"
_INTEGRITY_DB = "data/db/ingestion_history.db"
_TRACES_FILE = "logs/traces.jsonl"


class DataService:
    """Dashboard 的统一数据门面（四存储 + DocumentManager 的惰性代理）。

    职责：
        按需组装 ChromaStore / BM25Indexer / ImageStorage / SQLiteIntegrityChecker，
        组装 DocumentManager，并把所有读取结果转成 dict 供页面直接渲染。

    设计原则：
        - 一个实例只绑定一个当前 collection；切换时重建四件套。
        - 存储连接不跨进程共享，也不做长生命周期缓存（除本实例的一次组装）。
        - 破坏性操作显式暴露（``delete_document`` / ``reset_all``），读取一律只读。

    Attributes:
        _settings: 注入或懒加载的 Settings。
        _collection: 当前四件套绑定的 collection；None 表示尚未组装。
        _chroma: ChromaStore 实例（暴露 ``collection`` 属性的任意后端）。
        _bm25: BM25Indexer 实例。
        _images: ImageStorage 实例。
        _integrity: SQLiteIntegrityChecker 实例。
        _document_manager: DocumentManager 实例。

    Example:
        >>> service = DataService()
        >>> isinstance(service.list_collections(), list)
        True

    Note:
        组装失败（例如 ChromaDB 目录不可写）时异常直接外抛；页面负责展示错误并继续
        渲染其它区块，绝不允许一个坏存储拖垮整页。
    """

    def __init__(self, settings: Settings | None = None) -> None:
        """初始化门面（不连接任何存储）。

        Args:
            settings: 可选注入的 Settings；None 表示首次取数时从
                ``config/settings.yaml`` 懒加载。

        Returns:
            None。

        Raises:
            无。
        """
        self._settings: Settings | None = settings
        self._collection: str | None = None
        self._chroma: Any = None
        self._bm25: Any = None
        self._images: Any = None
        self._integrity: Any = None
        self._document_manager: Any = None

    @property
    def settings(self) -> Settings:
        """返回当前 Settings（必要时加载）。

        Args:
            无。

        Returns:
            校验通过的 frozen Settings。

        Raises:
            SettingsError: 配置文件缺失或非法时（由 load_settings 抛出）。

        Note:
            页面在渲染开始处调用一次即可；服务内部复用同一对象。
        """
        # Step 1: 首次访问才读盘，之后复用。
        if self._settings is None:
            self._settings = load_settings()
        return self._settings

    # ------------------------------------------------------------------
    # 四存储惰性组装
    # ------------------------------------------------------------------

    def _ensure_stores(self, collection: str) -> Any:
        """确保四存储与 DocumentManager 已按指定 collection 组装。

        Args:
            collection: 目标 collection 名；空串按 ``"default"`` 处理。

        Returns:
            当前可用的 DocumentManager 实例。

        Raises:
            RuntimeError: 依赖模块缺失或任一存储构造失败时（附原始错误）。
            Exception: 底层存储构造异常原样外抛，页面负责展示。

        Note:
            只有 collection 与上次不同才重建。重建前会关闭旧 SQLite 连接，避免
            Windows 上文件句柄未释放导致后续删除/重建失败。
        """
        # Step 1: 规范化 collection，空值不能传给 Chroma（会创建空名集合）。
        target = (collection or "default").strip() or "default"

        # Step 2: 同一集合且已组装完成 → 直接复用，页面 rerun 不重复开库。
        if self._document_manager is not None and self._collection == target:
            return self._document_manager

        # Step 3: 切集合前先释放旧连接；失败只记日志（旧连接可能本就没有 close）。
        self._close_stores()

        try:
            # Step 4: 重依赖全部在此处导入——并行开发期这些模块可能尚不存在。
            from src.ingestion.document_manager import DocumentManager
            from src.ingestion.storage.bm25_indexer import BM25Indexer
            from src.ingestion.storage.image_storage import ImageStorage
            from src.libs.loader.file_integrity import SQLiteIntegrityChecker
            from src.libs.vector_store import VectorStoreFactory

            settings = self.settings

            # Step 5: 向量库绑定 collection；工厂按 settings.vector_store.provider 路由。
            chroma = VectorStoreFactory.create(settings, collection_name=target)

            # Step 6: BM25 索引目录按 collection 隔离（规格 14 的存储布局）。
            bm25 = BM25Indexer(index_dir=resolve_path(f"{_BM25_ROOT}/{target}"))

            # Step 7: 图片索引与文件根与 collection 无关（表内自带 collection 列）。
            images = ImageStorage(
                db_path=resolve_path(_IMAGE_DB),
                images_root=resolve_path(_IMAGES_ROOT),
            )

            # Step 8: 摄取历史库是文件级 SHA256 去重表，全局唯一。
            integrity = SQLiteIntegrityChecker(db_path=resolve_path(_INTEGRITY_DB))

            # Step 9: 四存储构造注入，组装出跨存储的文档管理器。
            manager = DocumentManager(
                chroma_store=chroma,
                bm25_indexer=bm25,
                image_storage=images,
                file_integrity=integrity,
            )
        except Exception as exc:
            logger.error("Failed to assemble stores for collection %s: %s", target, exc)
            raise RuntimeError(f"Failed to assemble stores for '{target}': {exc}") from exc

        # Step 10: 全部成功后才写缓存，避免半成品状态被后续调用复用。
        self._collection = target
        self._chroma = chroma
        self._bm25 = bm25
        self._images = images
        self._integrity = integrity
        self._document_manager = manager
        return self._document_manager

    def _close_stores(self) -> None:
        """关闭并丢弃当前四存储引用（忽略所有关闭异常）。

        Args:
            无。

        Returns:
            None。

        Raises:
            无。每个 ``close()`` 调用独立 try，单个失败不影响其余释放。

        Note:
            ImageStorage / SQLiteIntegrityChecker 持有短连接；不释放时 Windows 上
            ``reset_all`` 删除 db 文件会报"另一个程序正在使用此文件"。
        """
        # Step 1: 逐个关闭；不假设每个存储都实现了 close()。
        for store in (self._images, self._integrity, self._bm25, self._chroma):
            close = getattr(store, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # pragma: no cover - 关闭失败不应影响调用方
                    logger.debug("Ignoring close() failure: %s", exc)

        # Step 2: 清空引用与 collection 标记，下次取数会重新组装。
        self._chroma = None
        self._bm25 = None
        self._images = None
        self._integrity = None
        self._document_manager = None
        self._collection = None

    # ------------------------------------------------------------------
    # 集合枚举
    # ------------------------------------------------------------------

    @staticmethod
    def _get_chroma_client(persist_directory: Path) -> Any:
        """创建（或复用）项目统一配置的 Chroma 持久化客户端。

        Args:
            persist_directory: Chroma 持久化目录（绝对路径）。

        Returns:
            ``chromadb.PersistentClient`` 实例。

        Raises:
            Exception: chromadb 不可用或目录不可写时（由调用方决定降级策略）。

        Note:
            **必须**与 ChromaStore 使用完全相同的 ``ChromaSettings``
            （``anonymized_telemetry=False, allow_reset=True``）：ChromaDB 对同一路径
            只允许一种 settings，二者不一致会抛 "An instance of Chroma already exists
            ... with different settings"。Dashboard 与检索链路跑在同一进程时这条
            约束一定会被触发，所以这里是硬性要求而不是优化。
        """
        # Step 1: 惰性导入 Chroma 与其配置类型。
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        # Step 2: 目录先行创建——PersistentClient 不会自动建父目录。
        persist_directory.mkdir(parents=True, exist_ok=True)

        # Step 3: 使用与 ChromaStore 一致的 settings，命中其进程级共享 client。
        return chromadb.PersistentClient(
            path=str(persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )

    def list_collections(self) -> list[str]:
        """枚举 Chroma 持久化目录中的全部 collection（排序）。

        Args:
            无。

        Returns:
            collection 名列表（升序去重）；枚举失败或没有任何集合时返回 ``["default"]``。

        Raises:
            无。所有异常降级为 debug 日志 + ``["default"]``。

        Note:
            用裸 ``chromadb.PersistentClient`` 而不是 ChromaStore：枚举时不需要绑定
            某个具体 collection，也避免为了看列表先构造一整套检索组件。
        """
        try:
            persist_dir = resolve_path(self.settings.vector_store.persist_directory)
            client = self._get_chroma_client(persist_dir)

            names: list[str] = []
            # Step 1: chromadb 新版返回 Collection 对象，旧版返回 str，两种都兼容。
            for item in client.list_collections():
                name = getattr(item, "name", None)
                names.append(str(name if name is not None else item))
        except Exception as exc:
            logger.debug("Failed to enumerate collections, fallback to default: %s", exc)
            return ["default"]

        # Step 2: 去重 + 升序，保证下拉框顺序稳定。
        ordered = sorted(set(names))
        # Step 3: 完全没有集合时给一个可操作的默认值，页面即可正常渲染。
        return ordered or ["default"]

    def get_collection_chunk_counts(self) -> dict[str, int]:
        """统计每个 collection 的 chunk 数（Overview 首屏用）。

        Args:
            无。

        Returns:
            ``{collection_name: chunk_count}``；任何异常返回空 dict。

        Raises:
            无。单个 collection 计数失败记 0，不中断其它集合。

        Note:
            与 :meth:`list_collections` 共用同一个 Chroma 客户端配置，避免同进程
            settings 冲突；调用方（Overview）只需降级成 warning。
        """
        try:
            # Step 1: 取统一配置的 client。
            persist_dir = resolve_path(self.settings.vector_store.persist_directory)
            client = self._get_chroma_client(persist_dir)

            stats: dict[str, int] = {}
            # Step 2: 逐 collection count()；单个失败不影响整体。
            for item in client.list_collections():
                name = str(getattr(item, "name", None) or item)
                try:
                    stats[name] = int(client.get_collection(name).count())
                except Exception as exc:  # pragma: no cover - 依赖 Chroma 内部状态
                    logger.debug("Failed to count collection %s: %s", name, exc)
                    stats[name] = 0
            return stats
        except Exception as exc:
            logger.debug("Failed to compute collection chunk counts: %s", exc)
            return {}

    # ------------------------------------------------------------------
    # 文档 / chunk / 图片读取
    # ------------------------------------------------------------------

    def list_documents(self, collection: str = "default") -> list[dict[str, Any]]:
        """列出指定 collection 下的文档（DocumentInfo 转 dict）。

        Args:
            collection: 目标 collection，缺省 ``"default"``。

        Returns:
            dict 列表，每项含 ``source_path / source_hash / collection /
            chunk_count / image_count / processed_at``；无文档返回 ``[]``。

        Raises:
            RuntimeError: 四存储组装失败时。
            Exception: DocumentManager 内部异常原样外抛，页面负责展示。

        Note:
            ``asdict`` 化让页面可以直接 ``doc["source_hash"]``，无需导入业务 dataclass。
        """
        # Step 1: 确保当前 collection 的四件套就绪。
        manager = self._ensure_stores(collection)
        # Step 2: 取业务 dataclass 并转 dict。
        documents = manager.list_documents(collection or "default")
        return [self._as_dict(item) for item in documents]

    def get_document_detail(
        self, doc_id: str, collection: str = "default"
    ) -> dict[str, Any] | None:
        """按文档哈希读取详情。

        Args:
            doc_id: 文档 SHA256（file_hash）。
            collection: 目标 collection，缺省 ``"default"``。

        Returns:
            详情 dict（DocumentDetail 的 asdict）；未找到返回 None。

        Raises:
            RuntimeError: 四存储组装失败时。
            Exception: DocumentManager 内部异常原样外抛。
        """
        # Step 1: 确保存储就绪（detail 内部会全量匹配，不需要 collection 下推）。
        manager = self._ensure_stores(collection)
        detail = manager.get_document_detail(doc_id)
        # Step 2: 未命中返回 None，由页面决定提示文案。
        return None if detail is None else self._as_dict(detail)

    def get_chunks(self, source_hash: str, collection: str = "default") -> list[dict[str, Any]]:
        """读取某文档的全部 chunk（直接走 Chroma where 查询）。

        Args:
            source_hash: 文档 SHA256，对应 Chroma metadata 的 ``doc_hash``。
            collection: 目标 collection，缺省 ``"default"``。

        Returns:
            chunk 列表，每项 ``{"chunk_id", "text", "metadata", "char_len"}``，
            按 metadata 的 ``chunk_index`` 升序（缺失按 0）。

        Raises:
            RuntimeError: 当前后端未暴露 ``collection`` 属性，或存储组装失败时。

        Note:
            规格 11.2 明确要求**直接**调用 ``chroma.collection.get(where=...)``：
            BaseVectorStore 没有全量读取接口，强行加会破坏抽象层最小契约。
        """
        # Step 1: 确保 ChromaStore 就绪。
        self._ensure_stores(collection)

        # Step 2: 后端必须暴露底层 collection 句柄，否则无法按 metadata 过滤。
        chroma_collection = getattr(self._chroma, "collection", None)
        if chroma_collection is None:
            raise RuntimeError("Vector store does not expose a 'collection' handle")

        # Step 3: 只取正文与 metadata；ids 由 Chroma 恒返回，不需要也不能写进 include。
        raw = chroma_collection.get(
            where={"doc_hash": source_hash},
            include=["documents", "metadatas"],
        )

        ids = list(raw.get("ids") or [])
        documents = list(raw.get("documents") or [])
        metadatas = list(raw.get("metadatas") or [])

        chunks: list[dict[str, Any]] = []
        # Step 4: 三个平行数组按索引对齐；任一数组短了就用安全默认值补齐。
        for index, chunk_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) else {}
            text = documents[index] if index < len(documents) else ""
            metadata = metadata if isinstance(metadata, dict) else {}
            text_value = "" if text is None else str(text)
            chunks.append(
                {
                    "chunk_id": str(chunk_id),
                    "text": text_value,
                    "metadata": metadata,
                    "char_len": len(text_value),
                }
            )

        # Step 5: 按 chunk_index 排序；非法值回退 0，保证顺序稳定且不会抛错。
        def _chunk_index(item: dict[str, Any]) -> int:
            """提取排序用的 chunk 序号（内部辅助）。

            Args:
                item: :meth:`get_chunks` 产出的单个 chunk dict。

            Returns:
                整数序号；缺失或非法时返回 0。

            Raises:
                无。
            """
            try:
                return int(item.get("metadata", {}).get("chunk_index", 0))
            except (TypeError, ValueError):
                return 0

        chunks.sort(key=_chunk_index)
        return chunks

    def get_images(
        self, source_hash: str, collection: str = "default"
    ) -> list[dict[str, Any]]:
        """读取某文档关联的图片索引行。

        Args:
            source_hash: 文档 SHA256（``doc_hash``）。
            collection: 目标 collection（确保存储按该集合组装）。

        Returns:
            ImageStorage 返回的 dict 列表（``image_id / file_path / page_num ...``）。

        Raises:
            RuntimeError: 四存储组装失败时。
        """
        # Step 1: 确保存储就绪（ImageStorage 自身与 collection 无关，但组装保持一致）。
        self._ensure_stores(collection)
        # Step 2: 委托 ImageStorage 按 doc_hash 过滤，缺失时返回空列表。
        return list(self._images.list_images(doc_hash=source_hash) or [])

    def delete_document(
        self,
        source_path: str,
        collection: str = "default",
        source_hash: str | None = None,
    ) -> dict[str, Any]:
        """删除文档在四存储中的全部痕迹。

        Args:
            source_path: 文档原始路径（用于在源文件已删时反查哈希）。
            collection: 目标 collection，缺省 ``"default"``。
            source_hash: 已知的文档哈希；None 时由 DocumentManager 计算/反查。

        Returns:
            DeleteResult 的 asdict：``success / chunks_deleted / bm25_removed /
            images_deleted / integrity_removed / errors``。

        Raises:
            RuntimeError: 四存储组装失败时。
            Exception: DocumentManager 内部未捕获异常原样外抛。
        """
        # Step 1: 确保存储就绪。
        manager = self._ensure_stores(collection)
        # Step 2: 委托 DocumentManager 按"Chroma → BM25 → 图片 → 完整性记录"顺序删除。
        result = manager.delete_document(
            source_path=source_path,
            collection=collection or "default",
            source_hash=source_hash,
        )
        return self._as_dict(result)

    def get_collection_stats(self, collection: str = "default") -> dict[str, Any]:
        """读取单个 collection 的统计聚合。

        Args:
            collection: 目标 collection，缺省 ``"default"``。

        Returns:
            CollectionStats 的 asdict：``collection / document_count / chunk_count /
            image_count``。

        Raises:
            RuntimeError: 四存储组装失败时。
            Exception: DocumentManager 内部异常原样外抛。
        """
        # Step 1: 确保存储就绪。
        manager = self._ensure_stores(collection)
        # Step 2: 业务侧聚合（逐文档求和），转 dict 供页面取字段。
        stats = manager.get_collection_stats(collection or "default")
        return self._as_dict(stats)

    # ------------------------------------------------------------------
    # Danger Zone：全量重置
    # ------------------------------------------------------------------

    def reset_all(self) -> dict[str, Any]:
        """清空 Dashboard 可见的全部数据（Danger Zone 后端）。

        Args:
            无。

        Returns:
            summary dict：
                - ``collections_deleted``: 成功删除的 Chroma collection 数；
                - ``bm25_cleared`` / ``images_cleared`` / ``ingestion_history_cleared``
                  / ``traces_cleared``: 对应步骤是否成功；
                - ``errors``: 失败步骤的错误信息列表（空表示全部成功）。

        Raises:
            无。六个步骤各自 try/except，单步失败只记录到 ``errors``。

        Note:
            步骤严格对齐规格 11.2：① 删全部 Chroma collections；② 重建 BM25 根目录；
            ③ 删图片索引库 + 重建图片目录；④ 删摄取历史库；⑤ 删 trace 文件；
            ⑥ 重置内部缓存。Chroma 持久化目录本身保留（只删 collection）。
        """
        summary: dict[str, Any] = {
            "collections_deleted": 0,
            "bm25_cleared": False,
            "images_cleared": False,
            "ingestion_history_cleared": False,
            "traces_cleared": False,
            "errors": [],
        }
        errors: list[str] = summary["errors"]

        # Step 0: 先释放 SQLite 连接，否则 Windows 上后续 unlink 会被占用。
        self._close_stores()

        try:
            settings = self.settings
        except Exception as exc:
            errors.append(f"settings: {exc}")
            return summary

        # Step 1: 删除全部 Chroma collections（保留持久化目录本身）。
        try:
            summary["collections_deleted"] = self._delete_all_collections(settings)
        except Exception as exc:
            errors.append(f"chroma: {exc}")

        # Step 2: 删除 BM25 索引根目录并重建空目录。
        try:
            bm25_root = resolve_path(_BM25_ROOT)
            if bm25_root.exists():
                shutil.rmtree(bm25_root)
            bm25_root.mkdir(parents=True, exist_ok=True)
            summary["bm25_cleared"] = True
        except Exception as exc:
            errors.append(f"bm25: {exc}")

        # Step 3: 删除图片索引库 + 图片文件根目录，再重建空目录。
        try:
            self._remove_sqlite_files(resolve_path(_IMAGE_DB))
            images_root = resolve_path(_IMAGES_ROOT)
            if images_root.exists():
                shutil.rmtree(images_root)
            images_root.mkdir(parents=True, exist_ok=True)
            summary["images_cleared"] = True
        except Exception as exc:
            errors.append(f"images: {exc}")

        # Step 4: 删除摄取历史库（含 WAL/SHM 伴生文件），使文件可重新摄取。
        try:
            self._remove_sqlite_files(resolve_path(_INTEGRITY_DB))
            summary["ingestion_history_cleared"] = True
        except Exception as exc:
            errors.append(f"ingestion_history: {exc}")

        # Step 5: 删除 trace 文件；下次采集会由 TraceCollector 自动重建。
        try:
            traces_path = resolve_path(_TRACES_FILE)
            traces_path.unlink(missing_ok=True)
            summary["traces_cleared"] = True
        except Exception as exc:
            errors.append(f"traces: {exc}")

        # Step 6: 重置内部缓存（_close_stores 已清，这里再兜底一次并记日志）。
        self._close_stores()
        logger.info("Dashboard data reset finished: %s", summary)
        return summary

    def _delete_all_collections(self, settings: Settings) -> int:
        """删除 Chroma 持久化目录下的全部 collection。

        Args:
            settings: 用于解析 ``persist_directory`` 的配置对象。

        Returns:
            成功删除的 collection 数量。

        Raises:
            Exception: 客户端创建或删除失败时向上抛出，由 :meth:`reset_all` 记录。

        Note:
            逐个删除并独立计数；单个 collection 删除失败会让整个方法抛出，
            由调用方把错误写进 ``errors``（规格要求的是"删全部"，不是尽力而为）。
        """
        # Step 1: 惰性导入，避免模块导入期加载 Chroma。
        persist_dir = resolve_path(settings.vector_store.persist_directory)
        client = self._get_chroma_client(persist_dir)

        # Step 2: 先枚举再删除（边遍历边删在部分版本上不安全）。
        names: list[str] = []
        for item in client.list_collections():
            name = getattr(item, "name", None)
            names.append(str(name if name is not None else item))

        # Step 3: 逐个删除；任何失败都会中止并抛给 reset_all 记录。
        deleted = 0
        for name in names:
            client.delete_collection(name)
            deleted += 1
        return deleted

    @staticmethod
    def _remove_sqlite_files(db_path: Path) -> None:
        """删除 SQLite 主库及 WAL/SHM 伴生文件。

        Args:
            db_path: 主库绝对路径。

        Returns:
            None。

        Raises:
            OSError: 文件存在且无权限删除时（由 :meth:`reset_all` 捕获记录）。

        Note:
            WAL 模式下数据可能只在 ``-wal`` 文件里；只删主库会留下"幽灵数据"。
        """
        # Step 1: 主库 + 两个伴生文件一起删；missing_ok 容忍从未创建过。
        for candidate in (
            db_path,
            Path(f"{db_path}-wal"),
            Path(f"{db_path}-shm"),
        ):
            candidate.unlink(missing_ok=True)

    @staticmethod
    def _as_dict(value: Any) -> dict[str, Any]:
        """把业务 dataclass / dict / 普通对象统一转成 dict。

        Args:
            value: DocumentManager 返回的 dataclass 实例、dict 或任意对象。

        Returns:
            dict；无法识别时返回 ``{"value": value}``，保证页面不会因类型崩溃。

        Raises:
            无。
        """
        # Step 1: 已经是 dict 直接浅拷贝，避免调用方修改内部缓存。
        if isinstance(value, dict):
            return dict(value)
        # Step 2: dataclass（DocumentInfo / DeleteResult / CollectionStats）走 asdict。
        if is_dataclass(value) and not isinstance(value, type):
            return asdict(value)
        # Step 3: 其它对象尝试 vars()，失败则包一层。
        if hasattr(value, "__dict__"):
            return dict(vars(value))
        return {"value": value}
