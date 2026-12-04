"""向量写入器：把 chunk + 稠密向量组装成记录并写入向量库（Stage 6a）。

为什么存在这个模块
------------------
向量库的记录需要四样东西：稳定 ID、向量、可过滤的 metadata、可回显的正文。本模块
是唯一知道"如何把这些组装成一条记录"的地方：ID 算法、正文冗余、metadata 校验都在这里，
``VectorStoreFactory`` 只负责"写到哪个后端"。把组装与写入分离，换 Chroma/其它后端时
本模块无需改动。

它在流水线中的位置
------------------
    List[Chunk] + List[vector] ──VectorUpserter.upsert()──> List[vector_id]
                │                                              │
                │                                              ├─> pipeline 用它覆写 BM25 的 chunk_id
                └─ metadata 冗余 text/chunk_id ────────────────┴─> SparseRetriever.get_by_ids 回查正文

设计原则：
- **幂等**：同一 chunk（内容未变）重复 upsert 得到同一 ID，Chroma 按 ID 覆盖写。
- **自然版本化**：ID 含 transform 后正文的哈希，Refiner 改了文本就会生成新 ID，
  旧向量留在库里可追溯，新向量成为当前版本。
- **fail-fast**：缺 ``source_path`` / ``chunk_index`` 直接报错——这两项是引用生成与
  节点定位的锚点，写进去再发现就晚了。

注意事项（**两套 ID 不是同一个东西，务必区分**）：
- ``Chunk.id``（9.3）＝ ``{doc_id}_{chunk_index:04d}_{sha256(原始文本)[:8]}``，
  它标识"文档切分出来的第 N 块"，在 Transform 前后保持稳定，是 chunk 的身份。
- ``vector_id``（本节）＝ ``{sha256(source_path)[:8]}_{chunk_index:04d}_{sha256(transform 后文本)[:8]}``，
  它标识"某个源文件的第 N 块在**当前文本版本**下的存储条目"。
- 两者算法不同源、用途不同：``Chunk.id`` 用于追踪与幂等语义描述，
  ``vector_id`` 才是 Chroma 主键，也是 BM25 postings 的 chunk_id。若把二者混用，
  Refiner 改文后"同 ID 覆盖"会让版本化失效；若根本不区分，检索回查会拿错主键。
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

from src.core.settings import Settings
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk, Metadata
from src.libs.vector_store import VectorStoreFactory
from src.observability.logger import get_logger

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查期需要
    from src.libs.vector_store import BaseVectorStore

logger = get_logger(__name__)


class VectorUpserter:
    """把 chunk/vector 组装为向量库记录并批量 upsert。

    Attributes:
        _settings: 全量配置（供工厂路由后端）。
        _collection_name: 目标 collection 名。
        _vector_store: 已构造的向量库实例（``BaseVectorStore`` 实现）。

    Example:
        >>> upserter = VectorUpserter(settings, collection_name="papers")  # doctest: +SKIP
        >>> ids = upserter.upsert(chunks, vectors, trace)  # doctest: +SKIP
        >>> len(ids) == len(chunks)  # doctest: +SKIP
        True

    Note:
        记录 metadata 会**冗余** ``text`` 与 ``chunk_id``：稠密检索命中后无需再查
        document 列即可回显正文；这也是 ``SparseRetriever`` 回查时依赖的键。
    """

    def __init__(self, settings: Settings, collection_name: str = "default") -> None:
        """构造目标后端（Chroma 等）并保存 collection 名。

        Args:
            settings: 全量配置；``vector_store`` 段决定 provider 与持久化目录。
            collection_name: 目标 collection 名，默认 ``"default"``。

        Returns:
            None。

        Raises:
            RuntimeError: 工厂无法创建后端时（缺依赖/目录不可写，由工厂包装）。
        """
        # Step 1: 保存配置与 collection 名，供日志与属性访问。
        self._settings: Settings = settings
        self._collection_name: str = collection_name

        # Step 2: 依赖注入式创建后端；工厂内部处理 persist_directory 解析与并发防护。
        self._vector_store: BaseVectorStore = VectorStoreFactory.create(
            settings, collection_name=collection_name
        )

    @property
    def collection_name(self) -> str:
        """返回目标 collection 名。

        Args:
            无。

        Returns:
            collection 名字符串。

        Raises:
            无。
        """
        # 供 pipeline 写 trace 与 DocumentManager 排查时使用。
        return self._collection_name

    @property
    def vector_store(self) -> BaseVectorStore:
        """返回底层向量库实例（只读用途）。

        Args:
            无。

        Returns:
            ``BaseVectorStore`` 实现。

        Raises:
            无。
        """
        # 暴露只读句柄，便于测试与上层做统计查询；写入仍应走 upsert。
        return self._vector_store

    def upsert(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        trace: TraceContext | None = None,
    ) -> list[str]:
        """组装记录并写入向量库。

        Args:
            chunks: 待写入的 chunk 列表（Transform 之后的版本）。
            vectors: 与 ``chunks`` **等长**的稠密向量列表。
            trace: 可选链路追踪上下文，透传给后端 ``upsert``。

        Returns:
            与 ``chunks`` 等长的 ``vector_id`` 列表（顺序一致）。

        Raises:
            ValueError: 输入为空、长度不相等、向量为空、metadata 缺
                ``source_path`` / ``chunk_index`` 时。
            RuntimeError: 底层 ``vector_store.upsert`` 失败时（已包装原始异常）。

        Note:
            ID 里的 ``content_hash`` 基于 **transform 之后**的 ``chunk.text``：
            清洗/增强改了正文就会得到新 ID，这是"自然版本化"的实现方式；
            而 ``chunk_index`` 保证同一文档内位置不同则 ID 必然不同。
        """
        # Step 1: 长度校验——两列表错位是最危险的输入错误，必须在组装前拦住。
        if not chunks or not vectors:
            raise ValueError("VectorUpserter.upsert requires non-empty chunks and vectors")
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks/vectors length mismatch: {len(chunks)} vs {len(vectors)}"
            )

        records: list[dict[str, Any]] = []
        vector_ids: list[str] = []

        # Step 2: 逐条组装；任何一条 metadata 不合法都直接失败（不做部分写入）。
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            # Step 2a: metadata 必填项校验——source_path 是引用/删除锚点，chunk_index 是定位。
            source_path = chunk.metadata.get("source_path")
            chunk_index = chunk.metadata.get("chunk_index")
            if not source_path:
                raise ValueError(
                    f"Chunk at index {index} (id={chunk.id!r}) missing metadata['source_path']"
                )
            if chunk_index is None:
                raise ValueError(
                    f"Chunk at index {index} (id={chunk.id!r}) missing metadata['chunk_index']"
                )

            # Step 2b: 向量非空校验——Chroma 不接受空向量，提前给出语义化错误。
            if not isinstance(vector, list) or not vector:
                raise ValueError(f"Empty or invalid vector for chunk index {index}")

            # Step 2c: 计算存储 ID（与 Chunk.id 不同源，见模块 docstring 的长说明）。
            vector_id = self._generate_vector_id(str(source_path), int(chunk_index), chunk.text)
            vector_ids.append(vector_id)

            # Step 2d: metadata 冗余正文与 chunk_id——检索命中后可直接回显/回查。
            metadata: Metadata = {
                **chunk.metadata,
                "text": chunk.text,
                "chunk_id": vector_id,
            }
            records.append({"id": vector_id, "vector": vector, "metadata": metadata})

        # Step 3: 单次 upsert 提交全部记录（减少 round trip）；后端异常统一包装。
        try:
            self._vector_store.upsert(records, trace=trace)
        except Exception as exc:  # noqa: BLE001 - 统一包装为存储失败
            raise RuntimeError(
                f"Failed to upsert {len(records)} records into collection "
                f"{self._collection_name!r}: {exc}"
            ) from exc

        # Step 4: 记录条数与 collection，便于对账 Chroma 的 count。
        logger.info(
            "VectorUpserter upserted %d records into collection %s",
            len(records),
            self._collection_name,
        )
        return vector_ids

    def upsert_batch(
        self,
        batches: list[tuple[list[Chunk], list[list[float]]]],
        trace: TraceContext | None = None,
    ) -> list[str]:
        """把多批 ``(chunks, vectors)`` 展平后单次 upsert。

        Args:
            batches: ``[(chunks, vectors), ...]`` 的批次列表。
            trace: 可选链路追踪上下文，透传给底层 ``upsert``。

        Returns:
            展平顺序下的 ``vector_id`` 列表。

        Raises:
            ValueError: ``batches`` 为空，或任一批长度不匹配时（由 ``upsert`` 抛出）。

        Note:
            适用于调用方已按批编码、但希望只做一次网络 round trip 的场景；
            pipeline 当前使用单次 ``upsert``（分块/编码已在前序阶段完成）。
        """
        # Step 1: 空批次是调用方错误，直接报错。
        if not batches:
            raise ValueError("VectorUpserter.upsert_batch requires at least one batch")

        # Step 2: 展平成两个平行列表，保持批次内与批次间的相对顺序。
        all_chunks: list[Chunk] = []
        all_vectors: list[list[float]] = []
        for chunks, vectors in batches:
            all_chunks.extend(chunks)
            all_vectors.extend(vectors)

        # Step 3: 复用单次 upsert（它内部会做长度与 metadata 校验）。
        return self.upsert(all_chunks, all_vectors, trace=trace)

    @staticmethod
    def _generate_vector_id(source_path: str, chunk_index: int, content: str) -> str:
        """生成向量库主键（规格 9.6.1 的精确算法）。

        Args:
            source_path: 源文件路径（metadata["source_path"]）。
            chunk_index: 块在文档内的 0 基序号。
            content: **transform 之后**的正文。

        Returns:
            形如 ``"{source_hash}_{index:04d}_{content_hash}"`` 的字符串。

        Raises:
            无。纯字符串/哈希运算。

        Note:
            与 ``Chunk.id`` 的区别见模块 docstring：这里的 source_hash 来自**路径**而非
            doc_id，content_hash 来自**当前正文**而非原始正文，因此它表达的是
            "源文件 + 位置 + 当前内容版本"，改文即换 ID（自然版本化）。
        """
        # Step 1: 源文件路径哈希取前 8 位，用来区分不同文件（不泄漏完整路径）。
        source_hash = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:8]

        # Step 2: 当前正文哈希取前 8 位，正文变化 → ID 变化 → 旧版本不被覆盖。
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]

        # Step 3: 拼接；位置用 4 位零填充，保证同文件内字典序 = 文本序。
        return f"{source_hash}_{chunk_index:04d}_{content_hash}"
