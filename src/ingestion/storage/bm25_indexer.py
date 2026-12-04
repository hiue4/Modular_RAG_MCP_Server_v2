"""BM25 倒排索引：JSON 持久化、原子写、增量追加与查询（Stage 6b）。

为什么存在这个模块
------------------
稠密检索擅长语义、稀疏检索擅长精确词命中，二者互补。BM25 需要一份**全量倒排索引**
（term -> postings）才能算 IDF；而摄取是增量进行的，每篇文档入库后都必须把新文档
合并进既有索引，否则旧文档的词频上下文会丢失。本模块就是这份索引的唯一管理者：
加载/构建/追加/删除/查询/落盘。

它在流水线中的位置
------------------
    SparseEncoder ──> term_stats ──BM25Indexer.add_documents()──> {collection}_bm25.json
                                                              ▲
    SparseRetriever.query() ──query(terms)──> [{chunk_id, score}]

设计原则：
- **JSON 而非 pickle**：索引是运行期产物，用 JSON 便于人工排查、跨版本读取、避免
  反序列化执行任意代码；代价是体积更大，对本地知识库规模完全可接受。
- **原子写**：先写 ``*.tmp`` 再 ``replace``，进程崩溃也不会留下半截 JSON。
- **全量重算 IDF**：增量追加后 N 与 df 都变了，任何"只改新文档"的做法都会让 IDF 失真；
  本模块选择"从现有 postings 逆向重建全部统计 + 新文档 → 全量 build"，正确性优先。
- **接口与实现分离**：``build`` 是纯构建，``add_documents`` 是"加载 → 合并 → 构建"的编排。

注意事项：
- **不实现线程安全**：同一个索引目录约定只由一个写入方（CLI 摄取 / Dashboard 摄取）持有；
  MCP Server 的查询侧只读文件。并发写入请由上层串行化。
- ``add_documents`` 的 ``doc_id`` 前缀过滤（``chunk_id.startswith(doc_id)``）在当前调用
  形态下不会命中：pipeline 传的是 ``doc_<hash16>`` 形式的 Document.id，而 postings 里的
  chunk_id 已被对齐为 Chroma 向量 ID（``<hash8>_<index>_<hash8>``）。这是规格 9.6.2
  明确记录的已知边界，保留该逻辑是为了兼容直接以 doc_id 作为 chunk_id 前缀的使用方。
- 本模块不调用 ``trace.record_stage``；``trace`` 参数仅为接口一致性保留。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.core.settings import resolve_path
from src.core.trace.trace_context import TraceContext
from src.observability.logger import get_logger

logger = get_logger(__name__)

# BM25 参数默认值：k1 控制词频饱和速度，b 控制长度归一化强度（业界常用 1.5 / 0.75）。
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75

# 索引目录默认值（相对仓库根，经 resolve_path 解析）。
DEFAULT_INDEX_DIR = "data/db/bm25"


class BM25Indexer:
    """BM25 倒排索引的构建、持久化与查询。

    Attributes:
        _index_dir: 索引目录的绝对路径。
        _k1: 词频饱和参数，必须 > 0。
        _b: 长度归一化参数，必须在 [0, 1]。
        _index: 内存索引 ``{term: {"idf": float, "df": int, "postings": [...]}}``。
        _metadata: 索引级元数据 ``{num_docs, avg_doc_length, total_terms, collection}``。
        _loaded: 是否已从磁盘加载/已构建；query 要求为 True。
        _collection: 当前内存索引对应的 collection 名。

    Example:
        >>> indexer = BM25Indexer(index_dir="data/db/bm25/papers")  # doctest: +SKIP
        >>> indexer.build(stats, collection="papers")  # doctest: +SKIP
        >>> indexer.query(["retrieval", "augmented"], top_k=5)  # doctest: +SKIP
        [{'chunk_id': 'ab12cd34_0003_1a2b3c4d', 'score': 4.82}]

    Note:
        ``postings`` 中保存 ``doc_length`` 的冗余副本：查询时无需再查一次文档长度表，
        代价是删除文档后必须整体重算（``remove_document`` 已如此实现）。
    """

    def __init__(
        self,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        """初始化索引器（不自动加载文件，调用方显式 ``load`` 或 ``build``）。

        Args:
            index_dir: 索引目录；相对路径经 ``resolve_path`` 锚定仓库根。
            k1: 词频饱和参数，必须 > 0。
            b: 长度归一化参数，必须在 [0, 1]。

        Returns:
            None。

        Raises:
            ValueError: ``k1 <= 0`` 或 ``b`` 不在 [0, 1] 时。
            RuntimeError: 索引目录无法创建时。
        """
        # Step 1: 参数校验——k1=0 会让分母失去平滑、b 越界会让长度归一化反向。
        if k1 <= 0:
            raise ValueError(f"BM25 k1 must be > 0, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"BM25 b must be within [0, 1], got {b}")

        # Step 2: 解析并创建索引目录；目录不可写属于启动即失败的环境问题。
        self._index_dir: Path = resolve_path(index_dir)
        try:
            self._index_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"Failed to create BM25 index directory {self._index_dir}: {exc}"
            ) from exc

        # Step 3: 保存参数并初始化空状态；``_loaded=False`` 让 query 在未加载时显式报错。
        self._k1: float = float(k1)
        self._b: float = float(b)
        self._index: dict[str, dict[str, Any]] = {}
        self._metadata: dict[str, Any] = {}
        self._loaded: bool = False
        self._collection: str | None = None

    def index_path(self, collection: str = "default") -> Path:
        """返回指定 collection 的索引文件路径。

        Args:
            collection: collection 名（非空）。

        Returns:
            ``{index_dir}/{collection}_bm25.json`` 的绝对路径。

        Raises:
            ValueError: collection 为空或不是字符串时。

        Note:
            文件命名与规格 14 的存储布局一致：``data/db/bm25/{collection}/{collection}_bm25.json``。
        """
        # Step 1: collection 会直接拼进文件名，空值/斜杠会造成路径穿越，必须校验。
        if not isinstance(collection, str) or not collection.strip():
            raise ValueError("BM25 collection name must be a non-empty string")

        # Step 2: 拼接文件名（不 resolve，目录已是绝对路径）。
        return self._index_dir / f"{collection}_bm25.json"

    def load(self, collection: str = "default") -> bool:
        """从磁盘加载指定 collection 的索引到内存。

        Args:
            collection: collection 名。

        Returns:
            True 表示文件存在且加载成功；False 表示文件不存在（内存状态被重置为空）。

        Raises:
            RuntimeError: 文件存在但读取失败、JSON 损坏或结构非法时。

        Note:
            加载失败**不保留**旧内存索引：宁可清空后由调用方重新 build，
            也不要让"半新半旧"的索引参与检索。
        """
        # Step 1: 先重置内存状态，保证任何分支下的状态都可预测。
        index_path = self.index_path(collection)
        self._index = {}
        self._metadata = {}
        self._collection = collection
        self._loaded = False

        # Step 2: 文件不存在 → 明确返回 False（pipeline 的 add_documents 从零开始）。
        if not index_path.is_file():
            logger.info("BM25 index not found, starting empty: %s", index_path)
            return False

        # Step 3: 读取并解析 JSON；损坏的索引属于致命错误（不能静默当空索引）。
        try:
            raw = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Failed to load BM25 index {index_path}: {exc}") from exc

        # Step 4: 结构校验——缺 index 字段说明文件不是本模块产的。
        if not isinstance(raw, dict) or not isinstance(raw.get("index"), dict):
            raise RuntimeError(f"Invalid BM25 index structure in {index_path}")

        # Step 5: 装载索引与元数据，标记已加载。
        self._index = raw.get("index") or {}
        self._metadata = raw.get("metadata") or {}
        self._loaded = True

        # Step 6: 调试日志，便于确认索引版本（文档数/total_terms）。
        logger.info(
            "BM25 index loaded: collection=%s docs=%s terms=%s",
            collection,
            self._metadata.get("num_docs"),
            len(self._index),
        )
        return True

    def build(
        self,
        term_stats: list[dict[str, Any]],
        collection: str = "default",
        trace: TraceContext | None = None,
    ) -> None:
        """用全量文档统计重建倒排索引并落盘。

        Args:
            term_stats: ``[{chunk_id, term_frequencies, doc_length}, ...]`` 全量统计。
            collection: collection 名。
            trace: 可选链路追踪上下文；本模块不写埋点，参数仅为接口一致。

        Returns:
            None。内存索引与磁盘文件都会被整体替换。

        Raises:
            ValueError: 任一统计项缺字段、类型错误或 ``doc_length`` 为负时。
            RuntimeError: 落盘失败时。

        Note:
            IDF 公式（逐字实现，自然对数）::

                IDF = log((N - df + 0.5) / (df + 0.5))

            df 超过 N/2 时 IDF 为负，这是标准 BM25 的正常行为（常见词不提供正权重），
            不要"修正"成 max(0, idf)，否则常见词的惩罚语义会消失。
        """
        # Step 1: 校验输入；任何一条不合法都拒绝构建（避免半份索引落盘）。
        stats = self._validate_term_stats(term_stats)

        # Step 2: 统计语料级参数：N、总词数、平均长度（avg=0 时保持 0，查询侧再防除零）。
        num_docs = len(stats)
        total_terms = sum(int(item["doc_length"]) for item in stats)
        avg_doc_length = (total_terms / num_docs) if num_docs else 0.0

        # Step 3: 一遍扫描同时收集 postings 与 df（每个文档对同一 term 只计一次 df）。
        postings_by_term: dict[str, list[dict[str, Any]]] = {}
        document_frequency: dict[str, int] = {}
        for item in stats:
            chunk_id = str(item["chunk_id"])
            doc_length = int(item["doc_length"])
            term_frequencies: dict[str, int] = item["term_frequencies"]
            for term, frequency in term_frequencies.items():
                tf = int(frequency)
                # tf=0 的词不应产生 posting（统计层通常不会有，这里兜底跳过）。
                if tf <= 0:
                    continue
                postings_by_term.setdefault(term, []).append(
                    {"chunk_id": chunk_id, "tf": tf, "doc_length": doc_length}
                )
                document_frequency[term] = document_frequency.get(term, 0) + 1

        # Step 4: 逐 term 计算 IDF 并组装索引节点（formula 见 docstring）。
        index: dict[str, dict[str, Any]] = {}
        for term, postings in postings_by_term.items():
            df = document_frequency[term]
            idf = math.log((num_docs - df + 0.5) / (df + 0.5))
            index[term] = {"idf": idf, "df": df, "postings": postings}

        # Step 5: 替换内存状态；metadata 的 collection 必须与当前 collection 一致。
        self._index = index
        self._metadata = {
            "num_docs": num_docs,
            "avg_doc_length": avg_doc_length,
            "total_terms": total_terms,
            "collection": collection,
        }
        self._collection = collection
        self._loaded = True

        # Step 6: 原子落盘；失败会抛 RuntimeError，内存状态仍可用但磁盘未更新（下次重试）。
        self._save(collection)

        # Step 7: 记录构建摘要（文档数/词项数），便于排查"索引为空"类问题。
        logger.info(
            "BM25 index built: collection=%s docs=%d terms=%d avg_doc_length=%.2f",
            collection,
            num_docs,
            len(index),
            avg_doc_length,
        )

    def add_documents(
        self,
        term_stats: list[dict[str, Any]],
        collection: str = "default",
        doc_id: str | None = None,
        trace: TraceContext | None = None,
    ) -> None:
        """增量追加文档统计（pipeline 的实际入口）。

        Args:
            term_stats: 新文档的统计项列表（``chunk_id`` 已被对齐为向量 ID）。
            collection: collection 名。
            doc_id: 可选文档 ID；传入时先按前缀移除旧 postings（更新场景）。
            trace: 可选链路追踪上下文；本模块不写埋点。

        Returns:
            None。

        Raises:
            ValueError: 新统计项不合法时（由 ``build`` 校验）。
            RuntimeError: 加载/落盘失败时。

        Note:
            "逆向重建 + 全量 build"看起来重，但它保证 IDF/avg_doc_length 始终基于
            全量语料；只改增量部分的实现会随着不断追加逐渐偏离真实 BM25。
            现有 postings 按 chunk_id 还原 ``term_frequencies``，因此不需要额外
            存储原始文档。
        """
        # Step 1: 空输入直接返回——没有新文档就不应触碰磁盘。
        if not term_stats:
            return

        # Step 2: 确保内存索引对应当前 collection；文件缺失则从零开始。
        self._ensure_loaded(collection)

        # Step 3: 传了 doc_id 时先移除旧版本（按 chunk_id 前缀匹配，见模块注意事项）。
        if doc_id:
            self.remove_document(doc_id, collection)

        # Step 4: 从现有 postings 逆向还原旧文档统计，再与新文档合并。
        existing_stats = self._rebuild_term_stats_from_index()
        combined = existing_stats + list(term_stats)

        # Step 5: 全量重建（重算 IDF/DF/avg）并原子落盘。
        self.build(combined, collection, trace=trace)

        # Step 6: 记录增量结果，便于确认"旧文档没有被丢掉"。
        logger.info(
            "BM25 index updated: collection=%s existing_docs=%d new_docs=%d",
            collection,
            len(existing_stats),
            len(term_stats),
        )

    def remove_document(self, doc_id: str, collection: str = "default") -> bool:
        """删除某个文档的所有 postings（按 chunk_id 前缀匹配）。

        Args:
            doc_id: 文档 ID 前缀；postings 中 ``chunk_id.startswith(doc_id)`` 的项会被删除。
            collection: collection 名。

        Returns:
            True 表示确实删除了至少一条 posting；False 表示没有匹配或索引不存在。

        Raises:
            RuntimeError: 落盘失败时。

        Note:
            删除后必须重算 num_docs/avg_doc_length/IDF：文档变少会改变所有词的权重，
            这是 ``DocumentManager.delete_document`` 能"干净删除"的关键。
        """
        # Step 1: 确保已加载；文件不存在则没有任何可删内容。
        if not self._ensure_loaded(collection):
            return False

        removed = False

        # Step 2: 遍历所有 term，过滤掉属于该文档的 postings。
        for term in list(self._index.keys()):
            entry = self._index[term]
            postings = entry.get("postings", [])
            kept = [
                posting
                for posting in postings
                if not str(posting.get("chunk_id", "")).startswith(doc_id)
            ]
            if len(kept) != len(postings):
                removed = True
            # Step 3: 有剩余则更新 df，空则删除整个 term（不留零 posting 的僵尸词）。
            if kept:
                entry["postings"] = kept
                entry["df"] = len(kept)
            else:
                del self._index[term]

        # Step 4: 没有匹配就不写盘（避免无意义 IO 与 mtime 变化）。
        if not removed:
            return False

        # Step 5: 重算全局统计与 IDF，然后保存。
        self._recompute_statistics()
        self._save(collection)
        logger.info("BM25 removed postings for document prefix %s", doc_id)
        return True

    def query(
        self,
        query_terms: list[str],
        top_k: int = 10,
        trace: TraceContext | None = None,
    ) -> list[dict[str, Any]]:
        """按 BM25 分数查询 top-k chunk。

        Args:
            query_terms: 查询词列表（大小写不敏感，内部统一小写）。
            top_k: 返回条数上限，必须 > 0。
            trace: 可选链路追踪上下文；本模块不写埋点。

        Returns:
            ``[{"chunk_id": str, "score": float}]``，按分数降序；无命中返回空列表。

        Raises:
            ValueError: 索引未加载，或 ``top_k`` 小于等于 0 时。

        Note:
            BM25 打分公式（逐字实现）::

                score = IDF * tf*(k1+1) / (tf + k1*(1 - b + b*doc_length/avg_doc_length))

            ``avg_doc_length=0``（空索引历史文件）时按 1.0 处理，防止除零。
            同分按 chunk_id 升序，保证结果确定、可复现。
        """
        # Step 1: 未加载时显式报错——静默返回空列表会掩盖"忘了 load"的调用错误。
        if not self._loaded:
            raise ValueError("BM25 index is not loaded; call load() or build() first")

        # Step 2: top_k 校验。
        if top_k <= 0:
            raise ValueError(f"BM25 top_k must be positive, got {top_k}")

        # Step 3: 查询词统一小写（与索引侧小写化对齐），过滤空词。
        terms = [term.lower() for term in query_terms if isinstance(term, str) and term.strip()]
        if not terms:
            return []

        # Step 4: 平均长度防除零：空索引/历史文件可能没有该字段或为 0。
        avg_doc_length = float(self._metadata.get("avg_doc_length") or 0.0)
        if avg_doc_length <= 0.0:
            avg_doc_length = 1.0

        # Step 5: 逐词累加分数；同一 chunk 命中多个查询词时分数相加。
        scores: dict[str, float] = {}
        for term in terms:
            entry = self._index.get(term)
            if not entry:
                continue
            idf = float(entry.get("idf", 0.0))
            for posting in entry.get("postings", []):
                tf = int(posting.get("tf", 0))
                doc_length = int(posting.get("doc_length", 0))
                chunk_id = str(posting.get("chunk_id", ""))
                if not chunk_id or tf <= 0:
                    continue
                # Step 5a: 分母长度归一化 + 词频饱和。
                denominator = tf + self._k1 * (
                    1.0 - self._b + self._b * doc_length / avg_doc_length
                )
                # Step 5b: 标准 BM25 单词语义项（idf * 饱和后的 tf 权重）。
                score = idf * tf * (self._k1 + 1.0) / denominator
                scores[chunk_id] = scores.get(chunk_id, 0.0) + score

        # Step 6: 降序排序（同分按 chunk_id 升序），截断 top_k。
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]

        # Step 7: 输出统一结构；分数转 float，避免 numpy 标量混入。
        return [{"chunk_id": chunk_id, "score": float(score)} for chunk_id, score in ranked]

    def rebuild(
        self,
        term_stats: list[dict[str, Any]],
        collection: str = "default",
        trace: TraceContext | None = None,
    ) -> None:
        """用全量统计整体替换索引（``build`` 的别名）。

        Args:
            term_stats: 全量文档统计（不是增量）。
            collection: collection 名。
            trace: 可选链路追踪上下文；本模块不写埋点。

        Returns:
            None。

        Raises:
            ValueError: 统计项不合法时（由 ``build`` 抛出）。
            RuntimeError: 落盘失败时。

        Note:
            ``scripts/rebuild_bm25_index.py`` 用它从 Chroma 全量重建；语义与 ``build``
            完全一致，保留独立方法名是为了让调用点表达"这是重建而非首次构建"。
        """
        # 直接委托 build：两条入口共享同一套校验、统计与原子写逻辑。
        self.build(term_stats, collection=collection, trace=trace)

    def _ensure_loaded(self, collection: str) -> bool:
        """确保内存索引对应当前 collection（必要时从磁盘加载）。

        Args:
            collection: collection 名。

        Returns:
            True 表示已加载（文件存在且解析成功）；False 表示文件不存在、索引为空。

        Raises:
            RuntimeError: 文件存在但损坏时（由 ``load`` 抛出）。

        Note:
            切换 collection 必须重新加载：不同 collection 的索引文件互相独立，
            复用旧内存索引会把 A 集合的文档算进 B 集合的 IDF。
        """
        # Step 1: 已加载且 collection 相同 → 无需 IO。
        if self._loaded and self._collection == collection:
            return True

        # Step 2: 否则重新加载；返回 False 时索引保持空（由 build 从零开始）。
        return self.load(collection)

    def _rebuild_term_stats_from_index(self) -> list[dict[str, Any]]:
        """从现有 postings 逆向还原每个 chunk 的统计项。

        Args:
            无。

        Returns:
            ``[{chunk_id, term_frequencies, doc_length}, ...]``，顺序为首次出现的顺序。

        Raises:
            无。结构异常的 posting 会被跳过（索引由本模块产生，正常不会出现）。

        Note:
            这是"增量追加仍能全量重算"的关键：postings 里已经保存了
            ``tf`` 与 ``doc_length``，足以无损还原 ``term_frequencies``。
        """
        # Step 1: 按 chunk_id 聚合；dict 保留插入顺序，便于调试时对照。
        doc_stats: dict[str, dict[str, Any]] = {}

        # Step 2: 遍历每个 term 的每条 posting，把 tf 填回对应文档。
        for term, entry in self._index.items():
            for posting in entry.get("postings", []):
                chunk_id = str(posting.get("chunk_id", ""))
                if not chunk_id:
                    continue
                item = doc_stats.get(chunk_id)
                if item is None:
                    item = {
                        "chunk_id": chunk_id,
                        "term_frequencies": {},
                        "doc_length": int(posting.get("doc_length", 0)),
                    }
                    doc_stats[chunk_id] = item
                item["term_frequencies"][term] = int(posting.get("tf", 0))

        # Step 3: 返回列表形式，可直接与新的 term_stats 相加。
        return list(doc_stats.values())

    def _recompute_statistics(self) -> None:
        """删除文档后重算 num_docs / avg_doc_length / 各 term 的 df 与 IDF。

        Args:
            无。

        Returns:
            None。

        Raises:
            无。

        Note:
            文档数从 postings 里的唯一 chunk_id 推出；不能简单用
            ``metadata["num_docs"] - 1``，因为前缀可能命中多个 chunk。
        """
        # Step 1: 收集剩余文档长度（同一 chunk 的所有 posting 长度一致，取任一即可）。
        doc_lengths: dict[str, int] = {}
        for entry in self._index.values():
            for posting in entry.get("postings", []):
                doc_lengths[str(posting.get("chunk_id", ""))] = int(
                    posting.get("doc_length", 0)
                )

        # Step 2: 重算语料级参数。
        num_docs = len(doc_lengths)
        total_terms = sum(doc_lengths.values())
        avg_doc_length = (total_terms / num_docs) if num_docs else 0.0

        # Step 3: 逐 term 重算 df 与 IDF（公式与 build 完全一致）。
        for entry in self._index.values():
            df = len(entry.get("postings", []))
            entry["df"] = df
            if num_docs > 0:
                entry["idf"] = math.log((num_docs - df + 0.5) / (df + 0.5))
            else:
                entry["idf"] = 0.0

        # Step 4: 更新元数据；collection 保留原值（删除不应该改集合归属）。
        self._metadata["num_docs"] = num_docs
        self._metadata["avg_doc_length"] = avg_doc_length
        self._metadata["total_terms"] = total_terms

    def _save(self, collection: str) -> None:
        """把内存索引原子写入磁盘。

        Args:
            collection: collection 名（决定文件名）。

        Returns:
            None。

        Raises:
            RuntimeError: 写入或替换失败时（临时文件会被清理）。

        Note:
            先写 ``{name}.tmp`` 再 ``replace``：``Path.replace`` 在 Windows/POSIX 上
            都是原子替换，读者永远不会看到半截 JSON。``ensure_ascii=False`` 让中文
            词项在文件里保持可读，便于人工排查。
        """
        # Step 1: 目标路径与临时路径（同目录保证 replace 是同一磁盘卷的原子操作）。
        index_path = self.index_path(collection)
        temp_path = index_path.with_name(index_path.name + ".tmp")

        # Step 2: 组装完整 payload；metadata 的 collection 以入参为准。
        payload = {
            "metadata": {**self._metadata, "collection": collection},
            "index": self._index,
        }

        try:
            # Step 3: 写临时文件（utf-8 + 缩进，便于人工阅读/对比）。
            with temp_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
            # Step 4: 原子替换目标文件。
            temp_path.replace(index_path)
        except (OSError, TypeError, ValueError) as exc:
            # Step 5: 失败清理临时文件，避免遗留废物；清理失败也不再掩盖原错误。
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(f"Failed to save BM25 index {index_path}: {exc}") from exc

    @staticmethod
    def _validate_term_stats(
        term_stats: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """校验统计项列表的结构与取值。

        Args:
            term_stats: 待校验的统计列表。

        Returns:
            原列表（已确认结构合法）。

        Raises:
            ValueError: 输入不是 list、某项不是 dict、缺 ``chunk_id`` /
                ``term_frequencies`` / ``doc_length``，或字段类型/取值非法时。

        Note:
            允许 ``chunk_id`` 重复（同一批重复追加）：是否去重由调用方决定，
            本模块只保证结构合法——静默去重会让"增量"语义变得不可预测。
        """
        # Step 1: 顶层必须是 list（空列表合法：build 会得到空索引）。
        if not isinstance(term_stats, list):
            raise ValueError("BM25 term_stats must be a list of dicts")

        # Step 2: 逐项校验，错误信息带下标，便于定位是第几条统计坏了。
        for index, item in enumerate(term_stats):
            if not isinstance(item, dict):
                raise ValueError(f"BM25 term_stats[{index}] must be a dict")

            chunk_id = item.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(f"BM25 term_stats[{index}].chunk_id must be a non-empty string")

            term_frequencies = item.get("term_frequencies")
            if not isinstance(term_frequencies, dict):
                raise ValueError(
                    f"BM25 term_stats[{index}].term_frequencies must be a dict"
                )
            # Step 2a: 词频必须是正整数（bool 是 int 子类，需显式排除）。
            for term, frequency in term_frequencies.items():
                if not isinstance(term, str) or not term:
                    raise ValueError(
                        f"BM25 term_stats[{index}].term_frequencies has invalid term"
                    )
                if (
                    isinstance(frequency, bool)
                    or not isinstance(frequency, int)
                    or frequency < 0
                ):
                    raise ValueError(
                        f"BM25 term frequency for {term!r} must be a non-negative int"
                    )

            # Step 2b: doc_length 必须是非负 int；0 合法（空文本块）。
            doc_length = item.get("doc_length")
            if isinstance(doc_length, bool) or not isinstance(doc_length, int) or doc_length < 0:
                raise ValueError(
                    f"BM25 term_stats[{index}].doc_length must be a non-negative int"
                )

        # Step 3: 全部合法，原样返回（避免不必要的拷贝）。
        return term_stats
