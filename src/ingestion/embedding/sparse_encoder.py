"""稀疏向量编码器：把 Chunk 文本统计成 BM25 需要的词频结构（Stage 5 后半）。

为什么存在这个模块
------------------
BM25 的倒排索引只需要三样东西：``term_frequencies``（词 -> 词频）、``doc_length``
（文档 token 总数）、``unique_terms``（去重词数）。本模块负责把正文变成这三个量，
并**强制委托共享分词器** ``src.core.text_tokenizer.tokenize``——索引侧与查询侧
必须切出完全相同的 token，任何"各写一份分词"都会静默摧毁召回（见该模块说明）。

它在流水线中的位置
------------------
    List[Chunk] ──SparseEncoder.encode()──> List[{chunk_id, term_frequencies, doc_length,
                                                  unique_terms}]
                                   └──> pipeline 把 chunk_id 覆写为 Chroma vector_id
                                        ──> BM25Indexer.add_documents()

设计原则：
- **单一分词源**：``_tokenize`` 只做参数转发，不实现任何切分逻辑。
- **纯函数式**：不读写磁盘、不修改输入 Chunk；输出顺序与输入严格一致。
- **统计与索引分离**：本模块只产统计量；IDF、倒排表、持久化归 ``BM25Indexer``。

注意事项：
- ``doc_length`` 按"token 出现次数"计（含重复），这是 BM25 长度归一化的标准定义；
  用字符数或去重词数都会让长文档惩罚失真。
- 输出里的 ``chunk_id`` 在本阶段是 ``Chunk.id``，但 pipeline 在 Stage 6 会把它
  **覆写为 Chroma 向量 ID**——这不是笔误，而是稀疏检索回查正文的关键不变量。
"""

from __future__ import annotations

from typing import Any

from src.core.text_tokenizer import tokenize
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.observability.logger import get_logger

logger = get_logger(__name__)

# 与共享分词器保持一致的默认最小词长（ASCII 专用，CJK 不受限）。
DEFAULT_MIN_TERM_LENGTH = 2


class SparseEncoder:
    """把 chunk 编码为 BM25 词频统计（不构建索引）。

    Attributes:
        _min_term_length: ASCII token 最小长度，默认 2。
        _lowercase: 是否小写化 token，默认 True（索引侧固定小写）。

    Example:
        >>> encoder = SparseEncoder()
        >>> stats = encoder.encode(chunks)  # doctest: +SKIP
        >>> sorted(stats[0])  # doctest: +SKIP
        ['chunk_id', 'doc_length', 'term_frequencies', 'unique_terms']

    Note:
        ``get_corpus_stats`` 是独立工具方法，pipeline **不调用**它：
        DF/IDF 由 ``BM25Indexer.build`` 基于全量文档自算，避免两套统计规则打架。
    """

    def __init__(self, min_term_length: int = DEFAULT_MIN_TERM_LENGTH, lowercase: bool = True) -> None:
        """保存分词参数。

        Args:
            min_term_length: ASCII token 最小长度；必须 >= 1。
            lowercase: 是否统一小写；索引侧必须为 True，否则查询侧大小写不同会漏召回。

        Returns:
            None。

        Raises:
            ValueError: ``min_term_length`` 小于 1 时——长度为 0 会把所有 ASCII 词
                都放进来（包括单字符噪声），语义上不成立。
        """
        # Step 1: 参数校验；CJK 不受该参数约束，因此它只影响 ASCII 侧。
        if min_term_length < 1:
            raise ValueError(
                f"SparseEncoder min_term_length must be >= 1, got {min_term_length}"
            )

        # Step 2: 保存参数；真正的分词在 _tokenize 中委托共享实现。
        self._min_term_length: int = min_term_length
        self._lowercase: bool = lowercase

    def encode(
        self, chunks: list[Chunk], trace: TraceContext | None = None
    ) -> list[dict[str, Any]]:
        """统计每个 chunk 的词频信息。

        Args:
            chunks: 待编码块列表；允许为空（返回空列表）。
            trace: 可选链路追踪上下文；本模块不写埋点，参数仅为接口一致性保留。

        Returns:
            ``List[{"chunk_id": str, "term_frequencies": dict[str, int],
            "doc_length": int, "unique_terms": int}]``，顺序与输入一致。

        Raises:
            无。空文本会得到 ``doc_length=0`` 与空词频，由索引层决定是否接受。

        Note:
            空文本不在这里抛错：分块器已过滤空白块，而这里保持"纯统计"语义，
            让调用方（BatchProcessor/BM25Indexer）自行决定策略。
        """
        # Step 1: 空输入直接返回空列表。
        if not chunks:
            return []

        encoded: list[dict[str, Any]] = []

        # Step 2: 逐块统计；保持输入顺序是后续与 dense_vectors 对齐的前提。
        for chunk in chunks:
            # Step 2a: 委托共享分词器——这是索引/查询一致性的唯一入口。
            tokens = self._tokenize(chunk.text)

            # Step 2b: 用一个普通 dict 累计词频；不用 Counter 是为了让类型与 JSON 直接兼容。
            term_frequencies: dict[str, int] = {}
            for token in tokens:
                term_frequencies[token] = term_frequencies.get(token, 0) + 1

            # Step 2c: 组装统计项；doc_length 是 token 总数（含重复）。
            encoded.append(
                {
                    "chunk_id": chunk.id,
                    "term_frequencies": term_frequencies,
                    "doc_length": len(tokens),
                    "unique_terms": len(term_frequencies),
                }
            )

        # Step 3: 调试日志（块数/平均长度），便于与 BM25Indexer 的元数据对账。
        total_length = sum(item["doc_length"] for item in encoded)
        logger.debug(
            "SparseEncoder encoded %d chunks, avg_doc_length=%.2f",
            len(encoded),
            total_length / len(encoded) if encoded else 0.0,
        )
        return encoded

    def _tokenize(self, text: str) -> list[str]:
        """把文本切成 BM25 token（委托共享分词器）。

        Args:
            text: 任意文本；空值返回空列表。

        Returns:
            token 列表（保留顺序与重复）。

        Raises:
            无。共享分词器对所有输入都返回列表。

        Note:
            这里**只做转发**，禁止在本方法内添加任何过滤/改写——索引侧与查询侧
            只要有一处私自加工，两侧词表就会分叉。
        """
        # 转发时把构造期参数原样传入，保证 encoder 实例的参数就是分词器的参数。
        return tokenize(
            text,
            min_term_length=self._min_term_length,
            lowercase=self._lowercase,
        )

    def get_corpus_stats(self, encoded: list[dict[str, Any]]) -> dict[str, Any]:
        """汇总一批统计项的语料级信息（独立工具方法，pipeline 不使用）。

        Args:
            encoded: ``encode`` 的输出列表。

        Returns:
            ``{"num_docs": int, "avg_doc_length": float,
            "document_frequency": dict[str, int]}``；空输入时平均长度为 0.0。

        Raises:
            无。

        Note:
            ``document_frequency`` 统计的是"包含该词的文档数"而非出现总次数，
            这是 IDF 公式的输入语义；BM25Indexer 会自行重算同样的量。
        """
        # Step 1: 空语料返回零值结构，避免调用方除零。
        if not encoded:
            return {"num_docs": 0, "avg_doc_length": 0.0, "document_frequency": {}}

        # Step 2: 逐文档累加 DF（每个文档对同一词只计一次）。
        document_frequency: dict[str, int] = {}
        for item in encoded:
            for term in item.get("term_frequencies", {}):
                document_frequency[term] = document_frequency.get(term, 0) + 1

        # Step 3: 平均文档长度 = 总 token 数 / 文档数。
        total_length = sum(int(item.get("doc_length", 0)) for item in encoded)
        avg_doc_length = total_length / len(encoded)

        # Step 4: 返回语料统计；DF 直接给出，IDF 留给索引层（公式需要 N 与 df）。
        return {
            "num_docs": len(encoded),
            "avg_doc_length": avg_doc_length,
            "document_frequency": document_frequency,
        }
