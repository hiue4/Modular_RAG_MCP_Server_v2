"""全项目共享的数据契约（数据总线）。

为什么存在这个模块
------------------
摄取（ingestion）、检索（core.query_engine）、响应（core.response）与 MCP Server 四层
之间传递的每一个对象都在这里定义。它们不是"顺手用的 dict"，而是**契约**：
``RetrievalResult`` 让 Dense / Sparse / Fusion / Rerank 四路输出可以被任意组合，
``ChunkRecord`` 让编码器与存储层对"一条待入库记录"有唯一理解。

它在流水线中的位置
------------------
    Document ──DocumentChunker──> Chunk ──BatchProcessor──> ChunkRecord
    ProcessedQuery ──DenseRetriever/SparseRetriever──> RetrievalResult（四路统一输出）

设计原则：
- **零第三方依赖**：只用标准库 dataclasses，保证任何层 import 本模块都不会拖入重依赖。
- **可序列化**：每个类型都提供 ``to_dict()`` / ``from_dict()``，trace、Dashboard、
  测试 fixture 都能直接落盘/回读。
- **构造期校验**：关键的跨模块不变量（metadata 必须含 source_path、score 必须数值、
  chunk_id 非空）放在 ``__post_init__``，让错误在产生点爆炸而不是在消费点变形。

注意事项：
- 字段名是全项目契约，**一个都不能改**：trace 的 JSONL schema、Dashboard 的读取逻辑、
  测试断言都直接依赖这些名字。
- 修改本文件必须同步检查 ``src/core/response/``、``src/mcp_server/tools/`` 与
  ``src/observability/dashboard/services/`` 的消费点。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# 便捷类型别名
#
# 用类型别名而不是裸 dict[str, Any]，是为了在函数签名里一眼看出"这是元数据"
# 还是"这是稀疏向量"。它们都在运行期退化为内置 dict，不引入任何开销。
# ---------------------------------------------------------------------------
Metadata = dict[str, Any]
Vector = list[float]
SparseVector = dict[str, float]


@dataclass
class Document:
    """Loader 的输出：一份已解析、已规范化为 Markdown 的源文档。

    Attributes:
        id: 文档唯一标识（约定由文件哈希派生，如 ``doc_<hash16>``）。
        text: 规范化 Markdown 正文；图片以占位符 ``[IMAGE: {image_id}]`` 内嵌。
        metadata: 文档级元数据。**必须**含 ``source_path``；通常还含
            ``doc_type``（"pdf"）、``title``、``page_count``、``images``（图片元数据列表）。

    Raises:
        ValueError: ``metadata`` 中缺少 ``source_path`` 时（构造期即失败）。

    Example:
        >>> doc = Document(
        ...     id="doc_ab12cd34ef56gh78",
        ...     text="# 标题\\n\\n正文\\n[IMAGE: doc_ab12_1_1]",
        ...     metadata={"source_path": "documents/demo.pdf", "doc_type": "pdf"},
        ... )
        >>> doc.metadata["source_path"]
        'documents/demo.pdf'

    Note:
        ``metadata["images"]`` 的元素结构契约（Loader 与 MultimodalAssembler 依赖）::

            {"id": str,             # 全局唯一图片标识：{doc_hash}_{page}_{seq}
             "path": str,           # 图片落盘路径
             "page": int,           # 源文档页码
             "text_offset": int,    # 占位符在 text 中的起始字符位置（0-based）
             "text_length": int,    # 占位符字符串长度
             "position": dict}      # 原文档物理位置信息（可选）
    """

    id: str
    text: str
    metadata: Metadata

    def __post_init__(self) -> None:
        """构造期校验：``source_path`` 是下游所有"引用来源"展示与删除逻辑的锚点。

        Args:
            无（dataclass 的构造后钩子，字段即输入）。

        Returns:
            None。

        Raises:
            ValueError: metadata 不是 dict，或缺少 source_path 键时。
        """
        # 契约检查：metadata 必须是 dict（有人传 dataclass/None 时应立即失败）。
        if not isinstance(self.metadata, dict):
            raise ValueError("Document.metadata must be a dict")
        # 没有 source_path，CitationGenerator 无法生成引用、DocumentManager 无法删文档。
        if "source_path" not in self.metadata:
            raise ValueError("Document.metadata must contain 'source_path'")

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict（供 trace / 测试 fixture 使用）。

        Args:
            无。

        Returns:
            含 ``id`` / ``text`` / ``metadata`` 三个键的 dict，深拷贝 metadata。

        Raises:
            无。
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Document:
        """从 dict 反序列化。

        Args:
            data: 至少含 ``id`` / ``text`` / ``metadata`` 的 dict。

        Returns:
            构造完成的 Document。

        Raises:
            TypeError: 缺键或存在未知键时（由 dataclass 构造器抛出）。
            ValueError: metadata 缺 source_path 时（由 __post_init__ 抛出）。
        """
        return cls(**data)


@dataclass
class Chunk:
    """Splitter 的输出、Transform 的输入：文档的一个切片段。

    Attributes:
        id: 稳定唯一 ID，格式 ``{doc_id}_{index:04d}_{hash8}``（见 9.3）。
        text: 分块正文（可能仍含 ``[IMAGE: id]`` 占位符）。
        metadata: 继承文档级元数据 + ``chunk_index``（0-based）+ 本块内 ``images`` 子集；
            **必须**含 ``source_path``。
        start_offset: 在原文中的起始字符位置（可选）。
        end_offset: 在原文中的结束字符位置（可选）。
        source_ref: 父 Document.id（``get_document_summary`` 工具按此字段检索文档）。

    Raises:
        ValueError: metadata 缺少 ``source_path`` 时。

    Example:
        >>> chunk = Chunk(
        ...     id="doc_ab12_0000_1a2b3c4d",
        ...     text="正文片段",
        ...     metadata={"source_path": "documents/demo.pdf", "chunk_index": 0},
        ...     source_ref="doc_ab12cd34ef56gh78",
        ... )
        >>> chunk.metadata["chunk_index"]
        0

    Note:
        ``start_offset`` / ``end_offset`` 允许为 None：LangChain 的切分器只返回字符串，
        精确偏移并非所有实现都能提供，契约上保持可选。
    """

    id: str
    text: str
    metadata: Metadata
    start_offset: int | None = None
    end_offset: int | None = None
    source_ref: str | None = None

    def __post_init__(self) -> None:
        """构造期校验：chunk 也必须能追溯到源文件。

        Args:
            无（dataclass 的构造后钩子，字段即输入）。

        Returns:
            None。

        Raises:
            ValueError: metadata 不是 dict 或缺少 source_path 时。
        """
        if not isinstance(self.metadata, dict):
            raise ValueError("Chunk.metadata must be a dict")
        # source_path 是引用生成与"按文件删除"的唯一锚点，chunk 级也必须存在。
        if "source_path" not in self.metadata:
            raise ValueError("Chunk.metadata must contain 'source_path'")

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict。

        Args:
            无。

        Returns:
            含全部字段的 dict（可选字段为 None 时同样输出）。

        Raises:
            无。
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        """从 dict 反序列化。

        Args:
            data: 含 ``id`` / ``text`` / ``metadata``，可选 offsets 与 source_ref。

        Returns:
            构造完成的 Chunk。

        Raises:
            TypeError: 缺键或存在未知键时（由 dataclass 构造器抛出）。
            ValueError: metadata 缺 source_path 时（由 __post_init__ 抛出）。
        """
        return cls(**data)


@dataclass
class ChunkRecord:
    """Embedding 的输出、向量库的存储单元。

    Attributes:
        id: 与 Chunk.id 一致（幂等 upsert 的主键）。
        text: 增强后的正文（Transform 之后的版本）。
        metadata: 含 Transform 注入的 ``title`` / ``summary`` / ``tags`` 与
            ``image_captions``（``Dict[image_id, caption]``），并冗余 ``text`` 与
            ``chunk_id``（向量库侧便于回显）。
        dense_vector: 稠密向量（未编码时为 None）。
        sparse_vector: 稀疏向量（词 → 权重；未编码时为 None）。

    Example:
        >>> record = ChunkRecord(id="a_0000_x", text="正文", metadata={"source_path": "d.pdf"})
        >>> record.dense_vector is None
        True

    Note:
        ``dense_vector`` / ``sparse_vector`` 允许 None，是为了让"先构造记录、后分批编码"
        的两段式流程成立；真正入库时由 VectorUpserter 校验非空。
    """

    id: str
    text: str
    metadata: Metadata
    dense_vector: Vector | None = None
    sparse_vector: SparseVector | None = None

    @classmethod
    def from_chunk(
        cls,
        chunk: Chunk,
        dense_vector: Vector | None = None,
        sparse_vector: SparseVector | None = None,
    ) -> ChunkRecord:
        """从 Chunk 构造记录（metadata 深拷贝，避免与 chunk 共享可变状态）。

        Args:
            chunk: 已完成的 Chunk。
            dense_vector: 可选稠密向量。
            sparse_vector: 可选稀疏向量。

        Returns:
            新的 ChunkRecord，``id`` / ``text`` / ``metadata`` 与输入对齐。

        Raises:
            无。

        Note:
            metadata 用 ``dict(chunk.metadata)`` 浅拷贝：Transform 注入的 title/tags 是
            不可变字符串或列表，浅拷贝足以隔离"记录侧新增键"，同时避免深拷贝开销。
        """
        return cls(
            id=chunk.id,
            text=chunk.text,
            metadata=dict(chunk.metadata),
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
        )

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict。

        Args:
            无。

        Returns:
            含全部字段的 dict；向量字段为 None 时输出 None。

        Raises:
            无。
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkRecord:
        """从 dict 反序列化。

        Args:
            data: 含 ``id`` / ``text`` / ``metadata`` 等字段的 dict。

        Returns:
            构造完成的 ChunkRecord。

        Raises:
            TypeError: 缺键或存在未知键时（由 dataclass 构造器抛出）。
        """
        return cls(**data)


@dataclass
class ProcessedQuery:
    """QueryProcessor 的输出：一次查询的解析结果。

    Attributes:
        original_query: 用户原始查询（未做任何改写，供 trace 与响应回显）。
        keywords: 去停用词后的关键词；**保留原始大小写**（BM25 展示用）。
        filters: 从 ``key:value`` 语法解析出的过滤条件，如
            ``{"collection": "papers", "tags": ["rag", "mcp"]}``。
        expanded_terms: 预留的查询扩展词（当前实现恒为空列表）。

    Example:
        >>> q = ProcessedQuery(original_query="RAG 是什么", keywords=["RAG", "什么"], filters={})
        >>> q.expanded_terms
        []

    Note:
        关键词保留大小写是有意的：小写化发生在 BM25 索引/查询两侧的分词器内部，
        这样 trace 与 CLI 展示的是用户实际输入的词形。
    """

    original_query: str
    keywords: list[str]
    filters: dict[str, Any] = field(default_factory=dict)
    expanded_terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict。

        Args:
            无。

        Returns:
            含四个字段的 dict。

        Raises:
            无。
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProcessedQuery:
        """从 dict 反序列化。

        Args:
            data: 含 ``original_query`` / ``keywords`` 等字段的 dict。

        Returns:
            构造完成的 ProcessedQuery。

        Raises:
            TypeError: 缺键或存在未知键时（由 dataclass 构造器抛出）。
        """
        return cls(**data)


@dataclass
class RetrievalResult:
    """一切检索器 / 融合器 / 重排器的统一输出契约。

    DenseRetriever、SparseRetriever、RRFFusion、CoreReranker 四路都输出本类型，
    这是 HybridSearch 能够自由组合组件的前提。

    Attributes:
        chunk_id: 结果对应的存储 ID（Chroma 向量 ID，BM25 侧已对齐）。
        score: 相关性分数，**越高越相关**。各阶段语义不同：Dense 是余弦相似度换算值、
            Sparse 是 BM25 分、Fusion 是 RRF 融合分、Rerank 是精排模型分。
        text: 结果正文（从存储回查得到）。
        metadata: 结果元数据（至少含 ``source_path``）。

    Raises:
        ValueError: chunk_id 为空，或 score 不是数值（含 bool）时。

    Example:
        >>> hit = RetrievalResult(
        ...     chunk_id="a1b2c3d4_0000_deadbeef",
        ...     score=0.87,
        ...     text="RAG 是检索增强生成……",
        ...     metadata={"source_path": "documents/demo.pdf"},
        ... )
        >>> round(hit.score, 2)
        0.87

    Note:
        分数是"越高越好"的统一约定：ChromaStore 已把 cosine 距离换算成
        ``max(0, 1 - distance/2)``，因此上层排序不必区分底层度量。
    """

    chunk_id: str
    score: float
    text: str
    metadata: Metadata

    def __post_init__(self) -> None:
        """构造期校验：ID 与分数是排序/去重的全部依据，必须合法。

        Args:
            无（dataclass 的构造后钩子，字段即输入）。

        Returns:
            None。

        Raises:
            ValueError: chunk_id 为空字符串，或 score 非数值时。
        """
        # 空 ID 会让 RRF 去重、get_by_ids 回查、引用生成同时失效，必须尽早拦住。
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError("RetrievalResult.chunk_id must be a non-empty string")
        # bool 是 int 的子类，True 当分数属于明显的用法错误。
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise ValueError(
                f"RetrievalResult.score must be numeric, got {type(self.score).__name__}"
            )
        # 统一转 float：避免下游 round / 格式化时得到 int 的字符串表示。
        self.score = float(self.score)
        # metadata 归一为 dict：None 会让 CitationGenerator 的 .get 直接崩。
        if not isinstance(self.metadata, dict):
            raise ValueError("RetrievalResult.metadata must be a dict")

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通 dict。

        Args:
            无。

        Returns:
            含 ``chunk_id`` / ``score`` / ``text`` / ``metadata`` 的 dict。

        Raises:
            无。
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RetrievalResult:
        """从 dict 反序列化。

        Args:
            data: 含四个字段的 dict。

        Returns:
            构造完成的 RetrievalResult。

        Raises:
            ValueError: chunk_id 为空或 score 非数值时。
        """
        return cls(**data)
