"""VectorStore 抽象契约：一切向量库后端必须实现的 upsert / query 语义。

为什么存在这个模块
------------------
DenseRetriever 只认识"给我一个向量、还我一组带分数的 chunk"，它不应该知道底层是
Chroma、Qdrant 还是 pgvector。本模块把这份共识固化成抽象基类：**写入口径唯一**
（``upsert`` 幂等覆盖写）与**读出口径唯一**（``score`` 越高越相似）是整条检索链
（DenseRetriever → RRFFusion → CoreReranker → CitationGenerator）能够对结果排序、
去重、拼引用的前提。没有这一层，任何一次后端替换都会以"某个比较符号反了"的形式
静默污染最终答案。

它在流水线中的位置
------------------
    IngestionPipeline → VectorUpserter → BaseVectorStore.upsert（写）
    DenseRetriever    → BaseVectorStore.query  （读）
    SparseRetriever   → BaseVectorStore.get_by_ids（回查正文，见 9.5.2 chunk_id 对齐）

设计原则：
- **契约最小化**：只把两个方法设为抽象（``upsert`` / ``query``），其余能力
  （``delete`` / ``clear`` / ``get_by_ids``）以 ``NotImplementedError`` 提供默认实现——
  新后端可以先只支持读写跑通，能力缺口在调用点显式暴露。
- **共享校验**：``validate_records`` / ``validate_query_vector`` 放在基类，所有后端
  复用同一套错误语义（``ValueError``），避免"Chroma 报底层 Rust 异常、别的后端报 TypeError"。
- **分数语义统一**：子类必须把各自的距离度量换算成"越高越相似"的分数，上层永不感知底层度量。
- **不持连接**：基类不定义 ``__init__``，连接生命周期（client / collection）完全由子类自理。

注意事项：
- ``query`` 返回的每一项**必须**含 ``id`` / ``score`` / ``metadata`` / ``text`` 四个键：
  前三个是历史契约，``text`` 是 7.5 节 SparseRetriever 回查与引用生成直接消费的字段。
- ``get_by_ids`` 的"顺序与输入一致 + 未命中位置 ``{}``"是 SparseRetriever 的硬依赖，
  任何子类改写该语义都会让 BM25 命中结果与正文错位。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from src.observability.logger import get_logger

# 子类与上层共用同一个命名空间下的 logger，便于按 "modular-rag.vector_store" 统一过滤级别。
logger = get_logger("modular-rag.vector_store")


class BaseVectorStore(ABC):
    """向量库后端的抽象基类（写读契约 + 共享校验）。

    职责：
        定义"记录如何入库、查询如何返回"的唯一口径，并提供所有后端复用的入参校验。

    设计原则：
        - 抽象方法只留 ``upsert`` / ``query``：这两个能力缺任何一个后端都没有存在意义；
          其余能力用默认 ``NotImplementedError`` 显式表达"当前后端不支持"。
        - 校验函数返回**规范化后的新对象**而不是就地修改：调用方传入的 dict 可能来自
          上游 chunk.metadata，就地改写会污染摄取流水线的中间态。

    Attributes:
        无实例属性：本基类刻意不定义 ``__init__``，连接与配置由子类自行持有。

    Example:
        >>> class MemoryStore(BaseVectorStore):
        ...     def __init__(self):
        ...         self._rows = {}
        ...     def upsert(self, records, trace=None, **kwargs):
        ...         for record in self.validate_records(records):
        ...             self._rows[record["id"]] = record
        ...     def query(self, vector, top_k=10, filters=None, trace=None, **kwargs):
        ...         self.validate_query_vector(vector, top_k)
        ...         return []
        >>> store = MemoryStore()
        >>> store.upsert([{"id": "a", "vector": [0.1, 0.2], "metadata": {"text": "hi"}}])
        >>> sorted(store._rows)
        ['a']

    Note:
        子类实现 ``query`` 时必须自行排序（相似度降序）并自行截断 ``top_k``；
        基类不做任何结果加工，避免"有的后端排了、有的没排"的隐性差异。
    """

    # ------------------------------------------------------------------
    # 抽象能力：任何后端都必须实现
    # ------------------------------------------------------------------

    @abstractmethod
    def upsert(
        self,
        records: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """把一批记录写入（或覆盖写）向量库。

        Args:
            records: 待写入记录列表，每项形如
                ``{"id": str, "vector": List[float], "metadata": Dict[str, Any]}``；
                ``metadata`` 可选，但约定要带 ``text``（Chroma 侧会把它写进 documents 列）。
            trace: 可选 ``TraceContext``；本层不埋点，保留给需要记录耗时的子类/上层。
            **kwargs: 后端私有参数（如批量大小），由子类自行解释。

        Returns:
            None。写入成功即返回；失败必须抛异常，**不允许静默吞掉**。

        Raises:
            ValueError: ``records`` 为空、或任意一条记录缺 ``id`` / ``vector`` 时
                （由 :meth:`validate_records` 统一抛出）。
            NotImplementedError: 后端未实现写入时。

        Note:
            幂等语义由"按 ``id`` 覆盖写"保证：同一批数据重复摄取不应产生重复行
            （验收项 V2 的三重幂等之一）。
        """
        # 抽象方法不写实现：显式 raise 让子类忘记覆盖时立刻暴露，而不是返回 None 假装成功。
        raise NotImplementedError

    @abstractmethod
    def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """按向量相似度检索 top_k 条记录。

        Args:
            vector: 查询向量（非空数值序列）。
            top_k: 返回条数上限，必须为正整数；默认 10。
            filters: 元数据过滤条件，``{字段: 值}``；None/空表示不过滤。
            trace: 可选 ``TraceContext``，用于上层埋点透传。
            **kwargs: 后端私有参数。

        Returns:
            记录列表，每项 ``{"id": str, "score": float, "metadata": dict, "text": str}``，
            **按 score 降序**（score 越高越相似）。

        Raises:
            ValueError: ``vector`` 为空/非数值，或 ``top_k`` 非正整数时。
            NotImplementedError: 后端未实现检索时。

        Note:
            ``score`` 的具体来源因后端而异（余弦相似度换算、内积、L2 反比……），
            但"越高越相似"的语义是契约，上层排序只认这个方向。
        """
        # 同上：抽象方法显式抛错，避免"没实现却返回 []"掩盖配置错误。
        raise NotImplementedError

    # ------------------------------------------------------------------
    # 可选能力：默认不支持，子类按需覆盖
    # ------------------------------------------------------------------

    def delete(self, ids: list[str], trace: Any | None = None, **kwargs: Any) -> None:
        """按 ID 删除记录（可选能力）。

        Args:
            ids: 待删除的主键列表。
            trace: 可选 ``TraceContext``，保留透传。
            **kwargs: 后端私有参数。

        Returns:
            None。

        Raises:
            NotImplementedError: 当前后端不支持按 ID 删除时（默认行为）。

        Note:
            默认不支持而不是"静默返回 0 条"：删除是破坏性操作，静默成功比报错更危险。
        """
        # 默认实现直接拒绝，确保调用方在开发期就发现该后端能力缺口。
        raise NotImplementedError("delete() is not supported by this vector store")

    def clear(
        self, collection_name: str | None = None, **kwargs: Any
    ) -> None:
        """清空 collection（可选能力）。

        Args:
            collection_name: 目标 collection；None 表示当前实例绑定的 collection。
            **kwargs: 后端私有参数。

        Returns:
            None。

        Raises:
            NotImplementedError: 当前后端不提供清空能力时（默认行为）。

        Note:
            清空是"删表重建"语义（Chroma 的最高效清空方式），不是逐条删除。
        """
        # 同样显式拒绝：清空影响面大，必须由后端明确声明支持。
        raise NotImplementedError("clear() is not supported by this vector store")

    def get_by_ids(
        self, ids: list[str], trace: Any | None = None, **kwargs: Any
    ) -> list[dict[str, Any]]:
        """按 ID 批量回查记录（可选能力）。

        Args:
            ids: 待回查的主键列表（顺序即输出顺序）。
            trace: 可选 ``TraceContext``，保留透传。
            **kwargs: 后端私有参数。

        Returns:
            与 ``ids`` 等长的列表；每项 ``{"id": str, "text": str, "metadata": dict}``，
            **未命中的位置必须是空 dict ``{}``**。

        Raises:
            NotImplementedError: 当前后端不支持按 ID 回查时（默认行为）。

        Note:
            "未命中补 ``{}`` 且保持顺序"是 SparseRetriever 的硬依赖（规格 8.5）：
            它按 BM25 分数顺序拼装 final_results，任何重排或丢位都会让正文与分数错配。
        """
        # 默认拒绝：get_by_ids 与 BM25 的 ID 对齐强绑定，缺失时应当尽早暴露而不是返回假数据。
        raise NotImplementedError("get_by_ids() is not supported by this vector store")

    # ------------------------------------------------------------------
    # 共享校验：所有后端复用同一套错误语义
    # ------------------------------------------------------------------

    def validate_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """校验并规范化一批待写入记录。

        Args:
            records: 原始记录列表，每项要求是 mapping，且含非空 ``id``(str)、
                非空 ``vector``(数值序列)；``metadata`` 可选（缺省或 None 均视为空 dict）。

        Returns:
            规范化后的**新列表**：每项 ``{"id": str, "vector": List[float],
            "metadata": Dict[str, Any]}``，与入参顺序一致。原始 dict 不被修改。

        Raises:
            ValueError: ``records`` 不是列表、为空列表，任意一条不是 mapping、
                缺 ``id``、``id`` 为空/非字符串、``vector`` 缺失/为空/含非数值、
                ``metadata`` 存在但不是 mapping 时。

        Note:
            这里把 ``vector`` 元素统一转成 ``float``：Chroma 会拒绝 numpy 标量混入的
            list，而转换发生在入库前，错误信息还能带上"第几条记录"的定位信息。
        """
        # Step 1: 先卡容器本身——传 None 或单个 dict 是最常见的调用笔误。
        if not isinstance(records, list):
            raise ValueError(
                f"records must be a list, got {type(records).__name__}"
            )
        # 空批次是上游调度错误的信号（例如切分/编码产出 0 条），静默成功会掩盖问题。
        if not records:
            raise ValueError("records must not be empty")

        normalized: list[dict[str, Any]] = []
        # Step 2: 逐条校验。用 enumerate 是为了错误信息能精确到"第 index 条"。
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise ValueError(
                    f"records[{index}] must be a mapping, got {type(record).__name__}"
                )

            # Step 3: id 是 upsert 的主键，必须是非空字符串（数字 id 会在 Chroma 侧被拒绝）。
            record_id = record.get("id")
            if not isinstance(record_id, str) or not record_id.strip():
                raise ValueError(
                    f"records[{index}]['id'] must be a non-empty string, "
                    f"got {record_id!r}"
                )

            # Step 4: vector 必须是非空数值序列；字符串是可迭代的，必须单独排除。
            vector = record.get("vector")
            if isinstance(vector, (str, bytes)) or not isinstance(vector, (list, tuple)):
                raise ValueError(
                    f"records[{index}]['vector'] must be a list of numbers, "
                    f"got {type(vector).__name__}"
                )
            if not vector:
                raise ValueError(f"records[{index}]['vector'] must not be empty")

            # Step 5: 元素逐个转 float；bool 是 int 子类，True/False 当向量分量属于明显误用。
            vector_values: list[float] = []
            for position, value in enumerate(vector):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(
                        f"records[{index}]['vector'][{position}] must be a number, "
                        f"got {type(value).__name__}"
                    )
                vector_values.append(float(value))

            # Step 6: metadata 可选；给了就必须是 mapping，None 等价于"没给"。
            raw_metadata = record.get("metadata")
            if raw_metadata is None:
                metadata: dict[str, Any] = {}
            elif isinstance(raw_metadata, Mapping):
                # 浅拷贝：调用方可能复用同一个 metadata 对象，新 dict 保证下游写字段不回流。
                metadata = dict(raw_metadata)
            else:
                raise ValueError(
                    f"records[{index}]['metadata'] must be a mapping, "
                    f"got {type(raw_metadata).__name__}"
                )

            normalized.append(
                {"id": record_id, "vector": vector_values, "metadata": metadata}
            )

        # Step 7: 返回全新列表——调用方改返回值不会影响其入参，便于重试与测试断言。
        return normalized

    def validate_query_vector(
        self, vector: Any, top_k: int | None = None
    ) -> None:
        """校验查询向量（以及可选的 top_k）。

        Args:
            vector: 查询向量，要求非空数值序列（list/tuple），字符串会被明确拒绝。
            top_k: 可选返回条数；给了就校验为正整数（bool 不算整数）。

        Returns:
            None（校验通过即静默返回）。

        Raises:
            ValueError: ``vector`` 不是 list/tuple、为空、或含非数值元素时；
                ``top_k`` 给了但不是正整数时。

        Note:
            查询向量**不做**长度与库内维度的一致性校验——维度信息属于后端连接的知识，
            基类不该凭空猜测；维度不符会在后端抛错并由子类包装成带上下文的异常。
        """
        # Step 1: 排除 None / str / numpy 之外的奇怪对象：字符串是"看起来像序列"的经典陷阱。
        if isinstance(vector, (str, bytes)) or not isinstance(vector, (list, tuple)):
            raise ValueError(
                f"query vector must be a list of numbers, got {type(vector).__name__}"
            )
        # Step 2: 空向量在余弦空间里没有定义，直接拒绝比让后端抛数学错误更可读。
        if not vector:
            raise ValueError("query vector must not be empty")

        # Step 3: 元素类型校验——这里不复制向量（查询是热路径，没必要为只读校验付拷贝成本）。
        for position, value in enumerate(vector):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"query vector[{position}] must be a number, "
                    f"got {type(value).__name__}"
                )

        # Step 4: top_k 只有显式传入时才校验，保持 validate_query_vector(vector) 的单参可用性。
        if top_k is not None:
            if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
                raise ValueError(
                    f"top_k must be a positive integer, got {top_k!r}"
                )
