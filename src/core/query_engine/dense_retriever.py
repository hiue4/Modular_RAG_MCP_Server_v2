"""稠密语义检索路：把查询向量化后在向量库中做近邻搜索。

为什么存在这个模块
------------------
混合检索的两条腿之一。稠密路负责"语义相近但字面不同"的召回（例如查询"大模型幻觉
怎么缓解"能命中"LLM hallucination mitigation"），这是 BM25 做不到的。本模块把
Embedding 与 VectorStore 两个可插拔组件粘合起来，并统一输出 ``RetrievalResult``。

它在流水线中的位置
------------------
    query 字符串
        └── DenseRetriever.retrieve()
              ├── Embedding.embed([query])          → 查询向量
              ├── VectorStore.query(vector, top_k)  → 原始 dict 命中
              └── _transform_results()              → List[RetrievalResult]
        └── HybridSearch（与 SparseRetriever 并行/串行合并）

设计原则：
- **依赖注入**：Embedding / VectorStore 全部从构造器传入，测试可注入假实现，
  生产由模块级工厂惰性创建（避免 core → libs 的导入环与冷启动重依赖）。
- **失败边界清晰**：参数错误抛 ``ValueError``，依赖缺失/后端故障抛 ``RuntimeError``，
  单条结果转换失败只 warning 跳过——一条坏数据不应毁掉整批召回。
- **契约归一**：无论底层向量库返回什么字段命名，这里都统一成 ``RetrievalResult``。

注意事项：
- 工厂函数里的 ``EmbeddingFactory`` / ``VectorStoreFactory`` 必须**函数内 import**：
  ``src/libs`` 下的实现会反向依赖 ``src.core``，模块级 import 会形成循环依赖。
- ``top_k`` 的语义是"最终返回条数"，与向量库的候选数一致；HybridSearch 可能传更大的
  候选池以供 RRF / Rerank 使用。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.core.settings import Settings
from src.core.types import RetrievalResult
from src.observability.logger import get_logger

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查期存在，运行期不导入重依赖
    from src.libs.embedding.base_embedding import BaseEmbedding
    from src.libs.vector_store.base_vector_store import BaseVectorStore

logger = get_logger("modular-rag.query_engine.dense_retriever")


class DenseRetriever:
    """稠密检索器：Embedding + VectorStore 的组合封装。

    职责：
    - 校验查询与依赖；
    - 把查询文本编码成向量并调用向量库；
    - 把原始 dict 结果转换成统一的 :class:`RetrievalResult`。

    设计原则：
    - 两个依赖都可注入，便于单元测试完全离线运行；
    - 所有后端异常都包装成带上下文消息的 ``RuntimeError``，让上层能定位是哪一步失败；
    - 单条结果转型失败只跳过该条（``logger.warning``），不中断整批。

    Attributes:
        _embedding_client: 嵌入客户端；未配置时为 None，由 ``retrieve`` 校验后拒绝服务。
        _vector_store: 向量库；未配置时为 None，由 ``retrieve`` 校验后拒绝服务。
        _default_top_k: 未显式传 ``top_k`` 时的默认召回数。
        _settings: 可选配置对象，仅用于构造期读取 ``retrieval.dense_top_k``。

    Example:
        >>> retriever = DenseRetriever(settings=None, default_top_k=3)
        >>> retriever.retrieve("RAG 是什么")
        Traceback (most recent call last):
        ...
        RuntimeError: DenseRetriever requires both an embedding client and a vector store

    Note:
        ``provider_name`` 属性供 trace 的 ``dense_retrieval.provider`` 字段使用；没有
        显式 provider 信息时会从依赖类名推断，再退化为 ``"unknown"``。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        embedding_client: BaseEmbedding | None = None,
        vector_store: BaseVectorStore | None = None,
        default_top_k: int = 10,
    ) -> None:
        """构造稠密检索器。

        Args:
            settings: 可选配置；提供时用 ``settings.retrieval.dense_top_k`` 覆盖
                ``default_top_k``。
            embedding_client: 可注入的嵌入客户端；None 表示未配置，调用 ``retrieve`` 会报错。
            vector_store: 可注入的向量库；None 同上。
            default_top_k: 默认召回条数；必须是正整数。

        Returns:
            None。

        Raises:
            ValueError: ``default_top_k`` 不是正整数时。

        Note:
            构造期不校验两个依赖是否非空：工厂可能先构造对象、再延迟注入（测试常用），
            真正的"必须能干活"校验放在 ``retrieve`` 入口。
        """
        self._settings = settings
        # 配置优先级：settings 中的用户配置 > 构造参数默认值（测试常直接传参数）。
        if settings is not None:
            self._default_top_k = int(settings.retrieval.dense_top_k)
        else:
            self._default_top_k = int(default_top_k)
        # 默认召回数必须为正，否则向量库会收到 0 条请求，检索静默失效。
        if self._default_top_k < 1:
            raise ValueError("default_top_k must be a positive integer")
        self._embedding_client = embedding_client
        self._vector_store = vector_store

    @property
    def provider_name(self) -> str:
        """返回用于 trace 展示的 provider 描述。

        Args:
            无。
        Returns:
            形如 ``"openai/chroma"`` 的字符串；无法推断时返回 ``"unknown"``。

        Raises:
            无。

        Note:
            trace 只要求一个可读标识，不参与路由逻辑，因此这里做尽力而为的推断：
            优先 settings，其次依赖类名，最后 unknown。
        """
        parts: list[str] = []
        # 优先使用配置里的 provider 名：它们与 settings.yaml 的写法一致，Dashboard 可读。
        if self._settings is not None:
            parts.append(str(getattr(self._settings.embedding, "provider", "unknown")))
            parts.append(str(getattr(self._settings.vector_store, "provider", "unknown")))
        if not parts:
            # 没有 settings 时从注入对象的类名反推（如 FakeEmbedding → fake）。
            for dependency in (self._embedding_client, self._vector_store):
                if dependency is None:
                    continue
                parts.append(type(dependency).__name__.lower())
        # 空列表/空字符串统一退化为 unknown，保证 trace 字段永远是字符串。
        return "/".join(part for part in parts if part) or "unknown"

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """执行一次稠密检索。

        Args:
            query: 查询文本；不能为空白字符串。
            top_k: 返回条数上限；None 表示使用构造期的默认值。
            filters: 传给向量库的元数据过滤条件；None 表示不过滤。
            trace: 可选 TraceContext；会透传给 Embedding 与 VectorStore 供其埋点。

        Returns:
            ``RetrievalResult`` 列表，顺序与向量库返回的相似度降序一致；单条转换失败
            的结果被跳过，因此长度可能小于 ``top_k``。

        Raises:
            ValueError: ``query`` 非字符串/空白，或 ``top_k`` 不是正整数。
            RuntimeError: 未注入依赖、Embedding 失败、VectorStore 查询失败时。

        Note:
            这里不负责 RRF 融合，也不修改分数：分数语义由向量库决定（Chroma 为
            ``1 - distance/2``），保证"越高越相关"的全项目约定。
        """
        # Step 1: 入口校验——先查参数再查依赖，确保错误信息指向真正的问题。
        self._validate_query(query)
        self._validate_dependencies()

        # Step 2: 计算本次实际召回数；None 才用默认值，0/负数视为非法。
        effective_top_k = self._default_top_k if top_k is None else top_k
        if not isinstance(effective_top_k, int) or isinstance(effective_top_k, bool):
            raise ValueError("top_k must be a positive integer")
        if effective_top_k < 1:
            raise ValueError("top_k must be a positive integer")

        # Step 3: 查询向量化。embed 的契约是"返回与输入等长的向量列表"，因此取 [0]。
        # 任何后端异常都包装成 RuntimeError，并保留原始异常作为 __cause__ 便于排查。
        embedding_client = self._embedding_client
        if embedding_client is None:  # 理论上前面的校验已拦截，这里只为类型收窄
            raise RuntimeError("DenseRetriever requires both an embedding client and a vector store")
        try:
            query_vectors = embedding_client.embed([query], trace=trace)
        except Exception as exc:  # noqa: BLE001 - 需要把任意后端异常统一成 RuntimeError
            logger.warning("Failed to embed query: %s", exc)
            raise RuntimeError(f"Failed to embed query: {exc}") from exc

        # 空向量列表意味着后端违约；继续取 [0] 会抛 IndexError，这里提前给出清晰错误。
        if not query_vectors:
            raise RuntimeError("Failed to embed query: embedding client returned no vectors")
        query_vector = query_vectors[0]

        # Step 4: 向量库近邻查询。filters 原样透传，具体过滤语法由存储实现解释。
        vector_store = self._vector_store
        if vector_store is None:  # 同样只为类型收窄
            raise RuntimeError("DenseRetriever requires both an embedding client and a vector store")
        try:
            raw_results = vector_store.query(
                vector=query_vector,
                top_k=effective_top_k,
                filters=filters,
                trace=trace,
            )
        except Exception as exc:  # noqa: BLE001 - 同上，统一错误边界
            logger.warning("Failed to query vector store: %s", exc)
            raise RuntimeError(f"Failed to query vector store: {exc}") from exc

        # Step 5: dict → RetrievalResult 的归一化；单条坏数据在内部被跳过。
        return self._transform_results(raw_results)

    @staticmethod
    def _validate_query(query: str) -> None:
        """校验查询文本。

        Args:
            query: 待校验的查询。

        Returns:
            None。

        Raises:
            ValueError: ``query`` 不是字符串或去空白后为空时。

        Note:
            不做长度上限：Embedding 后端各自有 token 上限，越权截断会悄悄改变语义。
        """
        # 非 str 的输入（None/dict/list）常来自 MCP 工具参数解析失败，必须显式拦截。
        if not isinstance(query, str):
            raise ValueError("Query must be a non-empty string")
        if not query.strip():
            raise ValueError("Query must be a non-empty string")

    def _validate_dependencies(self) -> None:
        """校验两个必需依赖都已注入。

        Args:
            无。
        Returns:
            None。

        Raises:
            RuntimeError: ``embedding_client`` 或 ``vector_store`` 为 None 时。

        Note:
            依赖缺失属于"装配错误"而不是"用户输入错误"，因此用 RuntimeError 而非
            ValueError，方便 MCP 层将其归为内部错误而非参数错误。
        """
        # 两个依赖缺一不可：缺 Embedding 无法生成查询向量，缺 VectorStore 无处检索。
        if self._embedding_client is None or self._vector_store is None:
            raise RuntimeError(
                "DenseRetriever requires both an embedding client and a vector store"
            )

    def _transform_results(self, raw_results: Any) -> list[RetrievalResult]:
        """把向量库返回的原始 dict 列表转换为统一的 ``RetrievalResult``。

        Args:
            raw_results: 向量库返回结构，约定为 ``[{"id","score","text","metadata"}]``；
                允许 ``chunk_id`` 作为 ``id`` 的别名、允许 text 缺失。

        Returns:
            ``RetrievalResult`` 列表；无法解析的单条记录会被 warning 并跳过。

        Raises:
            无。批量转换绝不因为单条坏数据而整体失败——召回结果宁可少一条，也不能全丢。

        Note:
            文本优先取 ``text`` 字段，其次回退 ``metadata["text"]``：部分向量库把正文
            存在 metadata 里（ChromaStore 的 documents 列即来自 metadata["text"]）。
        """
        # 非列表（None / 单 dict）视为后端违约：记录 warning 后返回空列表，不影响上层编排。
        if not isinstance(raw_results, list):
            logger.warning("Vector store returned non-list results: %s", type(raw_results).__name__)
            return []

        results: list[RetrievalResult] = []
        for item in raw_results:
            # 逐条 try：一条记录的字段缺失/类型错误不应该让其余 19 条好结果陪葬。
            try:
                if not isinstance(item, dict):
                    raise TypeError(f"result item must be a dict, got {type(item).__name__}")
                chunk_id = item.get("id") or item.get("chunk_id")
                if not chunk_id:
                    raise ValueError("result item is missing 'id'")
                metadata = item.get("metadata")
                if not isinstance(metadata, dict):
                    metadata = {}
                # 文本回退链：顶层 text → metadata.text → 空串（允许纯元数据命中）。
                text = item.get("text")
                if not isinstance(text, str) or not text:
                    text = metadata.get("text", "")
                results.append(
                    RetrievalResult(
                        chunk_id=str(chunk_id),
                        score=float(item.get("score", 0.0)),
                        text=str(text),
                        metadata=dict(metadata),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - 单条结果转换失败按契约跳过
                logger.warning("Skipping malformed dense result %r: %s", item, exc)
        return results


def create_dense_retriever(
    settings: Settings,
    embedding_client: BaseEmbedding | None = None,
    vector_store: BaseVectorStore | None = None,
) -> DenseRetriever:
    """构造 DenseRetriever；未注入的依赖用工厂惰性创建。

    Args:
        settings: 全局配置，用于读取 ``retrieval.dense_top_k`` 与 provider 路由。
        embedding_client: 可选的嵌入客户端；None 时调用 ``EmbeddingFactory.create``。
        vector_store: 可选的向量库；None 时调用 ``VectorStoreFactory.create``。

    Returns:
        装配完成的 :class:`DenseRetriever`。

    Raises:
        RuntimeError: 工厂实例化失败（如缺少 API Key）时，由工厂自行包装。
        ValueError: ``settings.retrieval.dense_top_k`` 非法时。

    Example:
        >>> retriever = create_dense_retriever(load_settings())
        >>> retriever.provider_name
        'openai/chroma'

    Note:
        **惰性 import 是硬性要求**：``src.libs.embedding`` / ``src.libs.vector_store``
        会导入 ``src.core`` 的类型，若在模块顶层 import 本函数会形成循环依赖。
        7.3–7.7 的所有工厂函数都遵循这一模式。
    """
    # 只有缺依赖时才 import 工厂：测试注入假实现时完全不会触碰 libs 里的重依赖。
    if embedding_client is None:
        from src.libs.embedding.embedding_factory import EmbeddingFactory

        embedding_client = EmbeddingFactory.create(settings)
    if vector_store is None:
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        vector_store = VectorStoreFactory.create(settings)

    return DenseRetriever(
        settings=settings,
        embedding_client=embedding_client,
        vector_store=vector_store,
    )
