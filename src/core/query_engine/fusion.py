"""倒数排名融合（Reciprocal Rank Fusion, RRF）：把多路排序列表合并成一个稳定排序。

为什么存在这个模块
------------------
稠密检索与 BM25 的分数尺度完全不同（余弦相似度 vs 无上界的 BM25 分），直接加权求和
会让某一路垄断结果。RRF 只使用**排名**：第 r 名贡献 ``1/(k+r)``，因此两路天然可比，
且对"某一路分数特别大"不敏感。原论文（Cormack et al., 2009）推荐 ``k=60``。

它在流水线中的位置
------------------
    DenseRetriever  ──> List[RetrievalResult] ─┐
                                               ├── RRFFusion.fuse() ──> 融合排序
    SparseRetriever ──> List[RetrievalResult] ─┘
        └── HybridSearch._fuse_results() → trace 埋点 fusion → 后置过滤

设计原则：
- **只依赖排名**：输入分数的绝对值不参与计算，换 Embedding 模型无需调参。
- **确定性**：同分时按 ``chunk_id`` 升序，保证同一批输入永远得到同一顺序，测试可断言。
- **首次出现者保留文本/元数据**：同一 chunk 在两路都命中时，保留先出现的那份内容，
  避免用后一路可能为空的 text 覆盖好数据。
- **可加权**：``fuse_with_weights`` 支持给某一路更高话语权（如稠密权重 1.2）。

注意事项：
- 本模块**不写 trace**：``fusion`` 阶段的埋点由 ``HybridSearch._fuse_results`` 统一负责，
  在这里重复记录会让同一次查询出现两条 fusion 阶段，破坏 6.3 的阶段序列契约。
- ``score`` 字段输出的是 RRF 融合分（通常 0.01~0.03 量级），不再是原始检索分；
  Dashboard 展示"相关度百分比"时应使用 Rerank 分或自行归一化。
"""

from __future__ import annotations

from typing import Any

from src.core.types import RetrievalResult
from src.observability.logger import get_logger

logger = get_logger("modular-rag.query_engine.fusion")

# 原论文推荐的平滑常数：k 越大，排名靠前与靠后的贡献差距被压得越平。
DEFAULT_K = 60


class RRFFusion:
    """倒数排名融合器。

    职责：
    - 对多路 ``RetrievalResult`` 列表按 1 基排名累加 ``1/(k+rank)``；
    - 合并同一 chunk 的多路贡献；
    - 输出按融合分降序、同分按 chunk_id 升序的确定性列表。

    设计原则：
    - 输入只读：不修改传入的列表与结果对象，输出全是新构造的 ``RetrievalResult``；
    - 空输入语义明确：外层空列表是编程错误（ValueError），全为空子列表是"没召回"（[]）；
    - 权重可选：默认等权，需要时用 ``fuse_with_weights``。

    Attributes:
        DEFAULT_K: 类级别名，等于模块级 :data:`DEFAULT_K`，方便 ``RRFFusion.DEFAULT_K`` 读取。
        _k: RRF 平滑常数，必须为正整数。

    Example:
        >>> a = RetrievalResult(chunk_id="a", score=0.9, text="A", metadata={})
        >>> b = RetrievalResult(chunk_id="b", score=0.8, text="B", metadata={})
        >>> fused = RRFFusion(k=60).fuse([[a, b], [b]])
        >>> round(fused[0].score, 6)
        0.032522
        >>> fused[0].chunk_id
        'b'

    Note:
        融合后的 ``score`` 只是相对排序依据，不应拿去做阈值过滤（不同 query 的 RRF 分
        尺度依赖命中路数，不具可比性）。
    """

    # 类级别名：部分调用方/测试习惯通过 ``RRFFusion.DEFAULT_K`` 读取默认值。
    DEFAULT_K: int = DEFAULT_K

    def __init__(self, k: int = DEFAULT_K) -> None:
        """构造融合器。

        Args:
            k: 平滑常数；默认 :data:`DEFAULT_K`（60）。

        Returns:
            None。

        Raises:
            ValueError: ``k`` 不是正整数时。

        Note:
            ``k`` 为 0 虽然数学上可算，但会让第 1 名贡献 1.0、之后迅速衰减，失去 RRF
            的平滑意义，因此按规格要求拒绝非正整数。
        """
        # bool 是 int 的子类，True 作为 k 属于明显的用法错误，一并拒绝。
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        self._k = k

    @property
    def k(self) -> int:
        """返回平滑常数 k。

        Args:
            无。
        Returns:
            构造时传入的正整数。

        Raises:
            无。

        Note:
            暴露只读属性便于 trace / 测试断言融合参数。
        """
        return self._k

    def fuse(
        self,
        ranking_lists: list[list[RetrievalResult]],
        top_k: int | None = None,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """等权融合多路排序列表。

        Args:
            ranking_lists: 排序列表的列表；每个子列表按相关性降序，空子列表会被忽略。
            top_k: 返回条数上限；None 表示不截断。
            trace: 可选 TraceContext。本方法不写 trace（由编排层统一埋点），参数仅为
                与其它检索组件保持签名一致。

        Returns:
            ``RetrievalResult`` 列表，按 RRF 融合分降序、同分按 chunk_id 升序。

        Raises:
            ValueError: ``ranking_lists`` 不是 list、为空列表，或 ``top_k`` 非正整数时。

        Note:
            外层空列表与"全部子列表为空"的语义不同：前者说明调用方忘了跑检索，后者
            说明检索正常但没命中，因此一个抛错、一个返回空列表。
        """
        # Step 1: 基础校验。外层必须是 list，空列表是调用方的编排错误，直接抛出。
        if not isinstance(ranking_lists, list) or not ranking_lists:
            raise ValueError("ranking_lists must be a non-empty list of result lists")
        self._validate_top_k(top_k)

        # Step 2: 过滤空子列表；全部为空说明"两路都没召回"，返回空列表而不是抛错。
        non_empty_lists = self._filter_empty_lists(ranking_lists)
        if not non_empty_lists:
            return []

        # Step 3: 等权累加每个 chunk 的 1/(k+rank) 贡献，并记录首次出现的文本/元数据。
        weights = [1.0] * len(non_empty_lists)
        scores, first_seen = self._accumulate(non_empty_lists, weights)

        # Step 4: 构造新结果对象。复制 metadata 防止下游修改污染调用方持有的原始对象。
        fused = [
            RetrievalResult(
                chunk_id=chunk_id,
                score=score,
                text=first_seen[chunk_id].text,
                metadata=dict(first_seen[chunk_id].metadata),
            )
            for chunk_id, score in scores.items()
        ]

        # Step 5: 排序键 (-score, chunk_id)：分数降序，同分时 chunk_id 升序保证确定性。
        fused.sort(key=lambda item: (-item.score, item.chunk_id))

        # Step 6: 按 top_k 截断；None 表示全量返回。
        if top_k is not None:
            fused = fused[:top_k]
        return fused

    def fuse_with_weights(
        self,
        ranking_lists: list[list[RetrievalResult]],
        weights: list[float],
        top_k: int | None = None,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """带权融合多路排序列表。

        Args:
            ranking_lists: 排序列表的列表；每个子列表按相关性降序。
            weights: 与 ``ranking_lists`` 等长的权重列表；每路贡献为
                ``weight * 1/(k+rank)``。权重必须非负。
            top_k: 返回条数上限；None 表示不截断。
            trace: 可选 TraceContext；本方法不写 trace，语义同 :meth:`fuse`。

        Returns:
            ``RetrievalResult`` 列表，排序规则与 :meth:`fuse` 相同。

        Raises:
            ValueError: 列表为空、weights 长度不匹配、权重为负/非数值、``top_k`` 非法时。

        Note:
            权重为 0 表示"这一路只提供候选、不贡献分数"，仍会保留其首次出现的文本，
            这样某一路被降权但唯一召回的 chunk 仍有机会进入结果。
        """
        # Step 1: 基础校验与 fuse 一致；权重长度必须与原始列表严格等长（含空子列表）。
        if not isinstance(ranking_lists, list) or not ranking_lists:
            raise ValueError("ranking_lists must be a non-empty list of result lists")
        self._validate_weights(weights, expected_length=len(ranking_lists))
        self._validate_top_k(top_k)

        # Step 2: 空子列表仍参与权重下标对齐，但不会贡献分数。
        non_empty_lists: list[list[RetrievalResult]] = []
        effective_weights: list[float] = []
        for index, ranking in enumerate(ranking_lists):
            if not isinstance(ranking, list):
                raise ValueError("Each ranking list must be a list")
            if ranking:
                non_empty_lists.append(ranking)
                effective_weights.append(float(weights[index]))
        if not non_empty_lists:
            return []

        # Step 3: 加权累加；其余步骤与等权融合完全一致，保证两种入口行为可预测。
        scores, first_seen = self._accumulate(non_empty_lists, effective_weights)
        fused = [
            RetrievalResult(
                chunk_id=chunk_id,
                score=score,
                text=first_seen[chunk_id].text,
                metadata=dict(first_seen[chunk_id].metadata),
            )
            for chunk_id, score in scores.items()
        ]
        fused.sort(key=lambda item: (-item.score, item.chunk_id))
        if top_k is not None:
            fused = fused[:top_k]
        return fused

    def _accumulate(
        self,
        ranking_lists: list[list[RetrievalResult]],
        weights: list[float],
    ) -> tuple[dict[str, float], dict[str, RetrievalResult]]:
        """累加每路每个 chunk 的 RRF 贡献。

        Args:
            ranking_lists: 非空且已过滤的排序列表。
            weights: 与 ``ranking_lists`` 等长的权重列表。

        Returns:
            ``(scores, first_seen)``：scores 是 chunk_id → 融合分；first_seen 是
            chunk_id → 第一次出现时的 ``RetrievalResult``（用于取文本/元数据）。

        Raises:
            无。单条非法结果会被 warning 跳过，不影响其余结果。

        Note:
            排名是**1 基**的：列表第一个元素 rank=1，贡献 ``1/(k+1)``。若误用 0 基，
            第 1 名会得到 ``1/k``，与论文公式不一致且让所有分数整体偏移。
        """
        scores: dict[str, float] = {}
        first_seen: dict[str, RetrievalResult] = {}

        for list_index, ranking in enumerate(ranking_lists):
            # 权重在列表级别读取一次，循环内复用，避免每个结果重复索引。
            weight = weights[list_index]
            for rank, item in enumerate(ranking, start=1):
                # 容错：非 RetrievalResult 的条目（如 mock 返回 dict）跳过而不是炸掉整批。
                if not isinstance(item, RetrievalResult):
                    logger.warning(
                        "Skipping non-RetrievalResult item in ranking list %d: %r",
                        list_index,
                        item,
                    )
                    continue
                chunk_id = item.chunk_id
                # 首次出现时记录内容：同一 chunk 在两路命中时，先出现的那份胜出。
                if chunk_id not in first_seen:
                    first_seen[chunk_id] = item
                # 1 基排名贡献；同一路内重复的 chunk_id 会重复累加（按规格不在此去重）。
                scores[chunk_id] = scores.get(chunk_id, 0.0) + weight * (1.0 / (self._k + rank))
        return scores, first_seen

    @staticmethod
    def _filter_empty_lists(
        ranking_lists: list[list[RetrievalResult]],
    ) -> list[list[RetrievalResult]]:
        """过滤空子列表并校验每个子列表类型。

        Args:
            ranking_lists: 原始排序列表集合。

        Returns:
            仅含非空子列表的新列表，保持原始顺序。

        Raises:
            ValueError: 某个子列表不是 list 时。

        Note:
            保留原始顺序很重要：等权融合下顺序不影响分数，但 ``first_seen`` 的文本
            取自先出现的列表，因此顺序会决定"用哪一路的正文"。
        """
        non_empty: list[list[RetrievalResult]] = []
        for ranking in ranking_lists:
            if not isinstance(ranking, list):
                raise ValueError("Each ranking list must be a list")
            if ranking:
                non_empty.append(ranking)
        return non_empty

    @staticmethod
    def _validate_top_k(top_k: int | None) -> None:
        """校验 top_k 参数。

        Args:
            top_k: 待校验的截断条数；None 合法。

        Returns:
            None。

        Raises:
            ValueError: ``top_k`` 不是正整数（None 除外）时。

        Note:
            0 会让融合结果永远为空，属于明显的配置错误；负数在切片时语义诡异，一并拒绝。
        """
        if top_k is None:
            return
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer or None")

    @staticmethod
    def _validate_weights(weights: list[float], expected_length: int) -> None:
        """校验权重列表的长度与非负性。

        Args:
            weights: 调用方传入的权重列表。
            expected_length: 期望长度（等于 ranking_lists 的长度）。

        Returns:
            None。

        Raises:
            ValueError: weights 不是 list/tuple、长度不匹配、含非数值或负值时。

        Note:
            长度校验必须在过滤空子列表**之前**完成：否则调用方少传一个权重会被
            "过滤后恰好对齐"掩盖，变成难以发现的错配。
        """
        if not isinstance(weights, (list, tuple)):
            raise ValueError("weights must be a list of numbers")
        if len(weights) != expected_length:
            raise ValueError(
                f"weights length ({len(weights)}) must match ranking_lists length "
                f"({expected_length})"
            )
        for weight in weights:
            # bool 同样是 int，True/False 作为权重属于用法错误。
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ValueError("weights must contain only numbers")
            if weight < 0:
                raise ValueError("weights must be non-negative")


def rrf_score(rank: int, k: int = DEFAULT_K) -> float:
    """计算单个排名的 RRF 贡献。

    Args:
        rank: 1 基排名；第 1 名传入 1。
        k: 平滑常数，默认 :data:`DEFAULT_K`（60）。

    Returns:
        ``1 / (k + rank)``。

    Raises:
        ValueError: ``rank`` 或 ``k`` 不是正整数时。

    Example:
        >>> rrf_score(1, k=60)
        0.01639344262295082

    Note:
        本函数是 :meth:`RRFFusion._accumulate` 的公式单一来源；若未来调整公式，只改这里
        与调用点，避免两处公式漂移。
    """
    # 排名与 k 都必须是正整数：rank=0 会让第 0 名比第 1 名得分更高，破坏排序语义。
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("rank must be a positive integer")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    return 1.0 / (k + rank)
