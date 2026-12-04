"""Cross-Encoder 精排后端：用句对打分模型对候选做一次批量重排。

为什么存在这个模块
------------------
RRF 融合后的排序只反映"多路召回的相对一致性"，不反映"这段文本是否真的回答了问题"。
Cross-Encoder（如 ``cross-encoder/ms-marco-MiniLM-L-6-v2``）把 ``(query, passage)``
成对送进模型，直接输出相关性分——这是本项目的"高精度但较慢"路线。它被放在
libs 层作为可插拔后端，CoreReranker 负责在它失败时降级为原序。

它在流水线中的位置
------------------
    RRFFusion → CoreReranker → CrossEncoderReranker.rerank → rerank_score 降序 → 响应层

设计原则：
- **一次性批量打分**：``model.predict(pairs)`` 一次调用完成全部句对推理，
  比逐条 predict 快一个数量级（模型加载与批处理的固定开销只付一次）。
- **纯函数式重排**：不修改入参候选，逐条浅拷贝后写 ``rerank_score``，原 ``score`` 保留。
- **失败即抛**：模型不可用/推理失败抛 ``CrossEncoderRerankError``，**绝不内部降级**
  （规格 8.9 第 6 条）——是否回退原序由 CoreReranker 统一决策并记录 ``used_fallback``。

注意事项：
- ``timeout`` 参数**只保存为属性，不做强制超时**（规格 8.9 第 5 条）。它的语义是
  "暴露给上游的降级提示信号"：CoreReranker / 工具层可以读这个值决定是否值得等待，
  但本模块不会起线程、不会中断 predict。真正的熔断必须由调用方（线程池 timeout）实现，
  因为 ``model.predict`` 是同步 C/Rust 调用，Python 层无法安全中断。
- 模型加载是**构造期**行为（可能触发网络下载权重）；单元测试请通过 ``model=`` 注入假模型，
  不要依赖真实下载。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.core.settings import Settings
from src.libs.reranker.base_reranker import BaseReranker
from src.observability.logger import get_logger

logger = get_logger("modular-rag.reranker.cross_encoder")

# 默认模型名：与 config/settings.yaml 的 rerank.model 保持一致，供 settings=None 的降级路径使用。
DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderRerankError(RuntimeError):
    """Cross-Encoder 精排失败。

    继承 ``RuntimeError`` 而非 ``ValueError``：模型缺失、推理失败、输出长度不匹配
    都属于"运行期环境/资源问题"，不是调用方参数写错。上游 CoreReranker 只捕获
    ``Exception`` 做降级，因此继承哪一支都不影响降级，但语义上必须是 RuntimeError。

    Example:
        >>> raise CrossEncoderRerankError("model unavailable")
        Traceback (most recent call last):
            ...
        src.libs.reranker.cross_encoder_reranker.CrossEncoderRerankError: model unavailable
    """


class CrossEncoderReranker(BaseReranker):
    """基于 sentence-transformers CrossEncoder 的精排后端。

    职责：
        加载（或注入）一个句对打分模型，对 ``(query, passage)`` 批量打分并按分数重排。

    设计原则：
        - **可注入**：``model`` 非 None 时直接使用，测试无需下载权重。
        - **延迟导入**：``sentence_transformers`` 只在真正需要加载模型时才 import，
          保证 ``NoneReranker`` 路径不会被这个重依赖拖慢。
        - **不可变重排**：只写 ``rerank_score``，不覆盖上一阶段的 ``score``。

    Attributes:
        timeout: 降级提示信号（秒）。**仅保存，不实现强制超时**，语义见模块 docstring。
        model: 底层打分模型对象（需提供 ``predict(pairs)``）。

    Example:
        >>> class FakeModel:
        ...     def predict(self, pairs):
        ...         return [0.2, 0.9]
        >>> reranker = CrossEncoderReranker(model=FakeModel())
        >>> out = reranker.rerank("q", [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}])
        >>> [item["id"] for item in out]
        ['b', 'a']
        >>> out[0]["rerank_score"]
        0.9

    Note:
        ``predict`` 返回 numpy 数组（``.tolist()`` 可转 list）或普通 list 都能处理；
        每个句对若返回数组（部分模型返回 shape=(n,1)），取第 0 个元素作为分数。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        model: Any | None = None,
        timeout: float = 10.0,
        **kwargs: Any,
    ) -> None:
        """构造精排后端（必要时加载模型）。

        Args:
            settings: 完整 ``Settings``；读取 ``settings.rerank.model`` 作为模型名。
                None 时回退到 :data:`DEFAULT_CROSS_ENCODER_MODEL`。
            model: 已加载的模型对象（测试通道）；非 None 时**跳过**模型加载。
            timeout: 降级提示信号（秒），仅保存为属性，不做运行期熔断。
            **kwargs: 支持 ``model_name`` 覆盖模型名（其余键忽略）。

        Returns:
            无（构造器）。

        Raises:
            CrossEncoderRerankError: ``sentence_transformers`` 未安装、模型名非法、
                权重下载失败或模型初始化异常时。

        Note:
            构造期就可能产生网络访问（首次下载权重），部署时建议预下载或指定本地路径。
        """
        # Step 1: 保存 settings 与 timeout。timeout 只作为属性暴露，不参与任何控制流。
        self._settings = settings
        self.timeout: float = float(timeout)

        # Step 2: 模型来源二选一——注入优先（测试/复用），否则按配置加载。
        self._model = model if model is not None else self._load_model(settings, **kwargs)

        logger.debug(
            "CrossEncoderReranker ready: model=%s timeout=%.1fs (advisory only)",
            type(self._model).__name__,
            self.timeout,
        )

    @property
    def model(self) -> Any:
        """底层模型对象。

        Args:
            无（属性访问）。

        Returns:
            提供 ``predict(pairs)`` 的模型实例。

        Raises:
            无。

        Note:
            暴露成只读属性便于测试断言"注入的模型确实被使用"，也便于上层在
            Dashboard 上展示模型类型。
        """
        return self._model

    def _load_model(self, settings: Settings | None, **kwargs: Any) -> Any:
        """按配置加载 CrossEncoder 模型。

        Args:
            settings: 完整 Settings 或 None。
            **kwargs: 支持 ``model_name`` 显式覆盖。

        Returns:
            初始化完成的 ``sentence_transformers.CrossEncoder`` 实例。

        Raises:
            CrossEncoderRerankError: 依赖缺失、模型名非法或加载失败时。

        Note:
            模型名解析链：``kwargs['model_name']`` → ``settings.rerank.model`` →
            :data:`DEFAULT_CROSS_ENCODER_MODEL`（与规格 8.6 的解析顺序一致）。
        """
        # Step 1: 解析模型名。settings 可能是 None（依赖注入降级路径），因此逐级兜底。
        configured_model = (
            settings.rerank.model
            if settings is not None and getattr(settings, "rerank", None) is not None
            else None
        )
        model_name = kwargs.get("model_name") or configured_model or DEFAULT_CROSS_ENCODER_MODEL

        # Step 2: 延迟导入 sentence_transformers。它依赖 torch，导入成本高，不能放模块顶层。
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - 取决于运行环境是否装了该依赖
            raise CrossEncoderRerankError(
                "sentence-transformers is not installed; install it or use "
                "rerank.provider='none'. Original error: "
                f"{exc}"
            ) from exc

        # Step 3: 真正加载模型。首次调用可能下载权重，失败必须带上模型名便于排查。
        try:
            loaded = CrossEncoder(model_name)
        except Exception as exc:  # noqa: BLE001 - 网络/磁盘/模型格式异常类型不稳定
            raise CrossEncoderRerankError(
                f"Failed to load cross-encoder model '{model_name}': {exc}"
            ) from exc

        logger.debug("Loaded cross-encoder model '%s'", model_name)
        return loaded

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """用 Cross-Encoder 对候选批量打分并重排。

        Args:
            query: 用户查询文本（非空）。
            candidates: 候选列表；空列表直接返回 ``[]``。
            trace: 可选 ``TraceContext``；本层不埋点（CoreReranker 记录 ``rerank`` 阶段）。
            **kwargs: ``top_k`` 表示重排后保留条数；缺省为 ``len(candidates)``。

        Returns:
            浅拷贝后的候选列表，新增 ``rerank_score`` 字段，按 ``rerank_score`` 降序，
            最多 ``top_k`` 条。分数相同时保持原始相对顺序（稳定排序）。

        Raises:
            ValueError: query 为空、candidates 非列表、``top_k`` 非正整数时。
            CrossEncoderRerankError: 模型推理失败或输出条数与候选数不一致时。

        Note:
            本方法**不做内部降级**：任何推理失败都抛 ``CrossEncoderRerankError``，
            由 CoreReranker 决定是否回退原序（规格 8.6 / 8.9 第 6 条）。
        """
        # Step 1: 统一校验入参（空 query 与非法候选在基类里已定义好错误语义）。
        self.validate_query(query)
        self.validate_candidates(candidates)

        # Step 2: 空候选无需推理——模型对空 batch 的行为因版本而异，短路最稳。
        if not candidates:
            return []

        # Step 3: 解析并校验 top_k。默认不截断；显式传入时必须是正整数。
        raw_top_k = kwargs.get("top_k", len(candidates))
        if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {raw_top_k!r}")
        top_k = raw_top_k

        # Step 4: 句对构造 → 批量打分 → 写分排序。三步都是"全有或全无"，失败即抛。
        try:
            pairs = self._prepare_pairs(query, candidates)
            scores = self._score_pairs(pairs)
            results = self._attach_scores_and_sort(candidates, scores, top_k)
        except CrossEncoderRerankError:
            # 已经是专用异常，直接透传，避免二次包装丢失原始上下文。
            raise
        except Exception as exc:  # noqa: BLE001 - 任何未预期异常都归一为精排失败
            raise CrossEncoderRerankError(
                f"Cross-encoder rerank failed: {exc}"
            ) from exc

        logger.debug(
            "Cross-encoder reranked %d candidates -> kept %d",
            len(candidates),
            len(results),
        )
        return results

    def _prepare_pairs(
        self, query: str, candidates: list[dict[str, Any]]
    ) -> list[tuple[str, str]]:
        """把候选列表转换成模型需要的 ``(query, passage)`` 句对。

        Args:
            query: 用户查询文本。
            candidates: 候选列表。

        Returns:
            等长的句对列表，顺序与 ``candidates`` 一致。

        Raises:
            无。缺失文本的候选用空串占位（分数会很低，等价于自然降权）。

        Note:
            文本键兼容 ``text`` / ``content``：Response 层与 RetrievalResult 两种键都出现过，
            这里做一次归一化，避免精排因字段名差异整批失效。
        """
        # 复用静态提取器，保持"文本键兼容"逻辑只有一处实现。
        return [(query, _candidate_text(candidate)) for candidate in candidates]

    def _score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """对句对做一次性批量打分。

        Args:
            pairs: ``(query, passage)`` 句对列表。

        Returns:
            与句对等长的 float 分数列表。

        Raises:
            CrossEncoderRerankError: ``model.predict`` 抛错，或输出不是可迭代的数值序列时。

        Note:
            ``model.predict`` 返回 numpy ndarray（可 ``.tolist()``）或 list；
            某些模型的输出是 shape=(n,1) 的二维数组，这里统一取第 0 列。
        """
        # Step 1: 批量推理。一次调用完成全部句对——这是本模块的性能关键点。
        try:
            raw_scores = self._model.predict(pairs)
        except Exception as exc:  # noqa: BLE001 - 模型内部异常类型不可控
            raise CrossEncoderRerankError(
                f"Cross-encoder predict failed: {exc}"
            ) from exc

        # Step 2: numpy → 原生 list（优先用 tolist，避免逐元素 numpy 标量转换的开销）。
        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()

        # Step 3: 逐项转 float。二维输出的情况（每个句对返回 [score]）取第一个元素。
        try:
            scores: list[float] = []
            for item in raw_scores:
                if isinstance(item, (list, tuple)):
                    scores.append(float(item[0]))
                else:
                    scores.append(float(item))
        except (TypeError, IndexError, ValueError) as exc:
            raise CrossEncoderRerankError(
                f"Cross-encoder returned malformed scores: {exc}"
            ) from exc

        return scores

    def _attach_scores_and_sort(
        self,
        candidates: list[dict[str, Any]],
        scores: list[float],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """把分数写回候选浅拷贝，并按 ``rerank_score`` 降序截断。

        Args:
            candidates: 原始候选列表。
            scores: 与候选等长的分数列表。
            top_k: 保留条数上限。

        Returns:
            新的候选列表（每项是新 dict），按 ``rerank_score`` 降序，长度 ≤ ``top_k``。

        Raises:
            CrossEncoderRerankError: ``scores`` 长度与候选数不一致时（说明模型行为异常）。

        Note:
            排序键用 ``(-score, original_index)``：分数相同时按原顺序排列，
            保证同一输入的输出稳定可复现（测试与回归对比都依赖这一点）。
        """
        # Step 1: 长度不一致意味着模型把句对吞了或重复输出，无法对齐 id，必须报错。
        if len(scores) != len(candidates):
            raise CrossEncoderRerankError(
                f"Cross-encoder score count mismatch: {len(scores)} scores "
                f"for {len(candidates)} candidates"
            )

        # Step 2: 逐条浅拷贝 + 写新键 rerank_score。绝不覆盖原 score（对比展示需要两者共存）。
        decorated: list[tuple[int, dict[str, Any]]] = []
        for index, (candidate, score) in enumerate(zip(candidates, scores)):
            copied = dict(candidate)
            copied["rerank_score"] = float(score)
            decorated.append((index, copied))

        # Step 3: 稳定降序：先按分数降序，同分回落到原始下标升序。
        decorated.sort(key=lambda item: (-item[1]["rerank_score"], item[0]))

        # Step 4: 截断到 top_k。切片天然处理 top_k 大于候选数的情况。
        return [item[1] for item in decorated[:top_k]]


def _candidate_text(candidate: Mapping[str, Any]) -> str:
    """从候选字典里提取文本（兼容 ``text`` / ``content`` 两种键）。

    Args:
        candidate: 候选字典。

    Returns:
        文本字符串；两个键都缺失/为空时返回空串。

    Raises:
        无。非字符串值用 ``str()`` 兜底——精排不能因为上游塞了 int 就整批失败。

    Note:
        空串不是错误：模型会给出很低的分数，等价于"该候选不可用"，效果上比抛异常更温和；
        真正需要强校验的场景在上游（VectorUpserter 会要求 text 非空）。
    """
    # Step 1: 优先 text，其次 content，最后空串——顺序固定，保证行为可预期。
    for key in ("text", "content"):
        value = candidate.get(key)
        if isinstance(value, str) and value:
            return value
        if value is not None and not isinstance(value, str):
            # 非字符串（如 dict/list）用 str() 兜底，至少让模型看到"有内容"。
            return str(value)
    return ""
