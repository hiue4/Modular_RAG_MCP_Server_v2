"""核心层重排调度器：包装 libs 精排后端，并在失败时优雅降级。

为什么存在这个模块
------------------
精排（rerank）是查询链路的最后一道质量闸门：它用更贵的模型（CrossEncoder / LLM）
对融合后的少量候选重新打分，把真正相关的文档顶到前面。但精排后端也是最容易失败的
一环：模型没下载、LLM API 超时、Key 过期。本模块的职责就是"让精排可以失败"——
后端异常时返回原序并打上降级标记，而不是让整个查询报错。

它在流水线中的位置
------------------
    HybridSearch.search() → List[RetrievalResult]（融合后）
        └── CoreReranker.rerank()
              ├── RerankerFactory.create()（或在 disabled 时 NoneReranker）
              ├── BaseReranker.rerank(query, candidates)
              ├── _candidates_to_results()（追加 original_score/rerank_score/reranked）
              └── RerankResult（含 used_fallback / reranker_type / original_order）
        └── ResponseBuilder（引用与 Markdown）

设计原则：
- **默认安全**：``fallback_on_error=True`` 时任何后端异常都降级为原序，查询永不因精排崩掉。
- **降级可观测**：``used_fallback`` / ``fallback_reason`` / metadata 的
  ``rerank_fallback`` 标记让 CLI 与 Dashboard 能明确显示"这次没重排"。
- **不修改输入**：所有输出都是新的 ``RetrievalResult``，原结果对象的 score/metadata
  保持不变，方便工具层做"重排前后对比"。
- **配置驱动**：enabled/provider/top_k 全部来自 ``settings.rerank``；未配置段时禁用。

注意事项：
- ``NoneReranker`` 来自 ``src.libs.reranker.base_reranker``。为了让本模块在 libs 尚未
  安装/并行构建的中间态下也能 import，这里采用**函数内惰性 import**：真正的
  NoneReranker 存在时就用它；不存在时降级为内部 "无后端"（``_reranker is None``），
  行为等价于直通。生产装配完成后走的仍是规格指定的 NoneReranker。
- 后端返回的 ``rerank_score`` 才是新的排序依据；``original_score`` 只用于展示对比，
  绝不能再参与排序，否则降级/重排的语义会混乱。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.core.query_engine.hybrid_search import _snapshot_results
from src.core.settings import Settings
from src.core.types import RetrievalResult
from src.observability.logger import get_logger

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查期存在
    from src.libs.reranker.base_reranker import BaseReranker

logger = get_logger("modular-rag.query_engine.reranker")


class RerankError(RuntimeError):
    """精排失败且未启用降级时抛出的异常。

    设计原则：
    - 继承 ``RuntimeError``：精排失败属于运行时后端故障，不是用户参数错误；
    - 消息包含原始异常文本，便于 MCP 层在内部错误日志中定位。

    Example:
        >>> try:
        ...     raise RerankError("boom")
        ... except RuntimeError as exc:
        ...     str(exc)
        'boom'
    """


@dataclass
class RerankConfig:
    """精排运行参数。

    Attributes:
        enabled: 总开关；False 时 CoreReranker 直接原序返回，不创建后端。
        top_k: 精排后保留条数，默认 5。
        timeout: 后端超时提示信号（秒），默认 30.0。注意：本模块不强制中断后端调用，
            该值仅传给后端作为其内部超时/告警依据。
        fallback_on_error: 后端异常时是否降级为原序，默认 True。

    Raises:
        ValueError: ``top_k`` 不是正整数或 ``timeout`` 不是正数时。

    Example:
        >>> config = RerankConfig(top_k=3)
        >>> config.fallback_on_error
        True

    Note:
        ``timeout`` 不实现强制熔断是规格要求（见 8.6 CrossEncoderReranker 说明）：
        上游无法安全地 kill 一个正在推理的线程，熔断只能由后端自己实现。
    """

    enabled: bool = True
    top_k: int = 5
    timeout: float = 30.0
    fallback_on_error: bool = True

    def __post_init__(self) -> None:
        """校验数值参数。

        Args:
            无。

        Returns:
            None。

        Raises:
            ValueError: ``top_k`` 不是正整数，或 ``timeout`` 不是正数时。

        Note:
            ``timeout`` 允许小数（如 0.5s），但必须 > 0；0 会让后端立即超时。
        """
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(self.timeout, (int, float)) or isinstance(self.timeout, bool):
            raise ValueError("timeout must be a positive number")
        if self.timeout <= 0:
            raise ValueError("timeout must be a positive number")


@dataclass
class RerankResult:
    """``CoreReranker.rerank`` 的返回结构。

    Attributes:
        results: 重排后（或降级原序）的结果，已按 ``top_k`` 截断。
        used_fallback: 是否因后端异常而降级。True 时 results 是未重排的原序。
        fallback_reason: 降级原因（异常字符串）；未降级为 None。
        reranker_type: 后端类型，``"llm"`` / ``"cross_encoder"`` / ``"none"``。
        original_order: 最终顺序是否与输入顺序一致。降级/禁用时为 True，成功重排为 False。

    Example:
        >>> result = RerankResult(results=[], reranker_type="none")
        >>> result.used_fallback
        False

    Note:
        CLI 在 ``used_fallback`` 为 True 时打印 ``[WARN]``；Dashboard 的 Rerank 标签页
        用 ``reranker_type`` 显示 provider 标签。
    """

    results: list[RetrievalResult]
    used_fallback: bool = False
    fallback_reason: str | None = None
    reranker_type: str = "none"
    original_order: bool = True


class CoreReranker:
    """精排调度器：把检索结果交给可插拔后端，并处理禁用/失败降级。

    职责：
    - 按配置决定是否启用精排、选择哪个后端；
    - 把 ``RetrievalResult`` 转成 libs 后端认识的 dict 候选，调用后再转回；
    - 为每条结果追加 ``original_score`` / ``rerank_score`` / ``reranked`` 元数据；
    - 后端失败时按 ``fallback_on_error`` 降级或抛 ``RerankError``。

    设计原则：
    - 后端可注入（测试完全离线），缺省时按 settings 创建；
    - 工厂创建失败也只 warning + 降级，不阻断查询；
    - 空结果/单条结果直接返回：精排对它们没有收益，还多一次模型调用。

    Attributes:
        _settings: 全局配置；可为 None。
        _config: 精排参数。
        _reranker: 后端实例；None 表示无可用后端（按直通处理）。

    Example:
        >>> reranker = CoreReranker(settings=None, config=RerankConfig(enabled=False))
        >>> reranker.is_enabled
        False

    Note:
        禁用时仍返回完整的 :class:`RerankResult`（而不是裸列表），让调用方不必区分
        "没重排"与"重排了但结果为空"。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        reranker: BaseReranker | None = None,
        config: RerankConfig | None = None,
    ) -> None:
        """构造精排调度器。

        Args:
            settings: 全局配置；用于读取 ``settings.rerank`` 与创建后端。
            reranker: 可注入的后端；None 时按配置创建。
            config: 显式参数；None 时从 settings 提取（settings 也为 None 时按是否注入
                后端决定启用与否）。

        Returns:
            None。

        Raises:
            无。后端创建失败只 warning 并降级，构造器永不因精排配置失败而抛错。

        Note:
            ``settings`` 与 ``reranker`` 都为 None 且未显式给 config 时使用禁用配置：
            没有配置、也没有后端，启用精排没有意义。反过来，显式注入了后端但没给
            settings 时按"启用"处理——注入行为本身就是调用方的意图表达。
        """
        self._settings = settings
        # config 优先级：显式 config > settings.rerank > "按是否注入后端"的兜底。
        if config is not None:
            self._config = config
        elif settings is not None:
            self._config = self._extract_config(settings)
        elif reranker is not None:
            self._config = RerankConfig(enabled=True)
        else:
            self._config = RerankConfig(enabled=False)

        # 后端优先级：显式注入 > 按配置创建；创建失败降级为 None（直通）。
        if reranker is not None:
            self._reranker: BaseReranker | None = reranker
        else:
            self._reranker = self._create_default_reranker()

    @property
    def reranker_type(self) -> str:
        """返回后端类型标签。

        Args:
            无。
        Returns:
            ``"llm"`` / ``"cross_encoder"`` / ``"none"``。

        Raises:
            无。

        Note:
            标签只用于展示与 trace 的 ``provider`` 字段，不参与路由；未知类名按 ``"none"``
            归类，与规格"按类名含 LLM/CrossEncoder/None 分类"一致。
        """
        return self._get_reranker_type()

    @property
    def is_enabled(self) -> bool:
        """判断精排是否真正可用。

        Args:
            无。
        Returns:
            True 表示配置启用且注入/创建了可调用的后端（非 None、非 NoneReranker）。

        Raises:
            无。

        Note:
            这里刻意**不**用 ``reranker_type != "none"`` 判断：``_get_reranker_type`` 按
            类名归类，自定义后端（测试注入的 Fake/业务扩展）也会落进 ``"none"`` 标签，
            若据此禁用会导致"注入了后端却从不调用"的静默故障。是否直通只取决于后端是否
            是 NoneReranker 本身。
        """
        if not self._config.enabled or self._reranker is None:
            return False
        # NoneReranker 的语义就是"直通"；它的 rerank 不产生任何排序变化，视为未启用。
        return "nonereranker" not in type(self._reranker).__name__.lower()

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> RerankResult:
        """对检索结果执行精排（五步流程 + 降级）。

        Args:
            query: 原始查询，传给后端做 query-passage 相关性打分。
            results: 待重排的结果列表；空列表/单条结果直接原样返回。
            top_k: 精排后保留条数；None 或 0 表示使用 ``config.top_k``（0 按"未提供"
                处理，便于调用方把 CLI 的 0 当作默认值透传）。
            trace: 可选 TraceContext，记录 ``rerank`` 阶段。
            **kwargs: 透传给后端 ``rerank`` 的额外参数（如部分后端的 ``top_k`` 提示）。

        Returns:
            :class:`RerankResult`：成功时 results 按 rerank_score 降序且 metadata 含
            ``original_score`` / ``rerank_score`` / ``reranked=True``；降级时 results 是
            原序且 metadata 含 ``reranked=False`` / ``rerank_fallback=True``。

        Raises:
            ValueError: ``results`` 不是 list，或 ``top_k`` 为负数/bool/其它非整数类型时。
            RerankError: 后端抛异常且 ``config.fallback_on_error=False`` 时。

        Note:
            精排成功但后端返回空列表时，本方法信任后端（返回空），不会偷偷回退原序——
            空结果通常意味着后端认为"没有相关文档"，这属于有效结论而非故障。
            ``top_k=0`` 被有意视为"未提供"（回退 ``config.top_k``），而不是报错：
            CLI 层校验失败时常把 0 当哨兵值向下传。
        """
        # Step 0: 参数校验。results 必须是 list；top_k 的 0/负数会让输出恒空。
        if not isinstance(results, list):
            raise ValueError("results must be a list of RetrievalResult")
        effective_top_k = top_k or self._config.top_k
        if isinstance(effective_top_k, bool) or not isinstance(effective_top_k, int):
            raise ValueError("top_k must be a positive integer")
        if effective_top_k < 1:
            raise ValueError("top_k must be a positive integer")
        started = time.monotonic()

        # Step 1: 空结果直接返回。没有候选就没有可重排的内容，避免一次无意义的后端调用。
        if not results:
            empty: list[RetrievalResult] = []
            self._record_rerank_trace(trace, 0, 0, empty, started)
            return RerankResult(
                results=empty,
                used_fallback=False,
                fallback_reason=None,
                reranker_type=self.reranker_type,
                original_order=True,
            )

        # Step 2: 单条结果不值得重排（排序没有变化空间），禁用状态也直接原序返回。
        if len(results) == 1 or not self.is_enabled:
            passthrough = list(results[:effective_top_k])
            self._record_rerank_trace(trace, len(results), len(passthrough), passthrough, started)
            return RerankResult(
                results=passthrough,
                used_fallback=False,
                fallback_reason=None,
                reranker_type=self.reranker_type,
                original_order=True,
            )

        # Step 3: 转候选格式（libs 后端契约 {id,text,score,metadata}），并调用后端。
        # 整个"转换 + 调用 + 回转"包在同一个 try 里：任何一步失败都走同一套降级逻辑。
        try:
            candidates = self._results_to_candidates(results)
            raw_candidates = self._reranker.rerank(  # type: ignore[union-attr]
                query=query,
                candidates=candidates,
                trace=trace,
                **kwargs,
            )
            if not isinstance(raw_candidates, list):
                raise TypeError(
                    f"reranker returned {type(raw_candidates).__name__}, expected list"
                )
            converted = self._candidates_to_results(raw_candidates, results)
        except Exception as exc:  # noqa: BLE001 - 后端故障统一走降级/抛错分支
            if not self._config.fallback_on_error:
                # 不允许降级：按规格抛 RerankError，并保留原始异常作为 cause。
                self._record_rerank_trace(trace, len(results), 0, [], started, error=str(exc))
                raise RerankError(f"Rerank failed: {exc}") from exc
            logger.warning("Rerank backend failed, falling back to original order: %s", exc)
            fallback = self._build_fallback_results(results)[:effective_top_k]
            self._record_rerank_trace(
                trace,
                len(results),
                len(fallback),
                fallback,
                started,
                error=str(exc),
            )
            return RerankResult(
                results=fallback,
                used_fallback=True,
                fallback_reason=str(exc),
                reranker_type=self.reranker_type,
                original_order=True,
            )

        # Step 4: 截断。后端通常已按 rerank_score 降序，这里不再重排，尊重后端顺序。
        reranked = converted[:effective_top_k]

        # Step 5: 写 trace 并返回。original_order=False 表示顺序确实被重排改变了。
        self._record_rerank_trace(trace, len(results), len(reranked), reranked, started)
        return RerankResult(
            results=reranked,
            used_fallback=False,
            fallback_reason=None,
            reranker_type=self.reranker_type,
            original_order=False,
        )

    def _extract_config(self, settings: Settings) -> RerankConfig:
        """从全局配置中提取精排参数。

        Args:
            settings: 全局 :class:`Settings`。

        Returns:
            由 ``settings.rerank`` 构造的 :class:`RerankConfig`；配置段缺失时返回禁用配置。

        Raises:
            无。任何字段缺失都用保守默认值兜底——配置文件问题不应该让查询启动失败。

        Note:
            ``RerankSettings`` 没有 timeout 字段（规格 5.x），因此固定 30.0；未来若新增
            ``settings.rerank.timeout``，在这里读取即可，不改调用方。
        """
        rerank_settings = getattr(settings, "rerank", None)
        if rerank_settings is None:
            # 配置段缺失：保守禁用，绝不猜测用户想启用精排。
            return RerankConfig(enabled=False)
        return RerankConfig(
            enabled=bool(getattr(rerank_settings, "enabled", False)),
            top_k=int(getattr(rerank_settings, "top_k", 5)),
            timeout=float(getattr(rerank_settings, "timeout", 30.0)),
            fallback_on_error=bool(getattr(rerank_settings, "fallback_on_error", True)),
        )

    def _create_default_reranker(self) -> BaseReranker | None:
        """按配置创建缺省后端；失败时降级为无后端（直通）。

        Args:
            无。
        Returns:
            后端实例；禁用或创建失败时返回 None。

        Raises:
            无。工厂异常被捕获并 warning——精排失败不能阻断查询。

        Note:
            禁用时优先返回真正的 ``NoneReranker``（规格要求）；若 libs 尚未安装则返回
            None，``is_enabled`` 会把它当作禁用。两种情况下 rerank() 的行为一致。
        """
        if not self._config.enabled:
            return self._build_none_reranker()

        # 惰性 import 工厂：避免模块导入期就把 libs/reranker 全部加载进来。
        try:
            from src.libs.reranker.reranker_factory import RerankerFactory

            return RerankerFactory.create(self._settings)
        except Exception as exc:  # noqa: BLE001 - 工厂失败按规格降级 NoneReranker
            logger.warning("Failed to create reranker backend, disabling rerank: %s", exc)
            return self._build_none_reranker()

    @staticmethod
    def _build_none_reranker() -> BaseReranker | None:
        """尝试构造 libs 提供的 NoneReranker。

        Args:
            无。
        Returns:
            ``NoneReranker`` 实例；libs 模块不可用时返回 None（调用方按直通处理）。

        Raises:
            无。

        Note:
            **函数内 import** 是并行构建/可选安装场景的兼容措施：``src.libs.reranker``
            是查询引擎的硬依赖，但模块 import 期不应该因为它的暂时缺失而让整个
            query_engine 包不可用。真正的 NoneReranker 存在时行为与规格完全一致。
        """
        try:
            from src.libs.reranker.base_reranker import NoneReranker

            return NoneReranker()
        except Exception as exc:  # noqa: BLE001 - 缺失时降级为无后端
            logger.warning(
                "NoneReranker is unavailable (%s); rerank will behave as pass-through",
                exc,
            )
            return None

    def _get_reranker_type(self) -> str:
        """按后端类名归类精排类型。

        Args:
            无。
        Returns:
            ``"llm"`` / ``"cross_encoder"`` / ``"none"``；无后端时返回 ``"none"``。

        Raises:
            无。

        Note:
            用类名而不是 isinstance，是为了避免 import libs 的类（可能未安装/并行构建），
            同时让测试注入的 Fake 类也能按命名归类。
        """
        if self._reranker is None:
            return "none"
        class_name = type(self._reranker).__name__.lower()
        # 顺序有讲究：LLM 优先，其次 CrossEncoder；None 与未知类都归为 none。
        if "llm" in class_name:
            return "llm"
        if "crossencoder" in class_name or "cross_encoder" in class_name:
            return "cross_encoder"
        return "none"

    @staticmethod
    def _results_to_candidates(results: list[RetrievalResult]) -> list[dict[str, Any]]:
        """把 ``RetrievalResult`` 转成 libs 后端的候选字典。

        Args:
            results: 待重排的结果列表。

        Returns:
            ``[{"id","text","score","metadata"}]``；metadata 是拷贝，后端修改不会回写。

        Raises:
            无。

        Note:
            ``id`` 对应后端契约里的字段名；``chunk_id`` 是项目内部叫法，两者在回转时
            都会兼容（见 ``_candidates_to_results``）。
        """
        return [
            {
                "id": result.chunk_id,
                "text": result.text,
                "score": float(result.score),
                "metadata": dict(result.metadata),
            }
            for result in results
        ]

    def _candidates_to_results(
        self,
        candidates: list[dict[str, Any]],
        originals: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """把后端返回的候选字典转回 ``RetrievalResult`` 并追加对比元数据。

        Args:
            candidates: 后端返回的候选（按 rerank_score 降序）。
            originals: 输入的结果列表，用于查 ``original_score`` 与原始正文。

        Returns:
            ``RetrievalResult`` 列表；metadata 追加 ``original_score`` /
            ``rerank_score`` / ``reranked=True``。

        Raises:
            无。单条候选格式错误只 warning 跳过——后端返回脏数据不应毁掉整批结果。

        Note:
            ``rerank_score`` 取候选的 ``rerank_score`` 字段，缺失时回退 ``score``；
            ``original_score`` 永远来自原始结果（而非后端），这样 Dashboard 的
            "Rerank 前后对比"才是真实对比。
        """
        originals_by_id = {result.chunk_id: result for result in originals}
        converted: list[RetrievalResult] = []
        for item in candidates:
            # 逐条 try：单条缺 id / 分数非数值都只跳过该条。
            try:
                if not isinstance(item, dict):
                    raise TypeError(f"candidate must be a dict, got {type(item).__name__}")
                chunk_id = item.get("id") or item.get("chunk_id")
                if not chunk_id:
                    raise ValueError("candidate is missing 'id'")
                original = originals_by_id.get(str(chunk_id))

                metadata = item.get("metadata")
                if not isinstance(metadata, dict):
                    metadata = dict(original.metadata) if original is not None else {}

                # 新分数：优先后端显式 rerank_score，其次后端 score，最后回退原分。
                raw_rerank_score = item.get("rerank_score")
                if raw_rerank_score is None:
                    raw_rerank_score = item.get("score")
                if raw_rerank_score is None:
                    raw_rerank_score = original.score if original is not None else 0.0
                rerank_score = float(raw_rerank_score)

                # 原始分数只从输入结果取；找不到对应原结果时（后端新增了候选）退化为 0。
                original_score = float(original.score) if original is not None else 0.0

                # 追加对比字段：Dashboard 与 CLI 的"重排前后"视图直接消费这三个键。
                enriched_metadata = dict(metadata)
                enriched_metadata["original_score"] = original_score
                enriched_metadata["rerank_score"] = rerank_score
                enriched_metadata["reranked"] = True

                # 正文优先用后端返回的（可能被截断/改写），回退原始正文与 metadata.text。
                text = item.get("text")
                if not isinstance(text, str) or not text:
                    text = original.text if original is not None else ""
                if not text:
                    text = str(enriched_metadata.get("text", ""))

                converted.append(
                    RetrievalResult(
                        chunk_id=str(chunk_id),
                        score=rerank_score,
                        text=text,
                        metadata=enriched_metadata,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - 单条候选失败按契约跳过
                logger.warning("Skipping malformed rerank candidate %r: %s", item, exc)
        return converted

    @staticmethod
    def _build_fallback_results(results: list[RetrievalResult]) -> list[RetrievalResult]:
        """构造降级结果：保持原序与原始分数，仅追加降级标记。

        Args:
            results: 原始结果列表。

        Returns:
            新的 ``RetrievalResult`` 列表；metadata 追加 ``reranked=False`` 与
            ``rerank_fallback=True``。

        Raises:
            无。

        Note:
            必须复制 metadata：直接修改原对象会让调用方持有的结果被"降级标记"污染，
            后续再走一次精排时状态就乱了。
        """
        fallback: list[RetrievalResult] = []
        for result in results:
            metadata = dict(result.metadata) if isinstance(result.metadata, dict) else {}
            metadata["reranked"] = False
            metadata["rerank_fallback"] = True
            fallback.append(
                RetrievalResult(
                    chunk_id=result.chunk_id,
                    score=float(result.score),
                    text=result.text,
                    metadata=metadata,
                )
            )
        return fallback

    def _record_rerank_trace(
        self,
        trace: Any | None,
        input_count: int,
        output_count: int,
        results: list[RetrievalResult],
        started: float,
        error: str | None = None,
    ) -> None:
        """写 ``rerank`` 阶段 trace（规格 6.3）。

        Args:
            trace: TraceContext 或 None。
            input_count: 送入精排的候选数。
            output_count: 精排后保留的条数。
            results: 最终结果（用于生成 chunks 快照）。
            started: 阶段开始时的 ``time.monotonic()`` 值。
            error: 失败原因；成功/降级以外的正常路径为 None。

        Returns:
            None。

        Raises:
            无。trace 是旁路，写失败不影响查询。

        Note:
            降级路径也会记录（带 error 字段），这样 Dashboard 能显示"精排尝试过但失败"，
            与"精排被禁用（没有 rerank 阶段）"区分开。
        """
        if trace is None:
            return
        elapsed_ms = (time.monotonic() - started) * 1000.0
        data: dict[str, Any] = {
            "method": "rerank",
            "provider": self.reranker_type,
            "input_count": input_count,
            "output_count": output_count,
            "chunks": _snapshot_results(results),
        }
        # 仅失败时附加 error，保持成功路径的字段与 6.3 表格完全一致。
        if error:
            data["error"] = error
        trace.record_stage("rerank", data, elapsed_ms=elapsed_ms)


def create_core_reranker(
    settings: Settings | None = None,
    reranker: BaseReranker | None = None,
) -> CoreReranker:
    """构造 CoreReranker 的便捷工厂。

    Args:
        settings: 全局配置；None 时按"是否注入后端"决定默认启用状态。
        reranker: 可注入的后端；None 时按 ``settings.rerank`` 配置创建。

    Returns:
        配置完成的 :class:`CoreReranker`。

    Raises:
        无。后端创建失败在构造器内部降级。

    Example:
        >>> reranker = create_core_reranker()
        >>> reranker.is_enabled
        False

    Note:
        工厂只做参数透传，不读磁盘、不 import 重依赖；真正的 provider 路由发生在
        ``CoreReranker.__init__`` 的惰性 import 里。
    """
    return CoreReranker(settings=settings, reranker=reranker)
