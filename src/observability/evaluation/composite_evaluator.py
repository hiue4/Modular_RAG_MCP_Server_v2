"""Composite 评估器：把多个评估后端串成一条流水线，合并彼此的指标字典。

为什么存在这个模块
------------------
单后端往往只能覆盖一半问题：``CustomEvaluator`` 能算 hit_rate / mrr 这类**无需密钥**
的检索指标，但评不了答案质量；``RagasEvaluator`` 能评 faithfulness / answer_relevancy，
但需要 LLM/Embedding 与 API Key，而且昂贵。生产排查往往希望"一次 run 同时拿到检索与
生成两侧的分数"，因此需要组合模式把这些后端编排在一起。

它在流水线中的位置
------------------
    EvaluatorFactory.create(settings)  # provider == "composite"
        └─> CompositeEvaluator
              ├─> CustomEvaluator（hit_rate / mrr）
              ├─> RagasEvaluator（faithfulness / answer_relevancy / context_precision）
              └─> ...（evaluation.backends 里列出的其它后端）

设计原则：
- **组合优于继承**：本类只做编排（遍历、合并、容错），不实现任何具体指标。
- **部分失败容忍**：一个后端挂掉不应让整轮评估白跑——记 warning、继续跑下一个；
  只有"全部后端都失败"才抛 ``RuntimeError``，并附上每个后端的错误。
- **后者覆盖 + 告警**：同名指标按配置顺序由后面的后端覆盖，且每次覆盖都 warning，
  让"两个后端都算 faithfulness"这类配置错误可见，而不是静默择一。
- **配置驱动**：子后端列表来自 ``evaluation.backends``；跳过 ``composite`` 自身，
  从结构上杜绝无限递归。

注意事项：
- ``_build_from_settings`` 使用 ``unittest.mock.MagicMock`` 包装父 Settings，只替换
  ``.evaluation`` 子段。这是为了复用 ``EvaluatorFactory.create`` 的双形态入参契约，
  同时避免为每个 backend 深拷贝整个 frozen Settings。
- 当前 ``EvaluationSettings`` dataclass（规格 4.2）没有 ``backends`` 字段，yaml 里即使
  写了也会被 ``Settings.from_dict`` 丢弃。因此本模块用 ``getattr``/mapping 双通道读取，
  并在缺失时回退到 ``["custom"]``（零依赖、零密钥，永远可跑）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, cast
from unittest.mock import MagicMock

from src.core.settings import EvaluationSettings
from src.observability.logger import get_logger

try:  # pragma: no cover - 正常仓库状态下永远是真实基类
    from src.libs.evaluator.base_evaluator import BaseEvaluator
except ModuleNotFoundError as _BASE_IMPORT_ERROR:  # pragma: no cover - 并行开发期兜底
    # 只吞"基类文件还没写"的情况；基类内部依赖缺失必须原样抛出。
    if _BASE_IMPORT_ERROR.name not in {
        "src.libs.evaluator.base_evaluator",
        "src.libs.evaluator",
    }:
        raise

    class BaseEvaluator(ABC):  # type: ignore[no-redef]
        """评估器抽象基类的最小兜底实现（仅并行开发期使用）。

        职责：
            定义 ``evaluate`` 契约与两个共享输入校验方法，让 CompositeEvaluator 在真实
            基类落地前后都能正常 import 与运行。

        设计原则：
            - 与规格 8.7 对齐：``evaluate`` 返回 ``Dict[str, float]``，空 query / 空列表
              一律 ValueError。
            - 零第三方依赖：只用标准库，避免兜底类本身再拖入重依赖。

        Attributes:
            无实例属性；评估器状态由真实子类自行持有。

        Example:
            >>> class Dummy(BaseEvaluator):
            ...     def evaluate(self, query, retrieved_chunks, **kwargs):
            ...         return {"hit_rate": 1.0}
        """

        def validate_query(self, query: str) -> None:
            """校验 query 非空。

            Args:
                query: 用户查询字符串。

            Returns:
                无。

            Raises:
                ValueError: query 不是字符串或全为空白时。
            """
            # 空查询无法对齐任何标准答案，直接拒绝。
            if not isinstance(query, str) or not query.strip():
                raise ValueError("query must be a non-empty string")

        def validate_retrieved_chunks(self, retrieved_chunks: Sequence[Any]) -> None:
            """校验检索结果非空。

            Args:
                retrieved_chunks: 检索结果序列。

            Returns:
                无。

            Raises:
                ValueError: 列表为空时。
            """
            # 没有检索结果就没有可评估的 Context。
            if not retrieved_chunks:
                raise ValueError("retrieved_chunks must not be empty")

        @abstractmethod
        def evaluate(
            self,
            query: str,
            retrieved_chunks: Sequence[Any],
            generated_answer: str | None = None,
            ground_truth: Any = None,
            trace: Any = None,
            **kwargs: Any,
        ) -> dict[str, float]:
            """对单条查询计算指标（子类实现）。

            Args:
                query: 用户查询。
                retrieved_chunks: 检索结果。
                generated_answer: 生成回答。
                ground_truth: 参考答案/ID 集合。
                trace: 可选链路追踪上下文。
                **kwargs: 扩展参数。

            Returns:
                指标名 → 浮点分值字典。

            Raises:
                NotImplementedError: 抽象方法未实现时。
            """
            raise NotImplementedError


logger = get_logger("modular-rag.evaluation.composite")

# 这些 provider 出现在 backends 列表里时必须跳过：
# - composite：会把组合器嵌进自己，造成无限递归；
# - none / disabled：不是真实后端（NoneEvaluator 只返回空字典）；
# - 空串：yaml 里漏填 provider 的占位。
_SKIPPED_BACKENDS: frozenset[str] = frozenset({"composite", "none", "disabled", ""})

# 已知后端的指标支持范围（仅用于把全局 metrics 超集裁剪成该后端能吃的子集）。
_CUSTOM_SUPPORTED_METRICS: frozenset[str] = frozenset({"hit_rate", "mrr"})

# 未配置 backends 时的默认子后端：custom 零依赖零密钥，保证 composite 永远可跑。
_DEFAULT_BACKENDS: tuple[str, ...] = ("custom",)

# 需要从父 Settings 复制到 MagicMock 子 settings 的配置段名。
_INHERITED_SECTIONS: tuple[str, ...] = (
    "llm",
    "embedding",
    "vector_store",
    "retrieval",
    "rerank",
    "observability",
    "ingestion",
    "vision_llm",
)


class CompositeEvaluator(BaseEvaluator):
    """按顺序执行多个子评估器并合并指标的组合评估器。

    职责：
    - 持有子评估器列表（构造时注入，或由 ``evaluation.backends`` 配置构建）；
    - 逐个子评估器调用 ``evaluate``，合并各自的指标字典；
    - 单个后端失败只 warning，全部失败才抛 ``RuntimeError``。

    设计原则：
    - **顺序语义**：按列表顺序执行；同名指标后者覆盖前者并 warning（规格 12.3）。
    - **容错**：后端异常不影响其它后端；错误信息在"全部失败"时一次性汇总。
    - **无状态**：本类不缓存任何指标，重复调用结果只取决于子后端。

    Attributes:
        evaluators: 子评估器列表（只读视图；顺序即执行顺序）。

    Example:
        >>> class Good(BaseEvaluator):
        ...     def evaluate(self, query, retrieved_chunks, **kwargs):
        ...         return {"hit_rate": 1.0}
        >>> composite = CompositeEvaluator(evaluators=[Good()])
        >>> composite.evaluate("q", [{"id": "a"}])
        {'hit_rate': 1.0}

    Note:
        ``CompositeEvaluator`` 自身也算一个 ``BaseEvaluator``，因此可以被再次组合；
        但配置构建路径会跳过 provider == "composite"，避免自引用递归。
    """

    def __init__(
        self,
        settings: Any = None,
        evaluators: Sequence[BaseEvaluator] | None = None,
        **kwargs: Any,
    ) -> None:
        """构造组合评估器：优先使用显式注入的子评估器，否则从配置构建。

        Args:
            settings: 完整 ``Settings``（或至少含 ``evaluation`` 的对象）；当
                ``evaluators`` 为 None 时用于读取 ``evaluation.backends``。
            evaluators: 显式子评估器序列；None 表示从 settings 构建。
            **kwargs: 预留扩展参数（当前忽略）。

        Returns:
            无（构造函数）。

        Raises:
            ValueError: ``evaluators`` 为 None 且 settings 也为 None，或配置构建后
                没有任何可用子评估器时。

        Note:
            ``evaluators=[]`` 是合法的"空组合"，构造不会失败，但 ``evaluate`` 会抛
            RuntimeError——这样配置错误能在真正评估时以明确语义暴露。
        """
        # Step 1: 调用基类构造，保持与其它评估器一致的初始化链。
        super().__init__()

        # Step 2: 显式注入优先——测试与面板可以用它绕过配置解析。
        if evaluators is not None:
            self._evaluators: list[BaseEvaluator] = list(evaluators)
        elif settings is not None:
            self._evaluators = self._build_from_settings(settings)
        else:
            raise ValueError(
                "CompositeEvaluator requires either `evaluators=[...]` or a `settings` object "
                "with an `evaluation.backends` list."
            )

        # Step 3: 记录构造结果，便于排障时一眼看出实际组合了哪些后端。
        logger.info(
            "CompositeEvaluator initialized with %d backend(s): %s",
            len(self._evaluators),
            [type(item).__name__ for item in self._evaluators],
        )

    @property
    def evaluators(self) -> list[BaseEvaluator]:
        """返回子评估器列表的浅拷贝（只读视图）。

        Args:
            无。

        Returns:
            子评估器列表副本；修改它不会影响评估器内部执行顺序。

        Raises:
            无。
        """
        # 返回副本，避免调用方在评估过程中原地增删子评估器导致不可预期行为。
        return list(self._evaluators)

    def evaluate(
        self,
        query: str,
        retrieved_chunks: Any,
        generated_answer: str | None = None,
        ground_truth: Any = None,
        trace: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """依次执行全部子评估器并合并指标字典。

        Args:
            query: 用户查询（非空）。
            retrieved_chunks: 检索结果列表；原样传给每个子评估器。
            generated_answer: 可选生成回答；只有 Ragas 类后端会强制要求。
            ground_truth: 可选标准答案/ID 集合。
            trace: 可选链路追踪上下文。
            **kwargs: 扩展参数，原样透传给子评估器。

        Returns:
            合并后的指标字典。同名指标由**后面的**子评估器覆盖，且覆盖时记 warning。

        Raises:
            ValueError: query 为空或 retrieved_chunks 为空列表时（基类校验）。
            RuntimeError: 全部子评估器都失败时；message 汇总每个后端的类型与异常。

        Note:
            "全部失败"的判定标准是**成功返回指标字典的子评估器数量为 0**。某个后端成功
            但返回空字典仍算成功（例如 NoneEvaluator），此时整体返回 ``{}`` 而不报错。
        """
        # Step 1: 统一输入校验，避免把非法参数重复传染给每个子评估器。
        self.validate_query(query)
        self.validate_retrieved_chunks(retrieved_chunks)

        # Step 2: 空组合在真正执行时才是错误——配置阶段允许构造，便于面板展示。
        if not self._evaluators:
            raise RuntimeError(
                "CompositeEvaluator has no child evaluators. "
                "Configure `evaluation.backends` or pass `evaluators=[...]`."
            )

        merged: dict[str, float] = {}
        metric_owners: dict[str, str] = {}
        errors: list[str] = []
        succeeded = 0

        # Step 3: 顺序执行；单个后端异常只记录，不中断整轮评估。
        for evaluator in self._evaluators:
            evaluator_name = type(evaluator).__name__
            try:
                metrics = evaluator.evaluate(
                    query,
                    retrieved_chunks,
                    generated_answer,
                    ground_truth,
                    trace,
                    **kwargs,
                )
            except Exception as exc:  # noqa: BLE001 - 组合器必须容忍任意后端异常
                errors.append(f"{evaluator_name}: {type(exc).__name__}: {exc}")
                logger.warning(
                    "Composite backend %s failed; continuing with remaining backends: %s",
                    evaluator_name,
                    exc,
                )
                continue

            # Step 4: 后端必须返回 mapping；坏返回值按"该后端失败"处理而不是静默吞掉。
            if not isinstance(metrics, Mapping):
                errors.append(
                    f"{evaluator_name}: returned {type(metrics).__name__}, expected mapping"
                )
                logger.warning(
                    "Composite backend %s returned a non-mapping result (%s); skipping.",
                    evaluator_name,
                    type(metrics).__name__,
                )
                continue

            succeeded += 1
            # Step 5: 逐指标归一并合并；同名键后者覆盖前者 + warning。
            for metric_name, raw_value in metrics.items():
                try:
                    numeric_value = float(raw_value)
                except (TypeError, ValueError):
                    logger.warning(
                        "Composite backend %s returned non-numeric metric %r=%r; skipping.",
                        evaluator_name,
                        metric_name,
                        raw_value,
                    )
                    continue
                if metric_name in merged:
                    logger.warning(
                        "Duplicate metric '%s': %s overrides %s (%.4f -> %.4f).",
                        metric_name,
                        evaluator_name,
                        metric_owners[metric_name],
                        merged[metric_name],
                        numeric_value,
                    )
                merged[metric_name] = numeric_value
                metric_owners[metric_name] = evaluator_name

        # Step 6: 全部后端失败 → RuntimeError，并把每个后端的错误一次性列出。
        if succeeded == 0 and errors:
            details = "\n".join(f"  - {item}" for item in errors)
            raise RuntimeError(
                "All composite evaluation backends failed:\n" f"{details}"
            )

        # Step 7: 部分成功（或成功但空指标）时返回已合并结果。
        if errors:
            logger.warning(
                "Composite evaluation finished with %d failed backend(s) out of %d.",
                len(errors),
                len(self._evaluators),
            )
        return merged

    @classmethod
    def _build_from_settings(cls, settings: Any) -> list[BaseEvaluator]:
        """从 ``evaluation.backends`` 构建子评估器列表。

        Args:
            settings: 完整 ``Settings``、裸 ``EvaluationSettings`` 或 mapping。

        Returns:
            已实例化的子评估器列表（顺序与配置一致）；配置缺失时回退为
            ``[CustomEvaluator()]``。

        Raises:
            ValueError: 所有 backend 都构建失败时；message 汇总每个 backend 的错误。

        Note:
            每个 backend 的构建流程是：
            1. 读取 provider 与可选 metrics；
            2. 跳过 composite/none/disabled（防递归）；
            3. 生成一个只替换 ``.evaluation`` 的 MagicMock Settings；
            4. 交给 ``EvaluatorFactory.create`` 走与生产完全相同的路由。
        """
        # Step 1: 取出评估配置段（兼容"完整 Settings"、"裸 EvaluationSettings"与 mapping）。
        if isinstance(settings, Mapping) and "evaluation" in settings:
            evaluation: Any = settings["evaluation"]
        else:
            evaluation = getattr(settings, "evaluation", None)
            if evaluation is None:
                evaluation = settings

        # Step 2: 读取 backends 列表；dataclass 没有该字段时 getattr 会拿到 None。
        backends = cls._read_backends(evaluation)
        configured = True
        if not backends:
            configured = False
            backends = list(_DEFAULT_BACKENDS)
            logger.warning(
                "No `evaluation.backends` configured; falling back to %s. "
                "Add `evaluation.backends: [custom, ragas]` to compose multiple evaluators.",
                list(_DEFAULT_BACKENDS),
            )

        # Step 3: 惰性导入工厂，避免与 EvaluatorFactory 的懒导入形成循环。
        try:
            from src.libs.evaluator.evaluator_factory import EvaluatorFactory
        except ImportError as exc:  # pragma: no cover - 依赖装配错误
            raise ValueError(
                "EvaluatorFactory is not importable; cannot build CompositeEvaluator backends. "
                f"Original error: {type(exc).__name__}: {exc}"
            ) from exc

        # Step 4: 逐 backend 构建；单个失败只记录，最后统一决定是否整体失败。
        evaluators: list[BaseEvaluator] = []
        errors: list[str] = []
        for index, backend in enumerate(backends):
            provider, backend_overrides = cls._normalize_backend(backend, index)
            if provider in _SKIPPED_BACKENDS:
                logger.debug(
                    "Skipping backend #%d with provider %r (recursive/disabled).",
                    index,
                    provider,
                )
                continue

            try:
                child_evaluator = cls._create_backend(
                    factory=EvaluatorFactory,
                    settings=settings,
                    evaluation=evaluation,
                    provider=provider,
                    overrides=backend_overrides,
                )
            except Exception as exc:  # noqa: BLE001 - 构造失败聚合后统一报告
                errors.append(f"backend[{index}]={provider}: {type(exc).__name__}: {exc}")
                logger.warning(
                    "Failed to build composite backend #%d (%s): %s",
                    index,
                    provider,
                    exc,
                )
                continue
            evaluators.append(child_evaluator)
            logger.debug(
                "Composite backend #%d -> %s (provider=%s)",
                index,
                type(child_evaluator).__name__,
                provider,
            )

        # Step 5: 一个都没建成 → 配置错误，必须让用户看到每个 backend 的失败原因。
        if not evaluators:
            details = "\n".join(f"  - {item}" for item in errors) or "  - no usable backend"
            raise ValueError(
                "CompositeEvaluator could not build any backend from "
                f"evaluation.backends (configured={configured}):\n{details}"
            )
        if errors:
            logger.warning(
                "CompositeEvaluator built %d/%d backend(s); failed: %s",
                len(evaluators),
                len(backends),
                errors,
            )
        return evaluators

    @staticmethod
    def _read_backends(evaluation: Any) -> list[Any]:
        """从评估配置中读取 backends 列表（兼容 dataclass / mapping / MagicMock）。

        Args:
            evaluation: 评估配置对象。

        Returns:
            backend 描述列表；不存在或类型不对时返回 ``[]``。

        Raises:
            无。任何异常都按"未配置"处理，由调用方回退默认值。

        Note:
            ``EvaluationSettings`` 目前没有 backends 字段（规格 4.2），因此这里不能用
            下标访问；``getattr`` + mapping 双通道才能同时覆盖"未来扩展的 dataclass"与
            "测试里的普通 dict"。
        """
        # Step 1: 先按 mapping 读取（测试与 yaml 原始 dict 场景）。
        if isinstance(evaluation, Mapping):
            raw = evaluation.get("backends")
        else:
            # Step 2: dataclass / 自定义配置对象：缺失字段返回 None。
            raw = getattr(evaluation, "backends", None)
        # Step 3: 只接受非空列表/元组；MagicMock 等其它类型一律视为未配置。
        if isinstance(raw, (list, tuple)) and raw:
            return list(raw)
        return []

    @staticmethod
    def _normalize_backend(backend: Any, index: int) -> tuple[str, dict[str, Any]]:
        """把一条 backend 配置归一成 ``(provider, overrides)``。

        Args:
            backend: 配置项，支持字符串（``"custom"``）、mapping（``{"provider": "ragas",
                "metrics": [...]}``）或带 ``provider`` 属性的对象。
            index: 在列表中的下标，仅用于 warning。

        Returns:
            ``(provider, overrides)``：provider 已小写去空白；overrides 是除路由键外的
            原始配置字典（当前只消费 ``metrics``）。

        Raises:
            无。无法识别时返回 ``("", {})``，由调用方按跳过处理。

        Note:
            ``name`` / ``type`` 也作为 provider 别名接受，是为了兼容用户手写 yaml 时
            常见的两种写法，避免"字段名写错但静默不生效"。
        """
        # Step 1: 裸字符串是最简写法。
        if isinstance(backend, str):
            return backend.strip().lower(), {}

        # Step 2: mapping 写法：provider 允许用 name/type 别名。
        if isinstance(backend, Mapping):
            raw_provider = (
                backend.get("provider")
                or backend.get("name")
                or backend.get("type")
                or ""
            )
            overrides = dict(backend)
            return str(raw_provider).strip().lower(), overrides

        # Step 3: 对象写法（例如未来用 dataclass 描述 backend）。
        raw_provider = getattr(backend, "provider", "") or getattr(backend, "name", "")
        if raw_provider:
            overrides = {
                "metrics": getattr(backend, "metrics", None),
                "enabled": getattr(backend, "enabled", None),
            }
            return str(raw_provider).strip().lower(), {
                key: value for key, value in overrides.items() if value is not None
            }

        # Step 4: 完全无法识别——记录 warning 后在调用方被跳过。
        logger.warning("Ignoring unrecognized evaluation backend at index %d: %r", index, backend)
        return "", {}

    @classmethod
    def _create_backend(
        cls,
        *,
        factory: Any,
        settings: Any,
        evaluation: Any,
        provider: str,
        overrides: Mapping[str, Any],
    ) -> BaseEvaluator:
        """用 MagicMock 包装的子 settings 调用 ``EvaluatorFactory.create``。

        Args:
            factory: ``EvaluatorFactory`` 类。
            settings: 父 Settings（用于继承 llm/embedding 等配置段）。
            evaluation: 父评估配置段（提供全局 metrics 超集）。
            provider: 已归一化的 backend provider。
            overrides: backend 原始配置字典。

        Returns:
            工厂创建的子评估器实例。

        Raises:
            ValueError: 工厂拒绝该 provider 或指标配置不合法时（由调用方聚合）。
            RuntimeError: 工厂内部实例化失败时（由调用方聚合）。

        Note:
            必须给子 settings 传入**裁剪后的 metrics**：全局 ``evaluation.metrics`` 是
            ``["hit_rate", "mrr", "faithfulness"]`` 这种多后端超集，直接透传给
            CustomEvaluator 会因不支持 faithfulness 而抛 ValueError（规格 8.7）。
        """
        # Step 1: 取出全局指标与 backend 级指标覆盖。
        global_metrics = CompositeEvaluator._read_metrics(evaluation)
        backend_metrics = overrides.get("metrics")
        requested = (
            [str(item) for item in backend_metrics]
            if isinstance(backend_metrics, (list, tuple))
            else global_metrics
        )

        # Step 2: 按 provider 的支持范围裁剪；未知 provider 原样透传让工厂自己报错。
        if provider == "custom":
            metrics = [name for name in requested if name in _CUSTOM_SUPPORTED_METRICS]
        elif provider == "ragas":
            # 惰性导入常量：导入该模块不会 import ragas 本体（重依赖仍惰性）。
            from .ragas_evaluator import SUPPORTED_METRICS as RAGAS_SUPPORTED_METRICS

            metrics = [name for name in requested if name in RAGAS_SUPPORTED_METRICS]
        else:
            metrics = list(requested)

        # Step 3: 构造子 EvaluationSettings；metrics 为空表示交给评估器用默认指标。
        child_evaluation = EvaluationSettings(
            enabled=True,
            provider=provider,
            metrics=list(metrics),
        )

        # Step 4: 用 MagicMock 包装父 settings，仅替换 .evaluation（避免深拷贝 frozen 配置）。
        child_settings: Any = MagicMock()
        child_settings.evaluation = child_evaluation
        for section_name in _INHERITED_SECTIONS:
            if isinstance(settings, Mapping):
                if section_name in settings:
                    setattr(child_settings, section_name, settings[section_name])
            elif hasattr(settings, section_name):
                setattr(child_settings, section_name, getattr(settings, section_name))

        # Step 5: 交给工厂，走与生产完全相同的 provider 路由与懒导入。
        return cast(BaseEvaluator, factory.create(child_settings))

    @staticmethod
    def _read_metrics(evaluation: Any) -> list[str]:
        """读取评估配置里的 metrics 列表。

        Args:
            evaluation: 评估配置对象（dataclass 或 mapping）。

        Returns:
            指标名字符串列表；缺失/类型不对时返回 ``[]``。

        Raises:
            无。
        """
        # Step 1: mapping 与 dataclass 两条通道读取。
        raw = evaluation.get("metrics") if isinstance(evaluation, Mapping) else getattr(
            evaluation, "metrics", None
        )
        # Step 2: 只保留标量字符串项，防止 MagicMock / None 混入；单字符串包成列表。
        if isinstance(raw, str):
            return [raw] if raw.strip() else []
        if not isinstance(raw, (list, tuple)):
            return []
        return [str(item) for item in raw if isinstance(item, str) and item.strip()]
