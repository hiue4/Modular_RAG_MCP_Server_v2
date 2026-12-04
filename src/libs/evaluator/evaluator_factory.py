"""Evaluator 工厂：按 ``settings.evaluation`` 的开关与 provider 路由到具体评估器。

为什么存在这个模块
------------------
评估后端分两类：``custom``（纯 Python，零依赖）与 ``ragas`` / ``composite``（依赖
ragas、datasets、LLM）。如果把后两者的 import 放在模块顶层，那么"只用 hit_rate/mrr"
的部署也会被迫安装一整套 RAGAS 依赖。工厂用**懒导入**把这条依赖边界变成运行期选择：
只有 provider 真正指向 ragas 时才会 import 它，缺依赖时给出可操作的 ``ValueError``。

它在流水线中的位置
------------------
    EvalRunner / Evaluation Panel
        → EvaluatorFactory.create(settings)
            ├─ enabled=False 或 provider ∈ {none, disabled} → NoneEvaluator
            ├─ custom → CustomEvaluator（即时注册）
            └─ ragas / composite → 懒导入 src.observability.evaluation.*

设计原则：
- **双形态 settings**：既可以传完整 ``Settings``，也可以传裸 ``EvaluationSettings``
  （评估面板会 ``dataclasses.replace`` 出子配置对象再调工厂）。
- **开关优先**：``enabled=False`` 时不查注册表、不 import 任何评估器。
- **懒导入可操作**：缺依赖时的错误信息必须带"装什么 / 换哪个 provider"的提示，
  而不是抛一个裸 ``ModuleNotFoundError`` 给 MCP 客户端。

注意事项：
- 与 reranker/vector_store 不同，本工厂**不包装**实例化异常：评估器初始化时的
  ``ValueError``（不支持的指标、缺 API key）本身就是可操作配置错误，
  包装成 ``RuntimeError`` 反而会误导调用方。
- ``ragas`` 的模块路径是 ``src.observability.evaluation.ragas_evaluator``——
  它在 observability 层而不是 libs 层，因为 RAGAS 的依赖与 LLM/Embedding 组装逻辑
  属于"可观测/评估"范畴；本工厂只负责按名字取类。
"""

from __future__ import annotations

import importlib
from typing import Any

from src.libs.evaluator.base_evaluator import BaseEvaluator, NoneEvaluator
from src.libs.evaluator.custom_evaluator import CustomEvaluator
from src.observability.logger import get_logger

logger = get_logger("modular-rag.evaluator.factory")


class EvaluatorFactory:
    """评估器的注册表 + 工厂（即时注册 + 懒导入两段式）。

    职责：
        解析 ``settings.evaluation`` 的开关与 provider，返回对应的评估器实例。

    设计原则：
        - 类方法无状态：注册表挂在类上，调用方无需实例化工厂。
        - 懒导入只发生在 ``ragas`` / ``composite``：``custom`` 与 ``none`` 永远可用。

    Attributes:
        _PROVIDERS: 即时注册表，初始含 ``{"custom": CustomEvaluator}``。
        _LAZY_PROVIDERS: 懒导入表 ``provider → (模块路径, 类名)``。

    Example:
        >>> from src.libs.evaluator import EvaluatorFactory
        >>> type(EvaluatorFactory.create(settings=None)).__name__
        'NoneEvaluator'

    Note:
        注册表是进程级全局状态；测试注册假实现后请自行恢复，避免影响其它用例。
    """

    # 即时注册：custom 零依赖，直接可用。
    _PROVIDERS: dict[str, type[BaseEvaluator]] = {"custom": CustomEvaluator}

    # 懒导入：provider → (模块路径, 类名)。存字符串而不是类，正是为了不在导入期触发 import。
    _LAZY_PROVIDERS: dict[str, tuple[str, str]] = {
        "ragas": ("src.observability.evaluation.ragas_evaluator", "RagasEvaluator"),
        "composite": ("src.observability.evaluation.composite_evaluator", "CompositeEvaluator"),
    }

    # 语义上的"关闭"取值。none 与 disabled 都表示不做评估。
    _DISABLED_PROVIDERS: set[str] = {"none", "disabled"}

    @classmethod
    def register_provider(cls, name: str, provider_cls: type[BaseEvaluator]) -> None:
        """注册一个评估器实现。

        Args:
            name: provider 名（大小写不敏感）。
            provider_cls: 实现类；必须是可调用的类。

        Returns:
            None。

        Raises:
            ValueError: ``name`` 为空/非字符串，或 ``provider_cls`` 不是类时。

        Note:
            同名覆盖是允许的：测试替身与插件替换都依赖这个语义。
        """
        # Step 1: 名字归一化，保证 yaml 大小写差异不影响路由。
        normalized = str(name).strip().lower() if isinstance(name, str) else ""
        if not normalized:
            raise ValueError("provider name must be a non-empty string")

        # Step 2: 只要求是类，不强制继承——便于测试注入轻量替身。
        if not isinstance(provider_cls, type):
            raise ValueError(
                f"provider class must be a type, got {type(provider_cls).__name__}"
            )

        cls._PROVIDERS[normalized] = provider_cls
        logger.debug("Registered evaluator provider '%s'", normalized)

    @classmethod
    def list_providers(cls) -> list[str]:
        """列出全部可用 provider 名（含尚未懒导入的）。

        Args:
            无。

        Returns:
            升序 provider 名列表，如 ``["composite", "custom", "ragas"]``。

        Raises:
            无。

        Note:
            必须并入 ``_LAZY_PROVIDERS``：错误信息里漏掉 ragas/composite 会误导用户。
        """
        names = set(cls._PROVIDERS) | set(cls._LAZY_PROVIDERS)
        return sorted(names)

    @classmethod
    def create(cls, settings: Any = None, **overrides: Any) -> BaseEvaluator:
        """按配置创建评估器。

        Args:
            settings: 完整 ``Settings``、裸 ``EvaluationSettings``，或 None。
            **overrides: 传给评估器构造器的参数；其中 ``provider`` / ``enabled``
                会被本工厂消费（临时覆盖配置），其余（``metrics`` 等）原样转交。

        Returns:
            实例化完成的 ``BaseEvaluator``（可能是 ``NoneEvaluator``）。

        Raises:
            ValueError: provider 未注册且不可懒导入（附缺依赖提示）时。

        Note:
            实例化异常原样抛出（见模块 docstring 的"注意事项"）。
        """
        # Step 1: 兼容双形态 settings——有 .evaluation 属性就是完整 Settings。
        evaluation_settings = cls._resolve_evaluation_settings(settings)

        # Step 2: 解析 enabled（显式覆盖 → 配置 → 默认 True）。
        override_enabled = overrides.pop("enabled", None)
        enabled = (
            override_enabled
            if override_enabled is not None
            else getattr(evaluation_settings, "enabled", True)
        )

        # Step 3: 解析 provider（显式覆盖 → 配置 → 默认 "none"，即"不配置就不评估"）。
        override_provider = overrides.pop("provider", None)
        raw_provider = override_provider or getattr(evaluation_settings, "provider", None) or "none"
        provider = str(raw_provider).strip().lower()

        # Step 4: 关闭分支：不查表、不 import，直接返回空评估器。
        if not enabled or provider in cls._DISABLED_PROVIDERS:
            logger.debug("Evaluator disabled (enabled=%s, provider=%s)", enabled, provider)
            return NoneEvaluator()

        # Step 5: 取实现类——先查即时注册表，再尝试懒导入。
        provider_cls = cls._PROVIDERS.get(provider)
        if provider_cls is None and provider in cls._LAZY_PROVIDERS:
            provider_cls = cls._load_lazy_provider(provider)

        if provider_cls is None:
            available = ", ".join(cls.list_providers()) or "<none registered>"
            raise ValueError(
                f"Unknown evaluator provider: '{provider}'. "
                f"Available providers: {available}"
            )

        # Step 6: 实例化。settings 原样传入，让评估器自己决定读哪一段配置
        # （CustomEvaluator 与 RagasEvaluator 都同时兼容完整 Settings 与子配置）。
        evaluator = provider_cls(settings=settings, **overrides)  # type: ignore[call-arg]

        logger.debug(
            "Created evaluator provider '%s' (%s)", provider, type(evaluator).__name__
        )
        return evaluator

    @classmethod
    def _resolve_evaluation_settings(cls, settings: Any) -> Any:
        """从完整 Settings 或裸 EvaluationSettings 中取出评估配置段。

        Args:
            settings: 完整 ``Settings``、``EvaluationSettings`` 或 None。

        Returns:
            评估配置对象；None 输入返回 None。

        Raises:
            无。

        Note:
            判据是"有没有 ``.evaluation`` 属性"（规格 8.7 的"双形态兼容"）。
            注意不能写成 ``isinstance(settings, Settings)``：评估面板传的是
            ``dataclasses.replace`` 出来的子配置对象，不是 Settings 实例。
        """
        # Step 1: None 直接返回，后续 getattr 全部走默认值。
        if settings is None:
            return None
        # Step 2: 有 evaluation 属性 → 完整 Settings；否则认为已经是评估子配置。
        return getattr(settings, "evaluation", settings)

    @classmethod
    def _load_lazy_provider(cls, provider: str) -> type[BaseEvaluator]:
        """懒导入某个 provider 的评估器类，并缓存进注册表。

        Args:
            provider: 已在 ``_LAZY_PROVIDERS`` 中的 provider 名。

        Returns:
            评估器类。

        Raises:
            ValueError: 模块不可导入（缺 ragas/datasets 等依赖），或模块里没有对应类时。

        Note:
            成功后才写回 ``_PROVIDERS``：导入失败不缓存，修好依赖后无需重启也能再试。
        """
        module_path, class_name = cls._LAZY_PROVIDERS[provider]

        # Step 1: 动态导入。ImportError 的原始信息要带出来——它通常直接说明缺哪个包。
        try:
            module = importlib.import_module(module_path)
        except ImportError as exc:
            raise ValueError(
                f"Evaluator provider '{provider}' requires optional dependencies "
                f"that are not installed (module '{module_path}'): {exc}. "
                f"Install ragas/datasets or set evaluation.provider='custom'."
            ) from exc

        # Step 2: 取类并校验。类名对不上通常意味着版本不一致或代码未落地。
        provider_cls = getattr(module, class_name, None)
        if not isinstance(provider_cls, type):
            raise ValueError(
                f"Evaluator provider '{provider}' is invalid: "
                f"{module_path}.{class_name} is not a class"
            )

        # Step 3: 成功的导入结果写回注册表，避免每次 create 都走 importlib。
        cls.register_provider(provider, provider_cls)
        return provider_cls
