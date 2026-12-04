"""Reranker 工厂：按 ``settings.rerank`` 的开关与 provider 路由到具体精排后端。

为什么存在这个模块
------------------
精排有三个后端（``none`` / ``cross_encoder`` / ``llm``），其中两个带重依赖或外部调用。
如果业务侧直接 import 它们，任何一次"关掉精排"的部署仍然要背上 sentence-transformers
与 LLM SDK 的导入成本，甚至因为缺依赖而启动失败。工厂用**懒注册**解决这个问题：
只有真正选择某个 provider 时才 import 对应模块并登记，``none`` 路径永远只有纯 Python。

它在流水线中的位置
------------------
    CoreReranker.__init__
        → settings.rerank.enabled == False → NoneReranker（不经过工厂）
        → settings.rerank.enabled == True  → RerankerFactory.create(settings)
                                              → 具体后端（失败由 CoreReranker 兜底）

设计原则：
- **懒注册**：``cross_encoder`` / ``llm`` 的 import 发生在 ``create`` 内部
  （规格 8.6 明确要求，与 vector_store 的"包导入期注册"相反）。
- **开关优先**：``enabled=False`` 或 ``provider in {none, disabled}`` 直接返回
  ``NoneReranker``，**不查注册表**——这样"关掉精排"永远不会因为环境缺依赖而失败。
- **错误可操作**：未知 provider 抛 ``ValueError`` 并列出全部可用项（含尚未懒加载的）；
  实例化失败（模型下载失败、API key 缺失）包装 ``RuntimeError`` 并保留原始异常链。

注意事项：
- 工厂返回的是 ``BaseReranker``：调用方不应 isinstance 检查具体后端，
  CoreReranker 的 ``_get_reranker_type`` 例外（它按类名分类做展示）。
- ``override_kwargs`` 里的 ``provider`` / ``enabled`` 会被本工厂消费，**不会**传给构造器；
  其余参数（``model`` / ``timeout`` / ``prompt_path`` / ``llm``）原样转交。
"""

from __future__ import annotations

import importlib
from typing import Any

from src.core.settings import Settings
from src.libs.reranker.base_reranker import BaseReranker, NoneReranker
from src.observability.logger import get_logger

logger = get_logger("modular-rag.reranker.factory")

# 立即注册的 provider：NoneReranker 零依赖，没有懒加载的必要。
# 其余两个后端放在 _LAZY_PROVIDERS 里，只有被选中时才 import。
_BUILTIN_PROVIDERS: dict[str, type[BaseReranker]] = {"none": NoneReranker}

# 懒加载表：provider 名 → (模块路径, 类名)。
# 用"模块路径 + 类名"而不是直接存类对象，正是为了不在本模块导入期触发 import。
_LAZY_PROVIDERS: dict[str, tuple[str, str]] = {
    "cross_encoder": ("src.libs.reranker.cross_encoder_reranker", "CrossEncoderReranker"),
    "llm": ("src.libs.reranker.llm_reranker", "LLMReranker"),
}


class RerankerFactory:
    """精排后端的注册表 + 工厂。

    职责：
        解析 ``settings.rerank`` 的开关与 provider，按需懒加载并实例化对应后端。

    设计原则：
        - 无实例状态：全部用类方法，调用方不需要先构造工厂对象。
        - 懒加载一次：注册后写回类级注册表，后续 create 不再走 import 路径。

    Attributes:
        _PROVIDERS: 类级注册表 ``{provider: 实现类}``，初始只含 ``"none"``。

    Example:
        >>> from src.libs.reranker import RerankerFactory
        >>> "llm" in RerankerFactory.list_providers()
        True
        >>> type(RerankerFactory.create(settings=None)).__name__
        'NoneReranker'

    Note:
        注册表是进程级全局状态；测试若注册了假实现，请自行在 ``finally`` 中恢复，
        或使用独特的 provider 名避免污染其它用例。
    """

    _PROVIDERS: dict[str, type[BaseReranker]] = dict(_BUILTIN_PROVIDERS)

    @classmethod
    def register_provider(cls, name: str, provider_cls: type[BaseReranker]) -> None:
        """注册一个精排后端实现。

        Args:
            name: provider 名（大小写不敏感）。
            provider_cls: 实现类；必须是可调用的类。

        Returns:
            None。

        Raises:
            ValueError: ``name`` 为空/非字符串，或 ``provider_cls`` 不是类时。

        Note:
            同名覆盖是允许的：既支持"测试替身覆盖真实实现"，也支持运行期替换后端。
        """
        # Step 1: 名字归一化，保证 yaml 里的大小写差异不影响路由。
        normalized = str(name).strip().lower() if isinstance(name, str) else ""
        if not normalized:
            raise ValueError("provider name must be a non-empty string")

        # Step 2: 只要求是类（不强校验继承关系），便于测试注入轻量替身。
        if not isinstance(provider_cls, type):
            raise ValueError(
                f"provider class must be a type, got {type(provider_cls).__name__}"
            )

        cls._PROVIDERS[normalized] = provider_cls
        logger.debug("Registered reranker provider '%s'", normalized)

    @classmethod
    def list_providers(cls) -> list[str]:
        """列出全部可用 provider 名（含尚未懒加载的）。

        Args:
            无。

        Returns:
            升序 provider 名列表，如 ``["cross_encoder", "llm", "none"]``。

        Raises:
            无。

        Note:
            必须把 ``_LAZY_PROVIDERS`` 也并进来：否则"未注册"错误信息会漏掉 llm/cross_encoder，
            用户拿到的可用项列表就是错的。
        """
        # 合并"已注册"与"可懒加载"两个来源，排序保证输出稳定。
        names = set(cls._PROVIDERS) | set(_LAZY_PROVIDERS)
        return sorted(names)

    @classmethod
    def create(cls, settings: Settings | None = None, **override_kwargs: Any) -> BaseReranker:
        """按配置创建精排后端。

        Args:
            settings: 完整 ``Settings``；None 时视为"未配置"，返回 ``NoneReranker``。
            **override_kwargs: 传给后端构造器的参数；其中 ``provider`` / ``enabled``
                会被本工厂消费（临时覆盖配置），其余（``model`` / ``timeout`` /
                ``prompt_path`` / ``llm``）原样传给目标后端。

        Returns:
            实例化完成的 ``BaseReranker``（可能是 ``NoneReranker``）。

        Raises:
            ValueError: provider 未注册/不可导入时（错误信息列出可用项）。
            RuntimeError: 后端实例化失败时（模型加载失败、LLM 构造失败……）。

        Note:
            ``enabled=False`` 时不查注册表、不 import 任何后端——这是"精排可完全关闭"的保证。
        """
        # Step 1: 取出 rerank 配置段。settings 为 None 时所有字段走默认值。
        rerank_settings = getattr(settings, "rerank", None) if settings is not None else None

        # Step 2: 解析 enabled（显式覆盖 → 配置 → 默认 True）。
        override_enabled = override_kwargs.pop("enabled", None)
        enabled = (
            override_enabled
            if override_enabled is not None
            else getattr(rerank_settings, "enabled", True)
        )

        # Step 3: 解析 provider（显式覆盖 → 配置 → 默认 "none"，即"不配置就不精排"）。
        override_provider = override_kwargs.pop("provider", None)
        raw_provider = override_provider or getattr(rerank_settings, "provider", None) or "none"
        provider = str(raw_provider).strip().lower()

        # Step 4: 关闭分支：enabled=False 或 provider 显式 none/disabled，直接返回直通实现。
        if not enabled or provider in {"none", "disabled"}:
            logger.debug("Reranker disabled (enabled=%s, provider=%s)", enabled, provider)
            return NoneReranker()

        # Step 5: 懒注册目标 provider（只在选中时才 import 对应模块）。
        cls._ensure_provider_registered(provider)

        # Step 6: 查表。走到这里仍未命中说明 provider 名拼错。
        provider_cls = cls._PROVIDERS.get(provider)
        if provider_cls is None:
            available = ", ".join(cls.list_providers()) or "<none registered>"
            raise ValueError(
                f"Unknown reranker provider: '{provider}'. "
                f"Available providers: {available}"
            )

        # Step 7: 实例化。settings 以关键字传入，与各后端的构造签名一致。
        try:
            # 基类 __init__(self) 不含 settings，但各后端都接受 —— 有意的动态分发。
            reranker = provider_cls(settings=settings, **override_kwargs)  # type: ignore[call-arg]
        except Exception as exc:  # noqa: BLE001 - 初始化失败统一包成 RuntimeError
            raise RuntimeError(
                f"Failed to initialize reranker provider '{provider}': {exc}"
            ) from exc

        logger.debug(
            "Created reranker provider '%s' (%s)", provider, type(reranker).__name__
        )
        return reranker

    @classmethod
    def _ensure_provider_registered(cls, provider: str) -> None:
        """确保某个 provider 已在注册表中（需要时执行懒导入并登记）。

        Args:
            provider: 归一化后的 provider 名。

        Returns:
            None。

        Raises:
            ValueError: provider 属于懒加载表但模块/类不可导入时（附缺依赖提示）。

        Note:
            这是规格 8.6 的"懒注册"落点：``importlib.import_module`` 在**函数体内**执行，
            因此模块顶层 import 本工厂不会拖入 sentence-transformers 或 LLM SDK。
        """
        # Step 1: 已注册（含 none 与之前懒加载过的）直接返回，避免重复 import。
        if provider in cls._PROVIDERS:
            return

        # Step 2: 不在懒加载表里就不是"可懒加载"的 provider，交给 create 报未知 provider。
        lazy_entry = _LAZY_PROVIDERS.get(provider)
        if lazy_entry is None:
            return

        module_path, class_name = lazy_entry
        # Step 3: 动态导入并取类。ImportError 说明该后端模块本身不可用（缺文件/缺依赖）。
        try:
            module = importlib.import_module(module_path)
        except ImportError as exc:
            raise ValueError(
                f"Reranker provider '{provider}' is not importable "
                f"(module '{module_path}'): {exc}. "
                f"Install the missing dependency or set rerank.provider='none'."
            ) from exc

        provider_cls = getattr(module, class_name, None)
        # Step 4: 模块存在但类名对不上，属于代码/版本不一致，同样按不可用处理。
        if not isinstance(provider_cls, type):
            raise ValueError(
                f"Reranker provider '{provider}' is invalid: "
                f"{module_path}.{class_name} is not a class"
            )

        # Step 5: 登记回类级注册表，后续 create 不再走 import 路径。
        cls.register_provider(provider, provider_cls)
