"""Embedding 工厂：按 ``settings.embedding.provider`` 路由到具体实现。

为什么存在这个模块
------------------
DenseEncoder / DenseRetriever 只依赖 :class:`~src.libs.embedding.base_embedding.BaseEmbedding`，
具体用哪家 embedding 由 yaml 决定。工厂把"provider 名 → 实现类"的映射集中在一处，
换供应商不需要动业务代码；同时统一了"provider 未注册 / 缺 Key"的错误信息。

它在流水线中的位置
-----------------
    DenseEncoder / DenseRetriever
        └── EmbeddingFactory.create(settings) ──> OpenAIEmbedding / AzureEmbedding / OllamaEmbedding

设计原则：
- **注册表驱动**：新增实现只需 ``register_provider("name", Cls)``，工厂零改动。
- **启动期 fail-fast**：provider 为空/未注册时立刻抛 ``ValueError`` 并列出可用项。
- **初始化失败统一包装**：Provider 构造期的 ValueError（缺 Key / 缺端点）包成 ``RuntimeError``，
  与 LLM 工厂保持完全一致的错误语义。

注意事项：
- 注册位置在**本模块尾部**（规格 8.2 / 8.9-3）：导入本模块即完成 openai/azure/ollama 三家的注册。
  这也是 ``from src.libs.embedding import embedding_factory`` 之后工厂直接可用的原因。
- 工厂不缓存实例：embedding 实例持有 Key 与端点，缓存会让"测试里替换 settings"变得不可预期；
  openai client 的连接池由实例内部缓存，构造成本可以忽略。
"""

from __future__ import annotations

from typing import Any

from src.core.settings import Settings
from src.libs.embedding.azure_embedding import AzureEmbedding
from src.libs.embedding.base_embedding import BaseEmbedding
from src.libs.embedding.ollama_embedding import OllamaEmbedding
from src.libs.embedding.openai_embedding import OpenAIEmbedding

# 注册表：键统一小写；值必须是 BaseEmbedding 子类。
# 放模块级便于测试直接清空/恢复，也避免工厂类被继承时注册表被意外复制。
_PROVIDERS: dict[str, type[BaseEmbedding]] = {}


class EmbeddingFactory:
    """Embedding 实现工厂。

    职责：
        维护 provider 注册表，并按 ``settings.embedding.provider`` 实例化对应实现。

    设计原则：
        - 类方法即 API，调用方无需实例化工厂。
        - 错误信息同时给出"已注册列表"与"该改哪个字段"。
        - 不检查任何"启用开关"：embedding 是检索链路的硬依赖，没有禁用语义。

    Attributes:
        无实例属性（纯静态路由）。

    Example:
        >>> from src.core.settings import load_settings
        >>> settings = load_settings()                       # doctest: +SKIP
        >>> embedding = EmbeddingFactory.create(settings)     # doctest: +SKIP
        >>> "ollama" in EmbeddingFactory.list_providers()
        True

    Note:
        ``embedding.dimensions`` 在 yaml 中是必填项，因此有 settings 时实例的
        ``get_dimension()`` 一定有值（Ollama 实现更是直接依赖它）。
    """

    @classmethod
    def register_provider(cls, name: str, provider_cls: type[BaseEmbedding]) -> None:
        """注册一个 embedding 实现。

        Args:
            name: 路由键（如 ``"openai"``）；内部统一转小写。
            provider_cls: 必须是 :class:`BaseEmbedding` 的子类（类本身，不是实例）。

        Returns:
            None。

        Raises:
            TypeError: ``provider_cls`` 不是 BaseEmbedding 子类时。
            ValueError: ``name`` 为空/全是空白时。

        Note:
            同名注册会覆盖旧值：测试里用 FakeEmbedding 替换真实实现依赖这一行为。
        """
        # Step 1: 子类校验——注册错类型必须当场暴露。
        if not isinstance(provider_cls, type) or not issubclass(
            provider_cls, BaseEmbedding
        ):
            raise TypeError(
                f"provider_cls must be a BaseEmbedding subclass, got {provider_cls!r}"
            )

        # Step 2: 键归一化。
        key = str(name).strip().lower()
        if not key:
            raise ValueError("provider name must be a non-empty string")

        # Step 3: 入表。
        _PROVIDERS[key] = provider_cls

    @classmethod
    def list_providers(cls) -> list[str]:
        """返回已注册的 embedding provider 名称（排序后）。

        Args:
            无。

        Returns:
            排序后的名称列表，如 ``["azure", "ollama", "openai"]``。

        Raises:
            无。

        Note:
            返回新列表，调用方修改不会影响注册表。
        """
        # Step 1: 复制并排序，保证输出稳定。
        return sorted(_PROVIDERS)

    @classmethod
    def create(cls, settings: Settings, **override_kwargs: Any) -> BaseEmbedding:
        """按 ``settings.embedding.provider`` 创建 embedding 实例。

        Args:
            settings: 已加载的 :class:`Settings`（必填）。
            **override_kwargs: 透传给 Provider 构造函数的覆盖项，如 ``api_key`` /
                ``base_url`` / ``model`` / ``dimensions``。

        Returns:
            具体 :class:`BaseEmbedding` 子类实例。

        Raises:
            ValueError: ``settings`` 为 None、provider 为空或未注册时。
            RuntimeError: Provider 构造失败（缺 Key / 缺端点）时，原始异常挂在 ``__cause__``。

        Note:
            实例化用位置参数传 settings，与四个 Provider 的统一构造签名一致。
        """
        # Step 1: settings 必填。
        if settings is None:
            raise ValueError(
                "settings is required to create an embedding. Load config/settings.yaml first."
            )

        # Step 2: 读 provider 并归一化；空值给出可操作提示。
        provider = str(getattr(settings.embedding, "provider", "") or "").strip().lower()
        if not provider:
            raise ValueError(
                "No embedding provider configured. Set 'embedding.provider' in "
                f"config/settings.yaml to one of: {cls.list_providers() or ['<none registered>']}."
            )

        # Step 3: 查表；未注册时列出已注册项。
        provider_cls = _PROVIDERS.get(provider)
        if provider_cls is None:
            raise ValueError(
                f"Unknown embedding provider '{provider}'. Registered providers: "
                f"{cls.list_providers()}. Set 'embedding.provider' in config/settings.yaml."
            )

        # Step 4: 实例化并统一包装异常（与 LLM 工厂同一语义）。
        try:
            return provider_cls(settings, **override_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize embedding provider '{provider}': {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# 三个 embedding provider 在本模块尾部自注册（规格 8.2 / 8.9-3）。
#
# 放在文件末尾：注册是"模块导入的最后一个动作"，导入本模块 ⇒ 注册表必已就绪。
# 与 LLM 文本 provider（在包 __init__ 注册）位置不同，这是规格明确要求的差异，不要挪动。
# ---------------------------------------------------------------------------
EmbeddingFactory.register_provider("openai", OpenAIEmbedding)
EmbeddingFactory.register_provider("azure", AzureEmbedding)
EmbeddingFactory.register_provider("ollama", OllamaEmbedding)
