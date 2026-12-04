"""LLM 工厂：按 settings 的 provider 字段把"抽象契约"路由到"具体实现"。

为什么存在这个模块
------------------
业务层（ChunkRefiner / MetadataEnricher / ImageCaptioner / LLMReranker）只 import
:class:`~src.libs.llm.base_llm.BaseLLM` 与 :class:`~src.libs.llm.base_vision_llm.BaseVisionLLM`，
实例由本工厂按 ``config/settings.yaml`` 生产。换厂商 = 改一行 yaml，业务代码零改动；
同时所有"provider 不存在 / 缺 Key / 初始化失败"的错误都从这里统一抛出，错误信息可集中维护。

它在流水线中的位置
-----------------
    IngestionPipeline / HybridSearch / MCP tools
        └── LLMFactory.create(settings) / create_vision_llm(settings)
              └── 具体 Provider 实例（OpenAI / Azure / DeepSeek / Ollama）

设计原则：
- **注册表驱动**：工厂不 import 具体实现类（除了 vision 的尾部自注册），新增 Provider 只需
  ``register_provider("name", Cls)``，实现对工厂零侵入。
- **配置缺失可操作**：provider 为空/未注册时，错误信息列出已注册项并指出 yaml 字段路径。
- **初始化失败统一包装**：Provider 构造期的 ``ValueError``（如缺 Key）一律包成 ``RuntimeError``，
  调用方只需处理"运行时依赖故障"这一种语义。

注意事项：
- **注册位置是规格的一部分（8.1.5 / 8.9-3）**：
  文本 provider（openai/azure/deepseek/ollama）在 ``src/libs/llm/__init__.py`` 包导入时注册；
  vision provider（openai/azure/deepseek）在**本模块尾部**自注册。
  因此 ``from src.libs.llm import LLMFactory`` 之后两张表都已就绪，而单独
  ``import src.libs.llm.llm_factory`` 也能拿到 vision 表（尾部注册随模块导入执行）。
- 工厂**不检查** ``vision_llm.enabled``：开关语义在消费方 ImageCaptioner（规格 8.1.5 / 9.4.3）。
  工厂只负责"能不能造出来"，不负责"该不该用"。
- 本模块不导入文本实现类（避免循环导入与不必要的耦合），文本注册由包 ``__init__`` 完成。
"""

from __future__ import annotations

from typing import Any

from src.core.settings import Settings
from src.libs.llm.azure_vision_llm import AzureVisionLLM
from src.libs.llm.base_llm import BaseLLM
from src.libs.llm.base_vision_llm import BaseVisionLLM
from src.libs.llm.deepseek_vision_llm import DeepSeekVisionLLM
from src.libs.llm.openai_vision_llm import OpenAIVisionLLM

# 文本 / 视觉两张注册表。键统一小写，值必须是相应基类的子类。
# 放在模块级（而不是类属性）便于测试直接清空/恢复，也避免"工厂类被继承后注册表被复制"。
_PROVIDERS: dict[str, type[BaseLLM]] = {}
_VISION_PROVIDERS: dict[str, type[BaseVisionLLM]] = {}


class LLMFactory:
    """文本与视觉 LLM 的统一工厂。

    职责：
        维护 provider 注册表，并按 ``settings`` 中的 provider 字段实例化对应实现类。

    设计原则：
        - **类方法即 API**：调用方不需要实例化工厂（``LLMFactory.create(settings)``）。
        - **失败信息可操作**：查不到 provider 时同时给出"已注册列表"和"该改哪个字段"。
        - **不缓存实例**：每次 create 都新建实例。LLM 实例持有密钥与端点，缓存会让
          "换配置重启 / 测试内替换 settings" 变得不可预期；构造成本本身可以忽略。

    Attributes:
        无实例属性（纯静态路由）。

    Example:
        >>> from src.core.settings import load_settings
        >>> settings = load_settings()                       # doctest: +SKIP
        >>> llm = LLMFactory.create(settings)                # doctest: +SKIP
        >>> vision = LLMFactory.create_vision_llm(settings)  # doctest: +SKIP
        >>> "deepseek" in LLMFactory.list_providers()
        True

    Note:
        ``create_vision_llm`` 的 provider 回退规则：``vision_llm.provider`` → ``llm.provider``；
        两者都没有时给出明确的 ValueError。
    """

    @classmethod
    def register_provider(cls, name: str, provider_cls: type[BaseLLM]) -> None:
        """注册一个文本 LLM 实现。

        Args:
            name: 路由键（如 ``"openai"``）；内部统一转小写。
            provider_cls: 必须是 :class:`BaseLLM` 的子类（类本身，不是实例）。

        Returns:
            None。

        Raises:
            TypeError: ``provider_cls`` 不是 BaseLLM 子类时。
            ValueError: ``name`` 为空/全是空白时。

        Note:
            重复注册同名 provider 会**覆盖**旧值：测试里用子类替换真实实现（如 FakeLLM）
            依赖这个行为，因此不做"禁止覆盖"的严格校验。
        """
        # Step 1: 子类校验——注册错类（例如把 Embedding 传进来）必须当场炸，而不是运行时才怪。
        if not isinstance(provider_cls, type) or not issubclass(provider_cls, BaseLLM):
            raise TypeError(
                f"provider_cls must be a BaseLLM subclass, got {provider_cls!r}"
            )

        # Step 2: 键归一化成非空小写字符串，yaml 里写 "OpenAI" 也能命中。
        key = str(name).strip().lower()
        if not key:
            raise ValueError("provider name must be a non-empty string")

        # Step 3: 入表（同名覆盖，见 Note）。
        _PROVIDERS[key] = provider_cls

    @classmethod
    def register_vision_provider(
        cls, name: str, provider_cls: type[BaseVisionLLM]
    ) -> None:
        """注册一个视觉 LLM 实现。

        Args:
            name: 路由键（如 ``"azure"``）；内部统一转小写。
            provider_cls: 必须是 :class:`BaseVisionLLM` 的子类。

        Returns:
            None。

        Raises:
            TypeError: ``provider_cls`` 不是 BaseVisionLLM 子类时。
            ValueError: ``name`` 为空/全是空白时。

        Note:
            与文本注册分开两张表：视觉与文本的 provider 集合不同（Vision 没有 ollama 实现），
            混在一张表里会让"哪些名字能用于 vision"变得不清晰。
        """
        # Step 1: 子类校验。
        if not isinstance(provider_cls, type) or not issubclass(
            provider_cls, BaseVisionLLM
        ):
            raise TypeError(
                f"provider_cls must be a BaseVisionLLM subclass, got {provider_cls!r}"
            )

        # Step 2: 键归一化。
        key = str(name).strip().lower()
        if not key:
            raise ValueError("provider name must be a non-empty string")

        # Step 3: 入表。
        _VISION_PROVIDERS[key] = provider_cls

    @classmethod
    def list_providers(cls) -> list[str]:
        """返回已注册的文本 provider 名称（排序后）。

        Args:
            无。

        Returns:
            排序后的名称列表，如 ``["azure", "deepseek", "ollama", "openai"]``。

        Raises:
            无。

        Note:
            返回**新列表**：调用方排序/改动不会影响注册表的迭代顺序。
        """
        # Step 1: 复制并排序，保证输出稳定（错误信息与测试断言都依赖顺序稳定）。
        return sorted(_PROVIDERS)

    @classmethod
    def list_vision_providers(cls) -> list[str]:
        """返回已注册的视觉 provider 名称（排序后）。

        Args:
            无。

        Returns:
            排序后的名称列表，如 ``["azure", "deepseek", "openai"]``。

        Raises:
            无。
        """
        # Step 1: 复制并排序。
        return sorted(_VISION_PROVIDERS)

    @classmethod
    def create(cls, settings: Settings, **override_kwargs: Any) -> BaseLLM:
        """按 ``settings.llm.provider`` 创建文本 LLM 实例。

        Args:
            settings: 已加载的 :class:`Settings`（必填）。
            **override_kwargs: 透传给 Provider 构造函数的覆盖项，如 ``api_key`` / ``base_url`` /
                ``model`` / ``timeout``；测试常用 ``api_key="test"``。

        Returns:
            具体 :class:`BaseLLM` 子类实例。

        Raises:
            ValueError: ``settings`` 为 None、provider 为空、或 provider 未注册时。
            RuntimeError: Provider 构造失败（如缺 API Key）时，原始异常挂在 ``__cause__`` 上。

        Note:
            实例化用**位置参数**传 settings（``provider_cls(settings, **override_kwargs)``），
            因为四个 Provider 的构造签名统一把 settings 放在第一个位置。
        """
        # Step 1: settings 必填——工厂无从凭空知道 provider。
        if settings is None:
            raise ValueError(
                "settings is required to create an LLM. Load config/settings.yaml first."
            )

        # Step 2: 读 provider 并归一化；空值给出"该改哪个字段"的提示。
        provider = str(getattr(settings.llm, "provider", "") or "").strip().lower()
        if not provider:
            raise ValueError(
                "No LLM provider configured. Set 'llm.provider' in config/settings.yaml "
                f"to one of: {cls.list_providers() or ['<none registered>']}."
            )

        # Step 3: 查表；未注册时列出已注册项，避免"拼错 provider 名"变成玄学。
        provider_cls = _PROVIDERS.get(provider)
        if provider_cls is None:
            raise ValueError(
                f"Unknown LLM provider '{provider}'. Registered providers: "
                f"{cls.list_providers()}. Set 'llm.provider' in config/settings.yaml."
            )

        # Step 4: 实例化；把缺 Key 之类的 ValueError 包装成 RuntimeError（规格 8.1.5）。
        try:
            return provider_cls(settings, **override_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize LLM provider '{provider}': {exc}"
            ) from exc

    @classmethod
    def create_vision_llm(
        cls, settings: Settings, **override_kwargs: Any
    ) -> BaseVisionLLM:
        """按 ``settings.vision_llm.provider`` 创建视觉 LLM 实例（缺省回退 ``llm.provider``）。

        Args:
            settings: 已加载的 :class:`Settings`（必填）。
            **override_kwargs: 透传给 Provider 构造函数的覆盖项，如 ``api_key`` /
                ``base_url`` / ``model`` / ``deployment_name`` / ``max_image_size``。

        Returns:
            具体 :class:`BaseVisionLLM` 子类实例。

        Raises:
            ValueError: ``settings`` 为 None、provider 为空或未注册时。
            RuntimeError: Provider 构造失败（缺 Key/端点/部署名）时。

        Note:
            规格 8.1.5：这里**不检查** ``vision_llm.enabled``——即使配置里关闭了图片打标，
            工厂仍能造出实例；是否使用由 ImageCaptioner 决定。
        """
        # Step 1: settings 必填。
        if settings is None:
            raise ValueError(
                "settings is required to create a vision LLM. Load config/settings.yaml first."
            )

        # Step 2: provider 回退链：vision_llm.provider → llm.provider（规格 8.1.5）。
        vision_settings = settings.vision_llm
        provider = str(
            getattr(vision_settings, "provider", "") if vision_settings is not None else ""
        ).strip().lower()
        if not provider:
            provider = str(getattr(settings.llm, "provider", "") or "").strip().lower()

        # Step 3: 仍为空 → 明确提示两处字段都可配置。
        if not provider:
            raise ValueError(
                "No vision LLM provider configured. Set 'vision_llm.provider' (or "
                f"'llm.provider') in config/settings.yaml to one of: {cls.list_vision_providers()}."
            )

        # Step 4: 查表并给出可操作错误。
        provider_cls = _VISION_PROVIDERS.get(provider)
        if provider_cls is None:
            raise ValueError(
                f"Unknown vision LLM provider '{provider}'. Registered vision providers: "
                f"{cls.list_vision_providers()}. Set 'vision_llm.provider' in "
                "config/settings.yaml."
            )

        # Step 5: 实例化并统一包装异常。
        try:
            return provider_cls(settings, **override_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize vision LLM provider '{provider}': {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# Vision provider 自注册（规格 8.1.5：**本模块尾部**注册，而不是包 __init__）。
#
# 为什么放文件末尾而不是顶部：注册是"模块导入的最后一个动作"，放在尾部可以让人一眼确认
# "import 本模块 ⇒ 这两张表已就绪"。放在顶部虽然也能工作，但读者需要翻到最后才知道注册
# 表何时被填充，且容易在注册之后又 import 别的模块，产生顺序歧义。
# 文本 provider 的注册不在这里——它在 src/libs/llm/__init__.py 导入时完成（规格 8.9-3）。
# ---------------------------------------------------------------------------
LLMFactory.register_vision_provider("openai", OpenAIVisionLLM)
LLMFactory.register_vision_provider("azure", AzureVisionLLM)
LLMFactory.register_vision_provider("deepseek", DeepSeekVisionLLM)
