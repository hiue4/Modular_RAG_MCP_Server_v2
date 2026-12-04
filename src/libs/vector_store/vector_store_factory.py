"""VectorStore 工厂：按 ``settings.vector_store.provider`` 路由到具体后端。

为什么存在这个模块
------------------
"换向量库不改业务代码"是项目的核心卖点之一。业务侧（VectorUpserter / DenseRetriever）
只 import ``BaseVectorStore`` 与 ``VectorStoreFactory``；具体是 Chroma 还是未来的 Qdrant，
由配置文件里一个字符串决定。注册表 + 字符串路由把"实现选择"从代码里彻底剥离，
也让测试可以注册一个内存假实现而不必碰真实 Chroma。

它在流水线中的位置
------------------
    config/settings.yaml (vector_store.provider)
        → VectorStoreFactory.create(settings) → ChromaStore → Upserter / Retriever

设计原则：
- **注册与工厂分离**：本模块**不注册任何内置 provider**（规格 8.5 / 8.9 第 3 条）；
  ``"chroma"`` 的注册发生在 ``src/libs/vector_store/__init__.py`` 包导入时。
  这样工厂本身可以独立 import（测试注册假实现时不会顺带把 chromadb 拖进来）。
- **配置驱动**：provider 字符串统一小写/去空白后查表，yaml 里写 ``"Chroma"`` 也能命中。
- **可扩展**：``register_provider`` 是公开 API，第三方后端可以以插件方式挂进来。
- **错误可操作**：未命中注册表时错误信息必须列出当前可用 provider，而不是只说 "not found"。

注意事项：
- ``create`` 支持用 ``provider`` 关键字临时覆盖配置（评估面板、A/B 对比会用到）；
  该键会被弹出，**不会**传给后端构造器。
- 实例化异常统一包装 ``RuntimeError``（与 ChromaStore 的行为保持一致），便于上层用一个
  except 分支处理"后端不可用"。
"""

from __future__ import annotations

from typing import Any

from src.core.settings import Settings
from src.libs.vector_store.base_vector_store import BaseVectorStore
from src.observability.logger import get_logger

logger = get_logger("modular-rag.vector_store.factory")


class VectorStoreFactory:
    """向量库后端的注册表 + 工厂。

    职责：
        维护 ``provider 名 → 实现类`` 的映射，并按配置实例化对应后端。

    设计原则：
        - 注册表挂在**类**上（而非实例）：工厂是无状态的，进程内共享一份注册表即可；
          调用方也不需要先构造工厂对象，直接用类方法。
        - 延迟失败：导入本模块不会导入 chromadb，只有真正 create 到该 provider 时才实例化。

    Attributes:
        _PROVIDERS: 类级注册表 ``{provider: 实现类}``。初始为空——内置实现由包
            ``__init__.py`` 在导入期注册（规格 8.9 第 3 条）。

    Example:
        >>> from src.libs.vector_store import ChromaStore, VectorStoreFactory
        >>> "chroma" in VectorStoreFactory.list_providers()
        True
        >>> VectorStoreFactory.register_provider("memory", ChromaStore)  # 演示用
        >>> "memory" in VectorStoreFactory.list_providers()
        True

    Note:
        注册表是进程级全局状态，测试之间会互相污染；测试里注册的假实现请自行在
        ``finally`` 中清理（或使用唯一 provider 名）。
    """

    # 类级注册表。刻意留空：内置 provider 由包 __init__ 注册，避免工厂模块自带导入副作用。
    _PROVIDERS: dict[str, type[BaseVectorStore]] = {}

    @classmethod
    def register_provider(cls, name: str, provider_cls: type[BaseVectorStore]) -> None:
        """注册一个向量库后端实现。

        Args:
            name: provider 名（大小写不敏感，内部统一转小写去空白）。
            provider_cls: 实现类；必须可调用（通常应是 ``BaseVectorStore`` 子类）。

        Returns:
            None。

        Raises:
            ValueError: ``name`` 为空/非字符串，或 ``provider_cls`` 不是类时。

        Note:
            同名重复注册是允许的（后者覆盖前者）：这让"测试替身覆盖内置实现"变得简单，
            也让插件可以在运行时替换某个 provider 而不需要先反注册。
        """
        # Step 1: 名字归一化。yaml 里写 "Chroma" 与 "chroma" 必须命中同一条目。
        normalized = str(name).strip().lower() if isinstance(name, str) else ""
        if not normalized:
            raise ValueError("provider name must be a non-empty string")

        # Step 2: 只要求"是个类"——不强校验必须继承 BaseVectorStore，方便测试用轻量替身。
        if not isinstance(provider_cls, type):
            raise ValueError(
                f"provider class must be a type, got {type(provider_cls).__name__}"
            )

        # Step 3: 写入类级注册表（覆盖语义见 docstring 的 Note）。
        cls._PROVIDERS[normalized] = provider_cls
        logger.debug("Registered vector store provider '%s'", normalized)

    @classmethod
    def list_providers(cls) -> list[str]:
        """列出当前已注册的 provider 名（升序）。

        Args:
            无。

        Returns:
            provider 名列表，如 ``["chroma"]``。

        Raises:
            无。
        """
        # 排序返回：错误信息与 CLI 展示都需要稳定顺序，避免每次运行输出不同。
        return sorted(cls._PROVIDERS)

    @classmethod
    def create(cls, settings: Settings, **override_kwargs: Any) -> BaseVectorStore:
        """按配置创建向量库后端实例。

        Args:
            settings: 完整 ``Settings`` 对象，读取 ``settings.vector_store.provider``。
            **override_kwargs: 传给后端构造器的参数；其中 ``provider`` 会被识别为
                "临时覆盖 provider"，不会传给构造器（其余参数原样传递，
                如 ``collection_name`` / ``persist_directory``）。

        Returns:
            实例化完成的 ``BaseVectorStore`` 子类对象。

        Raises:
            ValueError: ``settings`` 为 None、provider 为空、或 provider 未注册时
                （错误信息会列出可用项）。
            RuntimeError: 后端实例化/初始化失败时（目录不可写、collection 名非法……）。

        Note:
            ``settings`` 必须是完整 Settings 而不是 ``VectorStoreSettings``，
            因为后端可能需要读取其它配置段（当前 ChromaStore 还需要 resolve_path）。
        """
        # Step 1: settings 是必需依赖——没有它连 provider 都不知道该选谁。
        if settings is None:
            raise ValueError("settings is required to create a vector store")

        # Step 2: 解析 provider：显式覆盖优先 → 配置值 → 明确报错（不静默回退 chroma）。
        override_provider = override_kwargs.pop("provider", None)
        configured_provider = getattr(
            getattr(settings, "vector_store", None), "provider", None
        )
        raw_provider = override_provider or configured_provider

        if not isinstance(raw_provider, str) or not raw_provider.strip():
            raise ValueError(
                "vector_store.provider must be a non-empty string; "
                "check config/settings.yaml"
            )
        provider = raw_provider.strip().lower()

        # Step 3: 查注册表。未命中时列出可用项，让用户一眼看出是拼写问题还是漏注册。
        provider_cls: type[BaseVectorStore] | None = cls._PROVIDERS.get(provider)
        if provider_cls is None:
            available = ", ".join(cls.list_providers()) or "<none registered>"
            raise ValueError(
                f"Unknown vector store provider: '{provider}'. "
                f"Available providers: {available}. "
                f"Note: built-in providers are registered when "
                f"'src.libs.vector_store' is imported."
            )

        # Step 4: 实例化。settings 以位置参数传入，与各后端的构造签名保持一致。
        # mypy 看到的是基类 __init__(self) 的签名，而实际子类都接受 settings；
        # 这里是有意的动态分发，故忽略 call-arg。
        try:
            store = provider_cls(settings, **override_kwargs)  # type: ignore[call-arg]
        except Exception as exc:  # noqa: BLE001 - 初始化失败统一包成 RuntimeError
            raise RuntimeError(
                f"Failed to initialize vector store provider '{provider}': {exc}"
            ) from exc

        logger.debug("Created vector store provider '%s' (%s)", provider, type(store).__name__)
        return store
