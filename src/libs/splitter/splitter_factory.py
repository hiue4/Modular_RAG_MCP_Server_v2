"""Splitter 工厂：按 ``settings.ingestion.splitter`` 路由到具体切分实现。

为什么存在这个模块
------------------
切分策略是可插拔组件（规格 8.4）：pipeline 只该知道"给我一个 Splitter"，而不该知道
当前配置选的是递归切分还是未来的语义切分。工厂把"配置字符串 → 实现类"的映射收敛到
一处，新增 provider 只需在模块尾部注册，不改任何调用点。

它在流水线中的位置
------------------
    settings.yaml(ingestion.splitter) ──> **SplitterFactory.create()** ──> DocumentChunker

设计原则：
- **注册表模式**：类级字典 ``_providers`` 保存 provider 名到类的映射，支持外部
  ``register_provider`` 扩展（测试也可注册假实现）。
- **模块尾部自注册**：内置的 ``recursive`` 在本模块导入尾部注册（规格 8.9 第 3 条），
  与 LLM provider 注册在包 ``__init__`` 的做法刻意不同。
- **缺包静默降级**：langchain 未安装时不注册 ``recursive``，只 warning——包导入与其它
  provider 仍可用。
- **错误归一**：未知 provider 与实例化失败都包装成 ``RuntimeError``，调用方只处理
  项目自己的异常语义。

注意事项：
- 注册位置不能挪到 ``splitter/__init__.py``：那样"导入包"就等价于"注册内置实现"，
  与规格要求的工厂自注册语义冲突，且会加大包导入的耦合。
- provider 名大小写不敏感（统一 ``lower()``），与其它工厂保持一致。
- 工厂不持有实例：每次 ``create`` 都新建 Splitter，避免配置切换后复用旧参数。
"""

from __future__ import annotations

from typing import Any

from src.core.settings import Settings
from src.libs.splitter.base_splitter import BaseSplitter
from src.observability.logger import get_logger

logger = get_logger("modular-rag.libs.splitter.factory")


class SplitterFactory:
    """切分器工厂（注册表 + 类方法，无需实例化）。

    职责：根据配置中的 provider 名创建对应的 :class:`BaseSplitter` 实例，并维护
    provider 注册表。

    设计原则：
    - **无状态实例**：全部方法都是 classmethod，调用方直接 ``SplitterFactory.create(settings)``。
    - **可扩展**：``register_provider`` 允许注册自定义实现，键统一小写。
    - **快速失败**：配置了未注册的 provider 立即 RuntimeError，而不是悄悄回退到默认实现
      （静默回退会让配置错误长期不可见）。

    Attributes:
        _providers: provider 名（小写）到切分器类的映射；类级共享，模块尾部填充。

    Example:
        >>> factory = SplitterFactory
        >>> "recursive" in factory.list_providers()
        True
        >>> splitter = factory.create(load_settings())  # doctest: +SKIP
        >>> isinstance(splitter, BaseSplitter)  # doctest: +SKIP
        True

    Note:
        ``create`` 的 ``**override_kwargs`` 会原样传给实现类构造函数，测试可用它覆盖
        ``chunk_size`` / ``chunk_overlap``，而不必改 settings。
    """

    _providers: dict[str, type[BaseSplitter]] = {}

    @classmethod
    def register_provider(cls, name: str, splitter_cls: type[BaseSplitter]) -> None:
        """注册一个切分器实现（重复注册同名 provider 会覆盖旧值）。

        Args:
            name: provider 名称（大小写不敏感，首尾空白会被去掉）。
            splitter_cls: 切分器类，必须是 :class:`BaseSplitter` 的子类。

        Returns:
            None。

        Raises:
            ValueError: ``name`` 为空/非字符串，或 ``splitter_cls`` 不是 BaseSplitter
                的子类时。

        Note:
            覆盖语义是有意的：测试可以用同名 provider 替换真实实现做隔离验证。
        """
        # Step 1: 名称必须是非空字符串——空键会让 create 的查表语义变得不可预测。
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Splitter provider name must be a non-empty string")

        # Step 2: 类型检查先判 isinstance(type)，否则 issubclass 对非类会抛 TypeError。
        if not isinstance(splitter_cls, type) or not issubclass(splitter_cls, BaseSplitter):
            raise ValueError(
                f"Splitter class '{splitter_cls!r}' must inherit from BaseSplitter"
            )

        # Step 3: 统一小写存储，保证 create 侧大小写不敏感。
        cls._providers[name.strip().lower()] = splitter_cls

    @classmethod
    def create(cls, settings: Settings, **override_kwargs: Any) -> BaseSplitter:
        """按配置创建切分器实例。

        Args:
            settings: 全局配置；provider 取 ``settings.ingestion.splitter``。
                ``ingestion`` 段缺省时回退到 ``"recursive"``（与默认配置一致）。
            **override_kwargs: 透传给实现类构造函数，如 ``chunk_size=500``。

        Returns:
            已实例化的 :class:`BaseSplitter` 子类对象。

        Raises:
            RuntimeError: provider 未注册（拼写错误或依赖缺失），或实例化失败时
                （如非法 ``chunk_size``）。

        Note:
            实例化异常统一包装成 RuntimeError 并保留原始异常链：调用方既能拿到统一的
            异常类型，也能在日志里看到根因。
        """
        # Step 1: 解析 provider 名。ingestion 是 Optional 段，必须判空后再取字段。
        ingestion = settings.ingestion if settings is not None else None
        configured = ingestion.splitter if ingestion is not None else None
        provider = (configured or "recursive").strip().lower()

        # Step 2: 查注册表；未注册说明配置错误或依赖缺失，直接失败并列出可用项。
        splitter_cls = cls._providers.get(provider)
        if splitter_cls is None:
            available = ", ".join(sorted(cls._providers)) or "<none>"
            raise RuntimeError(
                f"Unsupported splitter provider: '{provider}'. Registered providers: {available}"
            )

        # Step 3: 实例化并统一包装异常（构造期的 ValueError/ImportError 都带上 provider 名）。
        try:
            # 基类 __init__(self) 不含 settings，但 RecursiveSplitter 接受 —— 动态分发。
            return splitter_cls(settings, **override_kwargs)  # type: ignore[call-arg]
        except Exception as exc:
            raise RuntimeError(f"Failed to create splitter '{provider}': {exc}") from exc

    @classmethod
    def list_providers(cls) -> list[str]:
        """返回已注册的 provider 名列表。

        Args:
            无。

        Returns:
            provider 名列表，按注册先后顺序排列。

        Raises:
            无。

        Note:
            返回列表而非 dict 视图：调用方可能排序/打印，不希望暴露内部注册表引用。
        """
        # Step 1: list() 复制键视图，外部修改返回值不会影响注册表。
        return list(cls._providers.keys())


def _register_builtin_providers() -> None:
    """把内置 provider 注册进工厂（模块导入尾部调用一次）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。任何导入失败都降级为 warning，保证工厂模块本身始终可导入。

    Note:
        规格 8.9 第 3 条要求 splitter 的注册发生在**工厂模块自身**，而不是包 ``__init__``；
        因此这个函数在本模块末尾被调用，且只调用一次（模块导入天然幂等）。
    """
    # Step 1: 延迟导入实现类——工厂模块要能在 langchain 缺失时被安全导入。
    try:
        from src.libs.splitter.recursive_splitter import LANGCHAIN_AVAILABLE, RecursiveSplitter
    except ImportError as exc:
        logger.warning(
            "RecursiveSplitter is unavailable; 'recursive' provider not registered: %s", exc
        )
        return

    # Step 2: langchain 缺失时静默跳过注册（只留 warning），不影响工厂导入与其它 provider。
    if not LANGCHAIN_AVAILABLE:
        logger.warning(
            "langchain-text-splitters is not installed; 'recursive' provider not registered"
        )
        return

    # Step 3: 注册唯一的当前生产实现。
    SplitterFactory.register_provider("recursive", RecursiveSplitter)


# 模块导入即完成内置注册（规格 8.9 第 3 条：注册位置固定在工厂模块尾部）。
_register_builtin_providers()
