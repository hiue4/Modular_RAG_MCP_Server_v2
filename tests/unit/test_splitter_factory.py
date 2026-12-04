"""Splitter 工厂单元测试：注册表、provider 路由、override 与错误包装。

为什么需要这个文件
------------------
``SplitterFactory`` 把 ``settings.ingestion.splitter`` 映射成具体切分器。它的关键契约：
``recursive`` 在工厂模块尾部自注册；未知 provider 必须 RuntimeError 并列出可用项；
构造失败（如非法 chunk_size）也统一包装成 RuntimeError；注册表支持同名覆盖以便测试替换。

设计原则：
- 所有用例在 ``finally`` 中恢复/清理类级注册表，避免影响其它测试文件。
- 用 Settings 副本驱动配置路由，用 override_kwargs 验证"不改配置也能覆盖参数"。
- 断言异常类型与可操作的错误文本，而不是具体实现类名以外的内部结构。

注意事项：
- ``create(settings=None)`` 合法：把 None 当作"未配置"，回退到 recursive。
- 注册表的顺序是插入顺序，``list_providers`` 不承诺排序，断言用集合/包含关系。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.core.settings import IngestionSettings, Settings, load_settings
from src.libs.splitter.base_splitter import BaseSplitter
from src.libs.splitter.recursive_splitter import RecursiveSplitter
from src.libs.splitter.splitter_factory import SplitterFactory

pytestmark = pytest.mark.unit


class _StubSplitter(BaseSplitter):
    """最小切分器替身，用于验证注册/覆盖语义。"""

    def __init__(self, settings: Settings | None = None, **kwargs: Any) -> None:
        """保存配置与覆盖参数。

        Args:
            settings: 可选配置。
            **kwargs: 工厂透传参数。
        """
        self.settings = settings
        self.overrides = kwargs

    def split_text(self, text: str, trace: Any = None, **kwargs: Any) -> list[str]:
        """把文本按空白切成若干段（保持非空）。

        Args:
            text: 待切分文本。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            非空片段列表。
        """
        self.validate_text(text)
        return self.validate_chunks(text.split())


class _BrokenSplitter(BaseSplitter):
    """构造期必定失败的切分器替身。"""

    def __init__(self, settings: Settings | None = None, **kwargs: Any) -> None:
        """始终抛 ValueError。

        Args:
            settings: 忽略。
            **kwargs: 忽略。

        Raises:
            ValueError: 总是抛出。
        """
        raise ValueError("bad splitter config")

    def split_text(self, text: str, trace: Any = None, **kwargs: Any) -> list[str]:
        """不会被执行。

        Args:
            text: 忽略。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            不会返回。

        Raises:
            NotImplementedError: 总是抛出。
        """
        raise NotImplementedError


def _settings_with_splitter(name: str) -> Settings:
    """返回把 ingestion.splitter 替换为目标值的 Settings 副本。

    Args:
        name: provider 名。

    Returns:
        新的 frozen Settings。
    """
    base = load_settings()
    ingestion = base.ingestion or IngestionSettings(
        chunk_size=1000, chunk_overlap=200, splitter="recursive", batch_size=100
    )
    return replace(base, ingestion=replace(ingestion, splitter=name))


def test_recursive_provider_is_registered_on_import() -> None:
    """验证契约：导入工厂模块即注册 recursive（不依赖包入口的额外动作）。"""
    assert "recursive" in SplitterFactory.list_providers()


def test_create_routes_to_recursive_with_settings_values() -> None:
    """验证契约：配置 recursive 时实例化 RecursiveSplitter，并读取 ingestion 参数。"""
    base = load_settings()
    settings = replace(
        base,
        ingestion=IngestionSettings(
            chunk_size=77, chunk_overlap=7, splitter="recursive", batch_size=10
        ),
    )

    splitter = SplitterFactory.create(settings)

    assert isinstance(splitter, RecursiveSplitter)
    assert splitter.chunk_size == 77
    assert splitter.chunk_overlap == 7


def test_create_with_none_settings_defaults_to_recursive() -> None:
    """验证契约：settings 为 None 时按"未配置"处理，回退到 recursive。"""
    splitter = SplitterFactory.create(None)  # type: ignore[arg-type]

    assert isinstance(splitter, RecursiveSplitter)


def test_create_is_case_insensitive() -> None:
    """验证契约：provider 名大小写/首尾空白不敏感。"""
    settings = _settings_with_splitter("  RECURSIVE  ")

    splitter = SplitterFactory.create(settings)

    assert isinstance(splitter, RecursiveSplitter)


def test_override_kwargs_are_forwarded_to_constructor() -> None:
    """验证契约：override kwargs 原样传给实现类，无需修改配置即可覆盖参数。"""
    settings = _settings_with_splitter("recursive")

    splitter = SplitterFactory.create(settings, chunk_size=33, chunk_overlap=3)

    assert splitter.chunk_size == 33
    assert splitter.chunk_overlap == 3


def test_unknown_provider_raises_runtime_error_listing_available() -> None:
    """验证契约：未知 provider 抛 RuntimeError，错误信息列出已注册项。"""
    settings = _settings_with_splitter("semantic")

    with pytest.raises(RuntimeError) as excinfo:
        SplitterFactory.create(settings)

    message = str(excinfo.value)
    assert "Unsupported splitter provider: 'semantic'" in message
    assert "recursive" in message


def test_instantiation_failure_is_wrapped_in_runtime_error() -> None:
    """验证契约：实现类构造失败（非法 chunk_size）被包成 RuntimeError 并保留 cause。"""
    settings = _settings_with_splitter("recursive")

    with pytest.raises(RuntimeError) as excinfo:
        SplitterFactory.create(settings, chunk_size=0, chunk_overlap=0)

    message = str(excinfo.value)
    assert "Failed to create splitter 'recursive'" in message
    assert "chunk_size" in message
    assert isinstance(excinfo.value.__cause__, ValueError)


def test_register_provider_routes_custom_and_cleans_up() -> None:
    """验证契约：自定义 provider 注册后可被 create 路由。"""
    SplitterFactory.register_provider("stub_split", _StubSplitter)
    try:
        settings = _settings_with_splitter("stub_split")
        splitter = SplitterFactory.create(settings, option="x")
        assert isinstance(splitter, _StubSplitter)
        assert splitter.overrides == {"option": "x"}
    finally:
        SplitterFactory._providers.pop("stub_split", None)


def test_register_provider_can_override_recursive_and_restores() -> None:
    """验证契约：同名注册覆盖旧值（测试替换实现的依赖），恢复后回到真实实现。"""
    original = SplitterFactory._providers["recursive"]
    SplitterFactory.register_provider("recursive", _StubSplitter)
    try:
        splitter = SplitterFactory.create(_settings_with_splitter("recursive"))
        assert isinstance(splitter, _StubSplitter)
    finally:
        SplitterFactory._providers["recursive"] = original

    assert isinstance(
        SplitterFactory.create(_settings_with_splitter("recursive")), RecursiveSplitter
    )


def test_register_provider_rejects_invalid_name() -> None:
    """验证契约：空/非字符串 provider 名抛 ValueError。"""
    with pytest.raises(ValueError):
        SplitterFactory.register_provider("", _StubSplitter)
    with pytest.raises(ValueError):
        SplitterFactory.register_provider(123, _StubSplitter)  # type: ignore[arg-type]


def test_register_provider_rejects_non_splitter_class() -> None:
    """验证契约：注册类不是 BaseSplitter 子类时抛 ValueError。"""
    with pytest.raises(ValueError) as excinfo:
        SplitterFactory.register_provider("bad", int)  # type: ignore[arg-type]

    assert "must inherit from BaseSplitter" in str(excinfo.value)


def test_instantiation_error_of_custom_provider_is_wrapped() -> None:
    """验证契约：自定义 provider 构造异常同样被工厂包装为 RuntimeError。"""
    SplitterFactory.register_provider("stub_broken", _BrokenSplitter)
    try:
        with pytest.raises(RuntimeError) as excinfo:
            SplitterFactory.create(_settings_with_splitter("stub_broken"))
    finally:
        SplitterFactory._providers.pop("stub_broken", None)

    assert "Failed to create splitter 'stub_broken'" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, ValueError)
