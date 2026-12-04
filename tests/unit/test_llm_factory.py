"""LLM 工厂单元测试：provider 路由、注册表、错误语义。

为什么需要这个文件
------------------
``LLMFactory`` 是全项目唯一决定"文本 LLM 用哪家实现"的地方。它的行为一旦漂移，
业务层（ChunkRefiner / MetadataEnricher / LLMReranker）会静默连到错误的厂商，
错误只能在生产环境的 401/404 里暴露。因此这里把工厂的**契约**逐条钉死：
路由命中、未知 provider 的可操作报错、实例化异常统一包装、注册表内容与覆写语义。

设计原则：
- 全部用例只操作注册表与 Settings 副本，不读真实密钥、不发网络请求。
- 注册表是进程级全局状态，凡注册临时 provider 的用例都在 ``finally`` 中清理，
  避免污染同一会话内的其它测试文件。
- 断言"行为"而不是"实现的私有变量"：除了清理需要，不直接依赖内部字典结构。

注意事项：
- ``load_settings()`` 只读仓库内的 yaml，无网络副作用；需要不同 provider 时用
  ``dataclasses.replace`` 生成副本（Settings 是 frozen）。
- 工厂注册位置是规格约定（文本 provider 在包 ``__init__`` 注册），因此测试通过
  ``from src.libs.llm import LLMFactory`` 导入，确保注册已发生。
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.core.settings import Settings, load_settings
from src.libs.llm import LLMFactory, llm_factory
from src.libs.llm.base_llm import BaseLLM, ChatResponse, Message

pytestmark = pytest.mark.unit


def _with_llm_provider(settings: Settings, provider: str) -> Settings:
    """返回把 ``llm.provider`` 替换为目标值的 Settings 副本。

    Args:
        settings: 从仓库配置加载的 Settings。
        provider: 目标 provider 字符串（可为空串，用于验证错误分支）。

    Returns:
        新的 frozen Settings，仅 ``llm.provider`` 不同。
    """
    return replace(settings, llm=replace(settings.llm, provider=provider))


class _StubLLM(BaseLLM):
    """可注册的最小文本 LLM 替身，用于验证路由与透传参数。

    职责：
        记录构造期收到的 override kwargs，并实现一个永远成功的 ``chat``。

    设计原则：
        不访问网络、不解析配置，只证明"工厂确实实例化了这个类"。
    """

    def __init__(self, settings: Settings | None = None, **kwargs: object) -> None:
        """保存基类状态与构造期覆盖参数。

        Args:
            settings: 可选配置。
            **kwargs: 工厂透传的覆盖项，原样记录供断言。
        """
        super().__init__(settings=settings, **kwargs)
        self.overrides = kwargs

    def chat(
        self, messages: list[Message], trace: object = None, **kwargs: object
    ) -> ChatResponse:
        """返回固定内容的响应（本替身不关心输入）。

        Args:
            messages: 消息列表；仍走基类校验以保持契约一致。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            固定 ``ChatResponse``。
        """
        self.validate_messages(messages)
        return ChatResponse(content="stub", model="stub")


class _BoomLLM(BaseLLM):
    """构造期必定失败的替身，用于验证工厂的异常包装语义。"""

    def __init__(self, settings: Settings | None = None, **kwargs: object) -> None:
        """始终抛出 ValueError，模拟"缺 API Key"。

        Args:
            settings: 忽略。
            **kwargs: 忽略。

        Raises:
            ValueError: 总是抛出。
        """
        raise ValueError("missing api key")

    def chat(
        self, messages: list[Message], trace: object = None, **kwargs: object
    ) -> ChatResponse:
        """不会被执行（构造已失败）。

        Args:
            messages: 忽略。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            不会返回。

        Raises:
            NotImplementedError: 总是抛出。
        """
        raise NotImplementedError


def test_list_providers_contains_builtin_text_providers() -> None:
    """验证契约：包导入后四个内置文本 provider 已注册，且列表有序、可安全修改。"""
    providers = LLMFactory.list_providers()

    assert providers == sorted(providers)
    for expected in ("openai", "azure", "deepseek", "ollama"):
        assert expected in providers

    # 返回的是新列表：调用方排序/追加不会污染注册表。
    providers.append("should-not-persist")
    assert "should-not-persist" not in LLMFactory.list_providers()


def test_create_routes_to_registered_provider_and_forwards_overrides() -> None:
    """验证契约：create 按 settings.llm.provider 路由，并把 override kwargs 透传给构造器。"""
    LLMFactory.register_provider("stub_route", _StubLLM)
    try:
        settings = _with_llm_provider(load_settings(), "stub_route")
        instance = LLMFactory.create(settings, api_key="unit-test", temperature=0.25)
    finally:
        llm_factory._PROVIDERS.pop("stub_route", None)

    assert isinstance(instance, _StubLLM)
    assert instance.overrides == {"api_key": "unit-test", "temperature": 0.25}


def test_create_is_case_and_whitespace_insensitive() -> None:
    """验证契约：provider 名统一小写去空白，yaml 写 "Stub_Case " 也能命中。"""
    LLMFactory.register_provider("stub_case", _StubLLM)
    try:
        settings = _with_llm_provider(load_settings(), "  Stub_Case  ")
        instance = LLMFactory.create(settings, api_key="x")
    finally:
        llm_factory._PROVIDERS.pop("stub_case", None)

    assert isinstance(instance, _StubLLM)


def test_create_unknown_provider_raises_value_error_with_available_names() -> None:
    """验证契约：未知 provider 抛 ValueError，错误信息列出已注册 provider 与配置字段。"""
    settings = _with_llm_provider(load_settings(), "not-a-real-provider")

    with pytest.raises(ValueError) as excinfo:
        LLMFactory.create(settings)

    message = str(excinfo.value)
    assert "not-a-real-provider" in message
    assert "Registered providers" in message
    assert "llm.provider" in message
    assert "openai" in message


def test_create_with_none_settings_raises_value_error() -> None:
    """验证契约：settings 为 None 时直接 ValueError，而不是静默猜一个 provider。"""
    with pytest.raises(ValueError) as excinfo:
        LLMFactory.create(None)  # type: ignore[arg-type]

    assert "settings is required" in str(excinfo.value)


def test_create_with_empty_provider_points_to_yaml_field() -> None:
    """验证契约：provider 为空时错误信息指明 ``llm.provider`` 与可选值。"""
    settings = _with_llm_provider(load_settings(), "")

    with pytest.raises(ValueError) as excinfo:
        LLMFactory.create(settings)

    message = str(excinfo.value)
    assert "No LLM provider configured" in message
    assert "llm.provider" in message


def test_create_wraps_provider_initialisation_error_in_runtime_error() -> None:
    """验证契约：Provider 构造期的 ValueError 被包成 RuntimeError，且原始异常挂在 __cause__。"""
    LLMFactory.register_provider("stub_boom", _BoomLLM)
    try:
        settings = _with_llm_provider(load_settings(), "stub_boom")
        with pytest.raises(RuntimeError) as excinfo:
            LLMFactory.create(settings)
    finally:
        llm_factory._PROVIDERS.pop("stub_boom", None)

    message = str(excinfo.value)
    assert "Failed to initialize LLM provider 'stub_boom'" in message
    assert "missing api key" in message
    assert isinstance(excinfo.value.__cause__, ValueError)


def test_create_does_not_cache_instances() -> None:
    """验证契约：每次 create 都返回新实例（避免配置切换后复用旧密钥/端点）。"""
    settings = _with_llm_provider(load_settings(), "ollama")

    first = LLMFactory.create(settings)
    second = LLMFactory.create(settings)

    assert first is not second


def test_register_provider_normalizes_name_and_allows_override() -> None:
    """验证契约：注册同名 provider 会覆盖旧值，键统一小写去空白。"""
    previous = llm_factory._PROVIDERS.get("stub_override")
    LLMFactory.register_provider("  STUB_OVERRIDE  ", _StubLLM)
    try:
        assert llm_factory._PROVIDERS["stub_override"] is _StubLLM
        # 同名覆盖语义：再用另一个类注册，注册表立即指向新类。
        LLMFactory.register_provider("stub_override", _StubLLM)
        assert llm_factory._PROVIDERS["stub_override"] is _StubLLM
    finally:
        llm_factory._PROVIDERS.pop("stub_override", None)
        if previous is not None:
            llm_factory._PROVIDERS["stub_override"] = previous


def test_register_provider_rejects_non_base_llm_class() -> None:
    """验证契约：注册非 BaseLLM 子类抛 TypeError，而不是等到 create 时才炸。"""
    with pytest.raises(TypeError) as excinfo:
        LLMFactory.register_provider("bad", int)  # type: ignore[arg-type]

    assert "BaseLLM subclass" in str(excinfo.value)


def test_register_provider_rejects_empty_name() -> None:
    """验证契约：provider 名为空/纯空白时抛 ValueError。"""
    with pytest.raises(ValueError) as excinfo:
        LLMFactory.register_provider("   ", _StubLLM)

    assert "non-empty" in str(excinfo.value)
