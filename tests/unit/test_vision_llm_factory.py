"""Vision LLM 工厂单元测试：provider 回退链、注册表与错误包装。

为什么需要这个文件
------------------
视觉工厂与文本工厂共用 ``LLMFactory``，但有两处**独有**语义：provider 允许从
``vision_llm.provider`` 回退到 ``llm.provider``；且工厂刻意不检查 ``vision_llm.enabled``
（开关由 ImageCaptioner 消费）。这两点一旦被改错，最典型的后果是"配置里关掉了图片打标，
但工厂却拒绝构造"或"视觉请求被路由到根本没有视觉实现的 ollama"。

设计原则：
- 只验证工厂契约，不触碰具体 Provider 的网络逻辑（那属于各自的 smoke 测试）。
- 所有实例构造都使用显式 ``api_key`` / ``base_url`` / ``deployment_name`` 覆盖，
  因此不需要任何真实密钥；失败分支则用 monkeypatch 清空环境变量保证确定性。
- 注册表修改一律在 ``finally`` 清理。

注意事项：
- ``load_settings()`` 的 ``vision_llm`` 段存在且 provider 为 deepseek；
  需要不同取值时用 ``dataclasses.replace`` 生成副本。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.core.settings import Settings, load_settings
from src.libs.llm import LLMFactory, llm_factory
from src.libs.llm.azure_vision_llm import AzureVisionLLM
from src.libs.llm.base_llm import ChatResponse
from src.libs.llm.base_vision_llm import BaseVisionLLM, ImageInput
from src.libs.llm.deepseek_vision_llm import DeepSeekVisionLLM

pytestmark = pytest.mark.unit


def _with_vision_provider(settings: Settings, provider: str) -> Settings:
    """返回把 ``vision_llm.provider`` 替换为目标值的 Settings 副本。

    Args:
        settings: 从仓库配置加载的 Settings。
        provider: 目标 provider（允许空串以触发回退链）。

    Returns:
        新的 frozen Settings。
    """
    assert settings.vision_llm is not None
    return replace(
        settings, vision_llm=replace(settings.vision_llm, provider=provider)
    )


def _clear_vision_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """清空视觉 Provider 可能读取的全部环境变量，保证失败分支可复现。

    Args:
        monkeypatch: pytest 的 monkeypatch fixture。
    """
    for name in (
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


class _StubVisionLLM(BaseVisionLLM):
    """可注册的最小视觉 LLM 替身，仅用于验证路由。"""

    def chat_with_image(
        self,
        text: str,
        image: ImageInput,
        messages: list[Any] | None = None,
        trace: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """返回固定图片描述（不访问网络）。

        Args:
            text: 指令文本；走基类校验。
            image: 图片输入；走基类校验。
            messages: 忽略。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            固定 ``ChatResponse``。
        """
        self.validate_text(text)
        self.validate_image(image)
        return ChatResponse(content="stub image", model="stub-vision")


def test_list_vision_providers_contains_three_builtin_backends() -> None:
    """验证契约：视觉注册表恰有三个内置实现，且列表有序。"""
    providers = LLMFactory.list_vision_providers()

    assert providers == sorted(providers)
    assert set(providers) >= {"azure", "deepseek", "openai"}


def test_create_vision_llm_routes_to_azure_provider() -> None:
    """验证契约：vision_llm.provider 命中注册表时路由到对应实现。"""
    settings = _with_vision_provider(load_settings(), "azure")

    vision = LLMFactory.create_vision_llm(
        settings,
        api_key="vision-key",
        base_url="https://demo.openai.azure.com",
        deployment_name="gpt-4o-vision",
    )

    assert isinstance(vision, AzureVisionLLM)
    assert vision.deployment_name == "gpt-4o-vision"
    assert vision.api_key == "vision-key"


def test_create_vision_llm_falls_back_to_llm_provider() -> None:
    """验证契约：vision_llm.provider 为空时回退 settings.llm.provider。"""
    settings = _with_vision_provider(load_settings(), "")
    settings = replace(settings, llm=replace(settings.llm, provider="deepseek"))

    vision = LLMFactory.create_vision_llm(settings, api_key="deepseek-key")

    assert isinstance(vision, DeepSeekVisionLLM)


def test_create_vision_llm_falls_back_when_vision_section_is_absent() -> None:
    """验证契约：整段 vision_llm 缺省（None）时仍按 llm.provider 构造。"""
    settings = load_settings()
    settings = replace(
        settings,
        vision_llm=None,
        llm=replace(settings.llm, provider="openai"),
    )

    vision = LLMFactory.create_vision_llm(
        settings, api_key="openai-key", model="gpt-4o"
    )

    assert vision.__class__.__name__ == "OpenAIVisionLLM"
    assert vision.model == "gpt-4o"


def test_create_vision_llm_without_any_provider_raises_value_error() -> None:
    """验证契约：两处 provider 都为空时抛 ValueError，并指出两个可配置字段。"""
    settings = _with_vision_provider(load_settings(), "")
    settings = replace(settings, llm=replace(settings.llm, provider=""))

    with pytest.raises(ValueError) as excinfo:
        LLMFactory.create_vision_llm(settings)

    message = str(excinfo.value)
    assert "No vision LLM provider configured" in message
    assert "vision_llm.provider" in message
    assert "llm.provider" in message


def test_create_vision_llm_unknown_provider_lists_registered_names() -> None:
    """验证契约：未知视觉 provider 抛 ValueError，并列出视觉注册表（而不是文本注册表）。"""
    settings = _with_vision_provider(load_settings(), "ollama")

    with pytest.raises(ValueError) as excinfo:
        LLMFactory.create_vision_llm(settings)

    message = str(excinfo.value)
    assert "Unknown vision LLM provider 'ollama'" in message
    assert "Registered vision providers" in message
    assert "azure" in message and "openai" in message


def test_create_vision_llm_wraps_initialisation_error_in_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：Provider 构造失败（缺 Key/端点）被包成 RuntimeError，cause 保留 ValueError。"""
    _clear_vision_env(monkeypatch)
    settings = _with_vision_provider(load_settings(), "azure")
    # 清空 yaml 占位 Key，确保失败原因是"缺配置"而不是环境变量兜底。
    settings = replace(
        settings,
        llm=replace(settings.llm, api_key="", azure_endpoint=None),
        vision_llm=replace(settings.vision_llm, api_key="", azure_endpoint=None),  # type: ignore[arg-type]
    )

    with pytest.raises(RuntimeError) as excinfo:
        LLMFactory.create_vision_llm(settings)

    assert "Failed to initialize vision LLM provider 'azure'" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, ValueError)


def test_factory_does_not_check_vision_enabled_switch() -> None:
    """验证契约：vision_llm.enabled=False 时工厂仍能造出实例（开关由消费方决定）。"""
    settings = _with_vision_provider(load_settings(), "azure")
    assert settings.vision_llm is not None
    settings = replace(
        settings, vision_llm=replace(settings.vision_llm, enabled=False)
    )

    vision = LLMFactory.create_vision_llm(
        settings,
        api_key="vision-key",
        base_url="https://demo.openai.azure.com",
        deployment_name="gpt-4o-vision",
    )

    assert isinstance(vision, AzureVisionLLM)


def test_create_vision_llm_with_none_settings_raises_value_error() -> None:
    """验证契约：settings 为 None 时直接 ValueError。"""
    with pytest.raises(ValueError) as excinfo:
        LLMFactory.create_vision_llm(None)  # type: ignore[arg-type]

    assert "settings is required" in str(excinfo.value)


def test_register_vision_provider_routes_custom_class_and_can_be_cleaned_up() -> None:
    """验证契约：register_vision_provider 让自定义实现可被 create_vision_llm 路由。"""
    LLMFactory.register_vision_provider("stub_vision", _StubVisionLLM)
    try:
        settings = _with_vision_provider(load_settings(), "stub_vision")
        vision = LLMFactory.create_vision_llm(settings, api_key="ignored")
        assert isinstance(vision, _StubVisionLLM)
    finally:
        llm_factory._VISION_PROVIDERS.pop("stub_vision", None)


def test_register_vision_provider_rejects_text_llm_class() -> None:
    """验证契约：把文本 LLM 类注册进视觉表会被 TypeError 拒绝。"""
    from src.libs.llm.base_llm import BaseLLM

    with pytest.raises(TypeError) as excinfo:
        LLMFactory.register_vision_provider("bad", BaseLLM)  # type: ignore[arg-type]

    assert "BaseVisionLLM subclass" in str(excinfo.value)


def test_register_vision_provider_rejects_empty_name() -> None:
    """验证契约：视觉 provider 名为空时抛 ValueError。"""
    with pytest.raises(ValueError) as excinfo:
        LLMFactory.register_vision_provider("  ", _StubVisionLLM)

    assert "non-empty" in str(excinfo.value)
