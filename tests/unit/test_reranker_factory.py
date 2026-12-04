"""Reranker 工厂单元测试：none/disabled/enabled 路由、懒加载与错误包装。

为什么需要这个文件
------------------
精排有三个后端，其中两个带重依赖（sentence-transformers / LLM）。工厂的核心契约是
**开关优先与懒注册**：``enabled=False`` 或 provider 为 none/disabled 时必须直接返回
``NoneReranker``，不能 import 任何重后端；只有真正选中 llm/cross_encoder 时才导入模块。
本文件同时验证"未注册 provider 的错误信息包含全部可用项（含尚未懒加载的）"。

设计原则：
- 用 ``model=`` / ``llm=`` 注入替身，避免真实模型下载与 API 调用。
- 关闭分支只断言返回类型与不抛错，不依赖任何环境。
- 注册与懒加载都会修改类级注册表，测试结束按需恢复。

注意事项：
- ``create(settings=None)`` 是合法调用：视为"未配置"，默认关闭精排。
- ``enabled`` / ``provider`` 是工厂消费的覆盖键，不会传给后端构造器。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.core.settings import load_settings
from src.libs.reranker.base_reranker import BaseReranker, NoneReranker
from src.libs.reranker.cross_encoder_reranker import CrossEncoderReranker
from src.libs.reranker.llm_reranker import LLMReranker
from src.libs.reranker.reranker_factory import RerankerFactory

pytestmark = pytest.mark.unit

PROMPT_PATH = Path(__file__).resolve().parents[2] / "config" / "prompts" / "rerank.txt"


class _FakeModel:
    """CrossEncoder 替身：返回固定分数。"""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        """按句对数量返回递增分数。

        Args:
            pairs: 句对列表。

        Returns:
            与句对等长的分数列表。
        """
        return [float(index) for index in range(len(pairs))]


class _FakeLLM:
    """LLM 替身：返回固定 JSON 数组。"""

    def chat(self, messages: list[Any], **kwargs: Any) -> str:
        """返回一条空数组（本文件不关心里面内容）。

        Args:
            messages: 忽略。
            **kwargs: 忽略。

        Returns:
            ``"[]"``。
        """
        return "[]"


class _StubReranker(BaseReranker):
    """可注册的最小精排替身。"""

    def __init__(self, settings: Any = None, **kwargs: Any) -> None:
        """保存覆盖参数。

        Args:
            settings: 忽略。
            **kwargs: 工厂透传参数。
        """
        self.overrides = kwargs

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """原样返回候选。

        Args:
            query: 查询。
            candidates: 候选列表。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            输入候选列表。
        """
        self.validate_query(query)
        self.validate_candidates(candidates)
        return list(candidates)


class _BoomReranker(BaseReranker):
    """构造期必定失败的精排替身。"""

    def __init__(self, settings: Any = None, **kwargs: Any) -> None:
        """始终抛 ValueError。

        Args:
            settings: 忽略。
            **kwargs: 忽略。

        Raises:
            ValueError: 总是抛出。
        """
        raise ValueError("cannot initialise backend")

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """不会被执行。

        Args:
            query: 忽略。
            candidates: 忽略。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            不会返回。

        Raises:
            NotImplementedError: 总是抛出。
        """
        raise NotImplementedError


def test_list_providers_includes_lazy_backends() -> None:
    """验证契约：可用 provider 列表包含尚未懒加载的 llm/cross_encoder。"""
    providers = RerankerFactory.list_providers()

    assert providers == sorted(providers)
    assert set(providers) >= {"none", "llm", "cross_encoder"}


def test_create_with_none_settings_returns_none_reranker() -> None:
    """验证契约：未配置时默认关闭精排，返回 NoneReranker。"""
    reranker = RerankerFactory.create(None)

    assert isinstance(reranker, NoneReranker)


@pytest.mark.parametrize("provider", ["none", "disabled", "NONE"])
def test_disabled_providers_return_none_reranker(provider: str) -> None:
    """验证契约：provider 为 none/disabled（大小写不敏感）时直接直通。"""
    reranker = RerankerFactory.create(None, provider=provider)

    assert isinstance(reranker, NoneReranker)


def test_enabled_false_overrides_even_heavy_provider() -> None:
    """验证契约：enabled=False 时不查注册表、不加载重后端，直接 NoneReranker。"""
    reranker = RerankerFactory.create(None, provider="llm", enabled=False)

    assert isinstance(reranker, NoneReranker)


def test_settings_provider_and_switch_are_respected() -> None:
    """验证契约：settings.rerank 的 enabled/provider 驱动路由。"""
    base = load_settings()
    enabled_settings = replace(
        base,
        rerank=replace(base.rerank, enabled=True, provider="none"),
    )
    disabled_settings = replace(
        base,
        rerank=replace(base.rerank, enabled=False, provider="llm"),
    )

    assert isinstance(RerankerFactory.create(enabled_settings), NoneReranker)
    assert isinstance(RerankerFactory.create(disabled_settings), NoneReranker)


def test_unknown_provider_raises_value_error_with_all_available_names() -> None:
    """验证契约：未知 provider 抛 ValueError，错误信息含懒加载 provider。"""
    with pytest.raises(ValueError) as excinfo:
        RerankerFactory.create(None, provider="bogus")

    message = str(excinfo.value)
    assert "Unknown reranker provider: 'bogus'" in message
    assert "none" in message
    assert "llm" in message
    assert "cross_encoder" in message


def test_cross_encoder_provider_lazy_loads_and_accepts_injected_model() -> None:
    """验证契约：选中 cross_encoder 时才懒注册，且注入 model 后不加载真实权重。"""
    fake_model = _FakeModel()

    reranker = RerankerFactory.create(
        None, provider="cross_encoder", model=fake_model, timeout=3.0
    )

    assert isinstance(reranker, CrossEncoderReranker)
    assert reranker.model is fake_model
    assert reranker.timeout == 3.0
    assert "cross_encoder" in RerankerFactory._PROVIDERS


def test_llm_provider_accepts_injected_llm_and_prompt_path() -> None:
    """验证契约：选中 llm 时构造 LLMReranker，注入的 llm 与提示词路径生效。"""
    fake_llm = _FakeLLM()

    reranker = RerankerFactory.create(
        None,
        provider="llm",
        llm=fake_llm,
        prompt_path=str(PROMPT_PATH),
    )

    assert isinstance(reranker, LLMReranker)
    assert reranker.llm is fake_llm
    assert reranker.prompt_path == PROMPT_PATH


def test_register_provider_routes_custom_backend_and_cleans_up() -> None:
    """验证契约：自定义 provider 注册后可被 create 路由。"""
    RerankerFactory.register_provider("stub_rerank", _StubReranker)
    try:
        reranker = RerankerFactory.create(None, provider="stub_rerank", extra=1)
        assert isinstance(reranker, _StubReranker)
        assert reranker.overrides == {"extra": 1}
    finally:
        RerankerFactory._PROVIDERS.pop("stub_rerank", None)


def test_register_provider_rejects_invalid_input() -> None:
    """验证契约：空名字与非类对象在注册期被拒绝。"""
    with pytest.raises(ValueError):
        RerankerFactory.register_provider("  ", _StubReranker)
    with pytest.raises(ValueError):
        RerankerFactory.register_provider("bad", object())  # type: ignore[arg-type]


def test_initialisation_failure_is_wrapped_in_runtime_error() -> None:
    """验证契约：后端构造异常被包成 RuntimeError，原始异常挂在 __cause__。"""
    RerankerFactory.register_provider("stub_boom", _BoomReranker)
    try:
        with pytest.raises(RuntimeError) as excinfo:
            RerankerFactory.create(None, provider="stub_boom")
    finally:
        RerankerFactory._PROVIDERS.pop("stub_boom", None)

    message = str(excinfo.value)
    assert "Failed to initialize reranker provider 'stub_boom'" in message
    assert "cannot initialise backend" in message
    assert isinstance(excinfo.value.__cause__, ValueError)
