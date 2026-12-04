"""Embedding 工厂单元测试：路由、注册表与错误语义。

为什么需要这个文件
------------------
``EmbeddingFactory`` 决定 DenseEncoder / DenseRetriever 使用哪家 embedding。它的
provider 路由一旦写错，最坏情况是"索引与查询用了不同维度/不同模型"——Chroma 不会报错，
召回质量却静默崩塌。因此这里把工厂契约逐条固定：三个内置 provider 可路由、未知 provider
可操作报错、构造异常统一包装、注册表可扩展且不缓存实例。

设计原则：
- 全部用例只改 Settings 副本，显式传 Key/端点，不读真实密钥、不发请求。
- 注册临时 provider 的用例必须在 ``finally`` 中清理进程级注册表。
- 断言工厂行为而非实现细节；只有清理时才触碰模块级私有字典。

注意事项：
- ``embedding.dimensions`` 在配置里必填，工厂把 Settings 原样交给 Provider，
  因此 OpenAI/Azure/Ollama 实例都能读到维度。
- 工厂不检查任何 enabled 开关：embedding 是检索硬依赖，没有禁用语义。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.core.settings import Settings, load_settings
from src.libs.embedding import EmbeddingFactory, embedding_factory
from src.libs.embedding.azure_embedding import AzureEmbedding
from src.libs.embedding.base_embedding import BaseEmbedding
from src.libs.embedding.ollama_embedding import OllamaEmbedding
from src.libs.embedding.openai_embedding import OpenAIEmbedding

pytestmark = pytest.mark.unit


def _with_embedding_provider(settings: Settings, provider: str) -> Settings:
    """返回把 ``embedding.provider`` 替换为目标值的 Settings 副本。

    Args:
        settings: 从仓库配置加载的 Settings。
        provider: 目标 provider（可为空串以验证错误分支）。

    Returns:
        新的 frozen Settings。
    """
    return replace(settings, embedding=replace(settings.embedding, provider=provider))


class _StubEmbedding(BaseEmbedding):
    """可注册的最小 embedding 替身，用于验证路由。"""

    def __init__(self, settings: Settings | None = None, **kwargs: Any) -> None:
        """保存基类状态与覆盖参数。

        Args:
            settings: 可选配置。
            **kwargs: 工厂透传的覆盖项。
        """
        super().__init__(settings=settings, **kwargs)
        self.overrides = kwargs

    def embed(
        self, texts: list[str], trace: Any = None, **kwargs: Any
    ) -> list[list[float]]:
        """把每条文本编码成长度 1 的向量。

        Args:
            texts: 文本列表。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            与输入等长的 ``[[float(len(text))]]``。
        """
        self.validate_texts(texts)
        return [[float(len(text))] for text in texts]

    def get_dimension(self) -> int:
        """返回本替身的固定维度。

        Returns:
            1。
        """
        return 1


class _BoomEmbedding(BaseEmbedding):
    """构造期必定失败的替身，用于验证异常包装。"""

    def __init__(self, settings: Settings | None = None, **kwargs: Any) -> None:
        """始终抛 ValueError，模拟"缺 Key"。

        Args:
            settings: 忽略。
            **kwargs: 忽略。

        Raises:
            ValueError: 总是抛出。
        """
        raise ValueError("missing embedding key")

    def embed(
        self, texts: list[str], trace: Any = None, **kwargs: Any
    ) -> list[list[float]]:
        """不会被执行。

        Args:
            texts: 忽略。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            不会返回。

        Raises:
            NotImplementedError: 总是抛出。
        """
        raise NotImplementedError


def test_list_providers_contains_three_builtin_backends() -> None:
    """验证契约：包导入后 openai/azure/ollama 已注册且排序稳定。"""
    providers = EmbeddingFactory.list_providers()

    assert providers == sorted(providers)
    for expected in ("openai", "azure", "ollama"):
        assert expected in providers


def test_create_routes_to_openai_and_forwards_overrides() -> None:
    """验证契约：provider=openai 时实例化 OpenAIEmbedding，并透传 Key/模型覆盖。"""
    settings = _with_embedding_provider(load_settings(), "openai")

    embedding = EmbeddingFactory.create(
        settings, api_key="unit-key", model="text-embedding-3-small"
    )

    assert isinstance(embedding, OpenAIEmbedding)
    assert embedding.api_key == "unit-key"
    assert embedding.model == "text-embedding-3-small"


def test_create_routes_to_azure_with_endpoint_and_deployment() -> None:
    """验证契约：provider=azure 时用显式端点与 deployment 构造 AzureEmbedding。"""
    settings = _with_embedding_provider(load_settings(), "azure")

    embedding = EmbeddingFactory.create(
        settings,
        api_key="azure-key",
        base_url="https://demo.openai.azure.com",
        deployment_name="my-embedding",
    )

    assert isinstance(embedding, AzureEmbedding)
    assert embedding.azure_endpoint == "https://demo.openai.azure.com"
    assert embedding.deployment_name == "my-embedding"


def test_create_routes_to_ollama_without_any_key() -> None:
    """验证契约：provider=ollama 在无密钥环境也能构造（本地优先）。"""
    settings = _with_embedding_provider(load_settings(), "ollama")

    embedding = EmbeddingFactory.create(settings, model="nomic-embed-text")

    assert isinstance(embedding, OllamaEmbedding)
    assert embedding.model == "nomic-embed-text"
    assert embedding.get_dimension() == settings.embedding.dimensions


def test_create_normalizes_provider_case_and_whitespace() -> None:
    """验证契约：provider 名统一小写去空白后查表。"""
    settings = _with_embedding_provider(load_settings(), "  Ollama  ")

    embedding = EmbeddingFactory.create(settings)

    assert isinstance(embedding, OllamaEmbedding)


def test_create_unknown_provider_raises_value_error_listing_names() -> None:
    """验证契约：未知 provider 抛 ValueError，错误带可用列表与配置字段。"""
    settings = _with_embedding_provider(load_settings(), "voyage")

    with pytest.raises(ValueError) as excinfo:
        EmbeddingFactory.create(settings)

    message = str(excinfo.value)
    assert "Unknown embedding provider 'voyage'" in message
    assert "Registered providers" in message
    assert "embedding.provider" in message
    assert "openai" in message and "ollama" in message


def test_create_with_none_settings_raises_value_error() -> None:
    """验证契约：settings 为 None 时直接 ValueError。"""
    with pytest.raises(ValueError) as excinfo:
        EmbeddingFactory.create(None)  # type: ignore[arg-type]

    assert "settings is required" in str(excinfo.value)


def test_create_with_empty_provider_points_to_yaml_field() -> None:
    """验证契约：provider 为空时错误信息指明 ``embedding.provider``。"""
    settings = _with_embedding_provider(load_settings(), "")

    with pytest.raises(ValueError) as excinfo:
        EmbeddingFactory.create(settings)

    message = str(excinfo.value)
    assert "No embedding provider configured" in message
    assert "embedding.provider" in message


def test_create_wraps_initialisation_error_in_runtime_error() -> None:
    """验证契约：Provider 构造失败被包成 RuntimeError，原始异常挂在 __cause__。"""
    EmbeddingFactory.register_provider("stub_boom", _BoomEmbedding)
    try:
        settings = _with_embedding_provider(load_settings(), "stub_boom")
        with pytest.raises(RuntimeError) as excinfo:
            EmbeddingFactory.create(settings)
    finally:
        embedding_factory._PROVIDERS.pop("stub_boom", None)

    message = str(excinfo.value)
    assert "Failed to initialize embedding provider 'stub_boom'" in message
    assert "missing embedding key" in message
    assert isinstance(excinfo.value.__cause__, ValueError)


def test_create_does_not_cache_instances() -> None:
    """验证契约：每次 create 都返回新实例，避免配置切换后复用旧客户端。"""
    settings = _with_embedding_provider(load_settings(), "ollama")

    assert EmbeddingFactory.create(settings) is not EmbeddingFactory.create(settings)


def test_register_provider_allows_override_and_cleans_up() -> None:
    """验证契约：同名注册覆盖旧值，键统一小写；自定义实现可被路由。"""
    EmbeddingFactory.register_provider("  STUB_EMBED  ", _StubEmbedding)
    try:
        assert embedding_factory._PROVIDERS["stub_embed"] is _StubEmbedding
        settings = _with_embedding_provider(load_settings(), "stub_embed")
        embedding = EmbeddingFactory.create(settings, api_key="x")
        assert isinstance(embedding, _StubEmbedding)
        assert embedding.overrides == {"api_key": "x"}
    finally:
        embedding_factory._PROVIDERS.pop("stub_embed", None)


def test_register_provider_rejects_non_base_embedding_class() -> None:
    """验证契约：注册非 BaseEmbedding 子类抛 TypeError。"""
    with pytest.raises(TypeError) as excinfo:
        EmbeddingFactory.register_provider("bad", int)  # type: ignore[arg-type]

    assert "BaseEmbedding subclass" in str(excinfo.value)


def test_register_provider_rejects_empty_name() -> None:
    """验证契约：provider 名为空时抛 ValueError。"""
    with pytest.raises(ValueError) as excinfo:
        EmbeddingFactory.register_provider("  ", _StubEmbedding)

    assert "non-empty" in str(excinfo.value)
