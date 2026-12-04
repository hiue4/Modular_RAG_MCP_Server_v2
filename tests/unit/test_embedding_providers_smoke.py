"""Embedding Provider 冒烟测试：请求参数、维度查询与响应契约。

为什么需要这个文件
------------------
embedding 的两个硬约束——"``dimensions`` 只对 text-embedding-3 系附加"与
"返回向量数量/顺序必须与输入严格一致"——一旦被破坏，结果是 Chroma 维度不匹配或
chunk 与向量错位，都是极难定位的静默数据损坏。本文件用假 SDK 客户端（注入 ``_client``）
逐条验证这些不变量，同时覆盖 openai / azure 两条解析链。

设计原则：
- **不依赖 openai SDK**：直接给实例注入带 ``embeddings.create`` 的假客户端，
  既拦截网络又绕开 Key 校验之外的 SDK 行为。
- **维度来源可解释**：配置维度优先于模型表；Azure 用 deployment 名做最长优先子串匹配。
- **只测公开行为**：除注入 ``_client``（已文档化的延迟构造点）外不碰实现私有逻辑。

注意事项：
- 假响应对象的 ``data`` 元素需要 ``index`` 与 ``embedding`` 两个属性。
- ``embed`` 会强制长度不变量，测试用"少返回一条"验证它会抛 RuntimeError 而不是截断。
"""

from __future__ import annotations

import pytest

from src.libs.embedding.azure_embedding import AzureEmbedding
from src.libs.embedding.openai_embedding import OpenAIEmbedding

pytestmark = pytest.mark.unit


class _FakeEmbeddingItem:
    """单条 embedding 结果的替身（对应 SDK 的 ``data[i]``）。"""

    def __init__(self, embedding: list[float], index: int) -> None:
        """保存向量与索引。

        Args:
            embedding: 向量值。
            index: SDK 回报的输入序号。
        """
        self.embedding = embedding
        self.index = index


class _FakeEmbeddingResponse:
    """embedding 响应替身，只暴露 ``data``。"""

    def __init__(self, data: list[_FakeEmbeddingItem]) -> None:
        """保存 data 列表。

        Args:
            data: 结果条目列表。
        """
        self.data = data


class _FakeEmbeddingsAPI:
    """``client.embeddings`` 替身，记录 create 调用参数。"""

    def __init__(self, response: _FakeEmbeddingResponse | Exception) -> None:
        """保存要返回的响应或异常。

        Args:
            response: 正常响应或要在 create 时抛出的异常。
        """
        self.response = response
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> _FakeEmbeddingResponse:
        """记录参数并返回预设响应。

        Args:
            **kwargs: SDK 请求参数。

        Returns:
            预设响应。

        Raises:
            Exception: ``response`` 本身是异常实例时原样抛出。
        """
        self.calls.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class _FakeClient:
    """最小 openai 客户端替身，只提供 ``embeddings`` 资源。"""

    def __init__(self, response: _FakeEmbeddingResponse | Exception) -> None:
        """构造 embeddings 资源。

        Args:
            response: 正常响应或异常。
        """
        self.embeddings = _FakeEmbeddingsAPI(response)


def _items(*vectors: list[float]) -> list[_FakeEmbeddingItem]:
    """按输入顺序构造假 data 列表。

    Args:
        *vectors: 每条向量。

    Returns:
        ``index`` 从 0 递增的条目列表。
    """
    return [_FakeEmbeddingItem(list(vector), index) for index, vector in enumerate(vectors)]


def test_openai_attaches_dimensions_only_for_embedding_3_models() -> None:
    """验证契约：dimensions 仅对 text-embedding-3* 附加，ada/第三方模型不附加。"""
    fake = _FakeClient(_FakeEmbeddingResponse(_items([0.1, 0.2])))
    llm = OpenAIEmbedding(
        api_key="k", model="text-embedding-3-small", dimensions=1536
    )
    llm._client = fake

    llm.embed(["hello"])

    assert fake.embeddings.calls[0]["dimensions"] == 1536
    assert fake.embeddings.calls[0]["model"] == "text-embedding-3-small"
    assert fake.embeddings.calls[0]["input"] == ["hello"]


@pytest.mark.parametrize("model", ["text-embedding-ada-002", "BAAI/bge-m3"])
def test_openai_omits_dimensions_for_unsupported_models(model: str) -> None:
    """验证契约：不支持 dimensions 的模型即使配置了维度也不能附加该参数。"""
    fake = _FakeClient(_FakeEmbeddingResponse(_items([0.1])))
    llm = OpenAIEmbedding(api_key="k", model=model, dimensions=1024)
    llm._client = fake

    llm.embed(["hello"])

    assert "dimensions" not in fake.embeddings.calls[0]


def test_openai_orders_vectors_by_index() -> None:
    """验证契约：按 SDK 的 index 排序，而不是按 data 返回顺序。"""
    fake = _FakeClient(
        _FakeEmbeddingResponse(
            [
                _FakeEmbeddingItem([2.0], index=1),
                _FakeEmbeddingItem([1.0], index=0),
            ]
        )
    )
    llm = OpenAIEmbedding(api_key="k", model="text-embedding-3-small")
    llm._client = fake

    vectors = llm.embed(["first", "second"])

    assert vectors == [[1.0], [2.0]]


def test_openai_rejects_vector_count_mismatch() -> None:
    """验证契约：返回条数与输入不一致时抛 RuntimeError（禁止截断/错位）。"""
    fake = _FakeClient(_FakeEmbeddingResponse(_items([0.1])))
    llm = OpenAIEmbedding(api_key="k", model="text-embedding-3-small")
    llm._client = fake

    with pytest.raises(RuntimeError) as excinfo:
        llm.embed(["a", "b"])

    assert "expected the same count" in str(excinfo.value)


def test_openai_wraps_sdk_failure_in_runtime_error() -> None:
    """验证契约：SDK 异常统一包成 RuntimeError（调用方只需处理一种失败语义）。"""
    fake = _FakeClient(RuntimeError("quota exceeded"))
    llm = OpenAIEmbedding(api_key="k", model="text-embedding-3-small")
    llm._client = fake

    with pytest.raises(RuntimeError) as excinfo:
        llm.embed(["a"])

    assert "OpenAI embedding request failed" in str(excinfo.value)
    assert "quota exceeded" in str(excinfo.value)


def test_openai_validates_texts_before_touching_client() -> None:
    """验证契约：空/非法文本在请求前抛 ValueError，客户端零调用。"""
    fake = _FakeClient(_FakeEmbeddingResponse(_items([0.1])))
    llm = OpenAIEmbedding(api_key="k")
    llm._client = fake

    with pytest.raises(ValueError):
        llm.embed([])
    with pytest.raises(ValueError):
        llm.embed(["  "])

    assert fake.embeddings.calls == []


def test_openai_get_dimension_prefers_configured_value() -> None:
    """验证契约：显式/配置维度是权威来源，优先于内置模型表。"""
    configured = OpenAIEmbedding(
        api_key="k", model="text-embedding-3-small", dimensions=999
    )
    from_table = OpenAIEmbedding(api_key="k", model="text-embedding-3-large")
    unknown = OpenAIEmbedding(api_key="k", model="BAAI/bge-m3")

    assert configured.get_dimension() == 999
    assert from_table.get_dimension() == 3072
    assert unknown.get_dimension() is None


def test_azure_uses_deployment_as_model_and_attaches_dimensions() -> None:
    """验证契约：Azure 的 model 参数是 deployment 名；含 text-embedding-3 时附加 dimensions。"""
    fake = _FakeClient(_FakeEmbeddingResponse(_items([0.5, 0.6])))
    llm = AzureEmbedding(
        api_key="k",
        base_url="https://demo.openai.azure.com",
        deployment_name="my-text-embedding-3-large-prod",
        dimensions=3072,
    )
    llm._client = fake

    llm.embed(["hello"])

    call = fake.embeddings.calls[0]
    assert call["model"] == "my-text-embedding-3-large-prod"
    assert call["dimensions"] == 3072


def test_azure_omits_dimensions_for_ada_deployment() -> None:
    """验证契约：ada 系 deployment 不接受 dimensions 参数。"""
    fake = _FakeClient(_FakeEmbeddingResponse(_items([0.1])))
    llm = AzureEmbedding(
        api_key="k",
        base_url="https://demo.openai.azure.com",
        deployment_name="my-ada-002-prod",
        dimensions=1536,
    )
    llm._client = fake

    llm.embed(["hello"])

    assert "dimensions" not in fake.embeddings.calls[0]


def test_azure_get_dimension_uses_longest_substring_match() -> None:
    """验证契约：deployment 名按最长优先子串匹配维度，未知时回退配置维度。"""
    large = AzureEmbedding(
        api_key="k",
        base_url="https://x",
        deployment_name="prod-text-embedding-3-large-v2",
    )
    ada = AzureEmbedding(
        api_key="k",
        base_url="https://x",
        deployment_name="prod-text-embedding-ada-002-v2",
    )
    fallback = AzureEmbedding(
        api_key="k", base_url="https://x", deployment_name="custom-embed", dimensions=768
    )
    unknown = AzureEmbedding(
        api_key="k", base_url="https://x", deployment_name="custom-embed"
    )

    assert large.get_dimension() == 3072
    assert ada.get_dimension() == 1536
    assert fallback.get_dimension() == 768
    assert unknown.get_dimension() is None


def test_azure_rejects_vector_count_mismatch() -> None:
    """验证契约：Azure 同样强制"返回数量 == 输入数量"。"""
    fake = _FakeClient(_FakeEmbeddingResponse(_items([0.1])))
    llm = AzureEmbedding(api_key="k", base_url="https://x", deployment_name="dep")
    llm._client = fake

    with pytest.raises(RuntimeError) as excinfo:
        llm.embed(["a", "b"])

    assert "Azure embedding returned" in str(excinfo.value)


def test_azure_wraps_sdk_failure_and_keeps_deployment_context() -> None:
    """验证契约：SDK 异常被包成 RuntimeError，错误文本包含 deployment 名。"""
    fake = _FakeClient(RuntimeError("bad deployment"))
    llm = AzureEmbedding(
        api_key="k", base_url="https://x", deployment_name="dep-name"
    )
    llm._client = fake

    with pytest.raises(RuntimeError) as excinfo:
        llm.embed(["a"])

    message = str(excinfo.value)
    assert "Azure embedding request failed" in message
    assert "dep-name" in message
