"""Ollama Embedding 单元测试：逐条串行、整批原子性与维度来源。

为什么需要这个文件
------------------
Ollama 的 ``/api/embeddings`` 是旧版**单条**接口，没有批量字段。因此正确实现必须
逐条串行请求，并保证"中途失败整批终止"——返回半批向量会让 DenseEncoder 的长度校验
失败，错误现场离根因非常远。本文件把这些不变量变成可执行断言，同时验证维度只来自配置。

设计原则：
- 用可编程的 ``httpx.Client.post`` 假实现精确控制第 N 次调用成功/失败。
- 断言请求次数与每次的 ``prompt`` 顺序，证明是"串行逐条"而非并发/批量。
- 对本地部署最常见的两个故障（服务未启动、模型未拉取）给出可操作提示。

注意事项：
- Ollama embedding 无 API Key，构造永远不该因缺密钥失败；测试显式断言这一点。
- 假响应需要提供 ``json()``；损坏 JSON 用专门的替身让 ``json()`` 抛 ValueError。
"""

from __future__ import annotations

from dataclasses import replace

import httpx
import pytest

from src.core.settings import load_settings
from src.libs.embedding.ollama_embedding import OllamaEmbedding

pytestmark = pytest.mark.unit


class _FakeResponse:
    """最小 httpx 响应替身。"""

    def __init__(self, payload: object, status_code: int = 200, text: str = "") -> None:
        """初始化假响应。

        Args:
            payload: ``json()`` 返回值。
            status_code: HTTP 状态码。
            text: 纯文本响应体。
        """
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def json(self) -> object:
        """返回构造时给定的载荷。

        Returns:
            任意 Python 对象。
        """
        return self._payload


class _BrokenJSONResponse(_FakeResponse):
    """``json()`` 必定失败的响应替身，用于验证解析失败分支。"""

    def __init__(self) -> None:
        """构造一个状态码 200 但正文不是 JSON 的响应。"""
        super().__init__(None)

    def json(self) -> object:
        """模拟非法 JSON。

        Raises:
            ValueError: 总是抛出。
        """
        raise ValueError("not json")


def _patch_post(
    monkeypatch: pytest.MonkeyPatch, responses: list[_FakeResponse | Exception]
) -> list[dict[str, object]]:
    """按调用顺序依次返回/抛出预设响应。

    Args:
        monkeypatch: pytest monkeypatch fixture。
        responses: 响应或异常队列（长度应覆盖被测调用次数）。

    Returns:
        调用记录列表。
    """
    calls: list[dict[str, object]] = []
    queue = list(responses)

    def fake_post(
        self: httpx.Client,
        url: str,
        headers: dict[str, str] | None = None,
        json: object = None,
    ) -> _FakeResponse:
        calls.append({"url": url, "headers": headers, "json": json})
        outcome = queue.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    return calls


def test_defaults_are_local_and_dimension_is_configured() -> None:
    """验证契约：默认本机端点、nomic-embed-text、768 维、120s 超时。"""
    embedding = OllamaEmbedding()

    assert embedding.base_url == "http://localhost:11434"
    assert embedding.model == "nomic-embed-text"
    assert embedding.timeout == 120.0
    assert embedding.get_dimension() == 768


def test_base_url_env_and_explicit_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：端点解析链为 显式 → OLLAMA_BASE_URL → 本机默认。"""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://10.0.0.5:11434/")

    assert OllamaEmbedding().base_url == "http://10.0.0.5:11434"
    assert (
        OllamaEmbedding(base_url="http://127.0.0.1:12345/").base_url
        == "http://127.0.0.1:12345"
    )


def test_settings_drive_model_and_dimensions() -> None:
    """验证契约：model 与 dimensions 从 settings.embedding 读取，显式参数优先。"""
    base = load_settings()
    settings = replace(
        base,
        embedding=replace(
            base.embedding, provider="ollama", model="bge-m3", dimensions=1024
        ),
    )

    from_settings = OllamaEmbedding(settings)
    explicit = OllamaEmbedding(settings, model="nomic-embed-text", dimensions=768)

    assert from_settings.model == "bge-m3"
    assert from_settings.get_dimension() == 1024
    assert explicit.model == "nomic-embed-text"
    assert explicit.get_dimension() == 768


def test_embed_issues_one_request_per_text_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：逐条串行请求，prompt 与输入同序，向量统一转 float。"""
    calls = _patch_post(
        monkeypatch,
        [
            _FakeResponse({"embedding": [1, 2]}),
            _FakeResponse({"embedding": [3.5]}),
            _FakeResponse({"embedding": [0.0, 0.0, 0.0]}),
        ],
    )
    embedding = OllamaEmbedding(model="bge-m3")

    vectors = embedding.embed(["alpha", "beta", "gamma"])

    assert vectors == [[1.0, 2.0], [3.5], [0.0, 0.0, 0.0]]
    assert len(calls) == 3
    assert all(call["url"] == "http://localhost:11434/api/embeddings" for call in calls)
    assert [call["json"]["prompt"] for call in calls] == ["alpha", "beta", "gamma"]  # type: ignore[index]
    assert all(call["json"]["model"] == "bge-m3" for call in calls)  # type: ignore[index]


def test_mid_batch_failure_aborts_whole_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：第 2 条失败时立即抛错，不再请求第 3 条，也不返回部分结果。"""
    calls = _patch_post(
        monkeypatch,
        [
            _FakeResponse({"embedding": [1.0]}),
            _FakeResponse({"error": "boom"}, status_code=500, text="boom"),
            _FakeResponse({"embedding": [3.0]}),
        ],
    )
    embedding = OllamaEmbedding()

    with pytest.raises(RuntimeError) as excinfo:
        embedding.embed(["a", "b", "c"])

    message = str(excinfo.value)
    assert "HTTP 500" in message
    assert "text[1]" in message
    assert len(calls) == 2


def test_connect_error_mentions_service_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：连接失败提示 ``ollama serve`` 与 ``ollama pull <model>``。"""
    _patch_post(monkeypatch, [httpx.ConnectError("connection refused")])
    embedding = OllamaEmbedding(model="bge-m3")

    with pytest.raises(RuntimeError) as excinfo:
        embedding.embed(["a"])

    message = str(excinfo.value)
    assert "Cannot connect to Ollama" in message
    assert "ollama serve" in message
    assert "ollama pull bge-m3" in message


def test_missing_embedding_field_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：响应缺少 embedding 字段时整批失败并指出下标。"""
    _patch_post(monkeypatch, [_FakeResponse({"vectors": [1.0]})])

    with pytest.raises(RuntimeError) as excinfo:
        OllamaEmbedding().embed(["a"])

    message = str(excinfo.value)
    assert "missing 'embedding'" in message
    assert "text[0]" in message


def test_empty_embedding_list_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：embedding 不是非空列表时失败（空向量会让 Chroma 报更晦涩的错误）。"""
    _patch_post(monkeypatch, [_FakeResponse({"embedding": []})])

    with pytest.raises(RuntimeError) as excinfo:
        OllamaEmbedding().embed(["a"])

    assert "not a non-empty list" in str(excinfo.value)


def test_malformed_json_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：响应正文不是合法 JSON 时抛结构异常。"""
    _patch_post(monkeypatch, [_BrokenJSONResponse()])

    with pytest.raises(RuntimeError) as excinfo:
        OllamaEmbedding().embed(["a"])

    assert "Unexpected response format" in str(excinfo.value)


def test_invalid_texts_fail_before_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：空列表/空白文本在发请求前抛 ValueError，HTTP 调用次数为 0。"""
    calls = _patch_post(monkeypatch, [_FakeResponse({"embedding": [1.0]})])
    embedding = OllamaEmbedding()

    with pytest.raises(ValueError):
        embedding.embed([])
    with pytest.raises(ValueError):
        embedding.embed(["valid", "   "])

    assert calls == []


def test_get_dimension_returns_config_not_first_embedding() -> None:
    """验证契约：维度来自配置/构造参数，而不是"第一次向量的长度"。"""
    embedding = OllamaEmbedding(dimensions=1024)

    assert embedding.get_dimension() == 1024
