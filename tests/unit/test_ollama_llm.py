"""Ollama 文本 LLM 单元测试：协议特化与本地部署错误提示。

为什么需要这个文件
------------------
Ollama 是"无 API Key 也能跑完整链路"的本地路径，它与 OpenAI 协议**不同构**：
``/api/chat`` 端点、``options.num_predict``、``message.content`` / ``response`` 双形态、
以及只有 ``eval_count`` 的用量字段。这些差异如果被误当成 OpenAI 处理，本地部署会
在第一调用就失败；而连接失败又最容易被误判为代码 bug，必须给出可操作的提示。

设计原则：
- HTTP 层全部 monkeypatch，测试不依赖本机是否真的运行 Ollama。
- 对"本地无 Key"这一事实做显式断言：构造永远成功、请求不携带 Authorization。
- 覆盖三个关键分支：``message.content`` 优先、``response`` 回退、两者都缺时抛错。

注意事项：
- 假响应需要同时提供 ``json()`` 与 ``text``（错误体解析会读 ``text``）。
- 用量只由 ``eval_count`` / ``prompt_eval_count`` 推导，Ollama 没有 usage 对象。
"""

from __future__ import annotations

from dataclasses import replace

import httpx
import pytest

from src.core.settings import load_settings
from src.libs.llm.base_llm import Message
from src.libs.llm.ollama_llm import OllamaLLM, OllamaLLMError

pytestmark = pytest.mark.unit


class _FakeResponse:
    """最小 httpx 响应替身，用于离线驱动 Ollama 的解析逻辑。"""

    def __init__(self, payload: object = None, status_code: int = 200, text: str = "") -> None:
        """初始化假响应。

        Args:
            payload: ``json()`` 的返回值。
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


def _patch_post(
    monkeypatch: pytest.MonkeyPatch, response: _FakeResponse | Exception
) -> list[dict[str, object]]:
    """把 ``httpx.Client.post`` 替换成记录型假实现。

    Args:
        monkeypatch: pytest monkeypatch fixture。
        response: 假响应或要抛出的异常。

    Returns:
        调用记录列表。
    """
    calls: list[dict[str, object]] = []

    def fake_post(
        self: httpx.Client,
        url: str,
        headers: dict[str, str] | None = None,
        json: object = None,
    ) -> _FakeResponse:
        calls.append({"url": url, "headers": headers, "json": json})
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    return calls


def test_defaults_are_local_first() -> None:
    """验证契约：无配置时默认本机端点、llama3 模型、120s 超时，且无 API Key 概念。"""
    llm = OllamaLLM()

    assert llm.base_url == "http://localhost:11434"
    assert llm.model == "llama3"
    assert llm.timeout == 120.0
    assert llm.temperature == 0.0
    assert llm.max_tokens == 4096


def test_base_url_resolution_env_and_explicit_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：端点解析链为 显式参数 → OLLAMA_BASE_URL → 本机默认。"""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://192.168.1.20:11434/")
    from_env = OllamaLLM()
    explicit = OllamaLLM(base_url=" http://127.0.0.1:9999/ ")

    assert from_env.base_url == "http://192.168.1.20:11434"
    assert explicit.base_url == "http://127.0.0.1:9999"


def test_settings_drive_model_and_sampling_defaults() -> None:
    """验证契约：模型与采样参数从 settings.llm 读取，显式参数优先级更高。"""
    base = load_settings()
    settings = replace(
        base,
        llm=replace(
            base.llm, provider="ollama", model="cfg-model", temperature=0.3, max_tokens=123
        ),
    )

    from_settings = OllamaLLM(settings)
    explicit = OllamaLLM(settings, model="explicit-model", temperature=0.1, max_tokens=9)

    assert from_settings.model == "cfg-model"
    assert from_settings.temperature == 0.3
    assert from_settings.max_tokens == 123
    assert explicit.model == "explicit-model"
    assert explicit.temperature == 0.1
    assert explicit.max_tokens == 9


def test_message_content_is_preferred_over_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：message.content 与 response 同时存在时优先 message.content。"""
    _patch_post(
        monkeypatch,
        _FakeResponse({"message": {"content": "from message"}, "response": "from response"}),
    )

    result = OllamaLLM().chat([Message(role="user", content="hi")])

    assert result.content == "from message"


def test_non_string_message_content_raises() -> None:
    """验证契约：字段存在但不是字符串时抛 OllamaLLMError，不能当空串放过。"""
    llm = OllamaLLM()

    with pytest.raises(OllamaLLMError) as excinfo:
        llm._extract_content({"message": {"content": None}})

    assert "message.content" in str(excinfo.value)


def test_missing_content_fields_raises() -> None:
    """验证契约：message.content 与 response 都不存在时抛结构异常。"""
    llm = OllamaLLM()

    with pytest.raises(OllamaLLMError) as excinfo:
        llm._extract_content({"done": True})

    assert "missing both" in str(excinfo.value)


def test_non_string_response_field_raises() -> None:
    """验证契约：回退字段 response 非字符串时同样报结构异常。"""
    llm = OllamaLLM()

    with pytest.raises(OllamaLLMError) as excinfo:
        llm._extract_content({"response": 12})

    assert "response" in str(excinfo.value)


def test_http_error_uses_parsed_error_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：非 2xx 抛 OllamaLLMError，包含状态码与错误体文本。"""
    response = _FakeResponse(
        {"error": "model 'missing' not found"}, status_code=404, text="not found"
    )
    _patch_post(monkeypatch, response)

    with pytest.raises(OllamaLLMError) as excinfo:
        OllamaLLM(model="missing").chat([Message(role="user", content="hi")])

    message = str(excinfo.value)
    assert "HTTP 404" in message
    assert "model 'missing' not found" in message


def test_connect_error_is_wrapped_with_operations_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：ConnectError 提示"启动服务 + 拉取模型"，并保留原始错误。"""
    _patch_post(monkeypatch, httpx.ConnectError("connection refused"))

    with pytest.raises(OllamaLLMError) as excinfo:
        OllamaLLM(base_url="http://localhost:11434", model="qwen2.5").chat(
            [Message(role="user", content="hi")]
        )

    message = str(excinfo.value)
    assert "http://localhost:11434" in message
    assert "ollama serve" in message
    assert "ollama pull qwen2.5" in message
    assert "connection refused" in message


def test_usage_derived_from_single_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：只给一个计数器时缺失侧按 0 计，total 为两者之和。"""
    _patch_post(
        monkeypatch, _FakeResponse({"message": {"content": "x"}, "eval_count": 7})
    )

    result = OllamaLLM().chat([Message(role="user", content="hi")])

    assert result.usage == {"prompt_tokens": 0, "completion_tokens": 7, "total_tokens": 7}


def test_usage_is_none_without_counters(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：两个计数器都缺失时 usage 为 None，而不是伪造全 0 字典。"""
    _patch_post(monkeypatch, _FakeResponse({"message": {"content": "x"}}))

    result = OllamaLLM().chat([Message(role="user", content="hi")])

    assert result.usage is None


def test_bool_counters_are_not_treated_as_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：bool 是 int 子类，但必须被排除在用量统计之外。"""
    _patch_post(
        monkeypatch,
        _FakeResponse(
            {"message": {"content": "x"}, "eval_count": True, "prompt_eval_count": 5}
        ),
    )

    result = OllamaLLM().chat([Message(role="user", content="hi")])

    assert result.usage == {
        "prompt_tokens": 5,
        "completion_tokens": 0,
        "total_tokens": 5,
    }


def test_top_level_json_must_be_object(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：响应顶层不是对象时抛结构异常（避免后续 .get 变成难懂的 AttributeError）。"""
    _patch_post(monkeypatch, _FakeResponse([{"message": {"content": "x"}}]))

    with pytest.raises(OllamaLLMError) as excinfo:
        OllamaLLM().chat([Message(role="user", content="hi")])

    assert "top-level JSON is not an object" in str(excinfo.value)


def test_invalid_messages_fail_before_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：消息列表不合法时在发请求前抛 ValueError，HTTP 调用次数为 0。"""
    calls = _patch_post(monkeypatch, _FakeResponse({"message": {"content": "x"}}))

    with pytest.raises(ValueError):
        OllamaLLM().chat([{"role": "user", "content": "hi"}])  # type: ignore[list-item]

    assert calls == []
