"""文本 LLM Provider 冒烟测试：构造 + chat() 的请求/响应契约。

为什么需要这个文件
------------------
四家文本 Provider（OpenAI / Azure / DeepSeek / Ollama）共享 ``BaseLLM.chat`` 契约，
但 HTTP 形态、鉴权头、payload 字段各不相同。单元测试必须在不联网、不配置真实 Key 的
前提下，证明它们"发出的请求正确、解析出的 ChatResponse 完整"。否则这类回归只会在
真实计费调用时才暴露。

设计原则：
- **不联网**：所有用例都 monkeypatch ``httpx.Client.post``，返回本地构造的响应对象；
  同时断言请求被恰好调用一次。
- **不读真实密钥**：显式传 ``api_key`` 或 monkeypatch 环境变量；需要验证 Key 来源的
  用例会先删掉环境变量。
- **按契约断言**：``content`` / ``model`` / ``usage`` 三个字段、URL、鉴权头、关键 payload
  字段（Azure 不含 model、Ollama 用 options.num_predict）。

注意事项：
- Provider 内部是 ``with httpx.Client(...) as client: client.post(...)``，因此 patch
  ``httpx.Client.post`` 即可拦截；Client 的构造本身不产生网络访问。
- ``parse_error_response`` 会读取 ``response.text``，假响应对象必须同时提供 ``json()``
  与 ``text``。
"""

from __future__ import annotations

from dataclasses import replace

import httpx
import pytest

from src.core.settings import load_settings
from src.libs.llm.azure_llm import AzureLLM, AzureLLMError
from src.libs.llm.base_llm import Message
from src.libs.llm.deepseek_llm import DeepSeekLLM
from src.libs.llm.ollama_llm import OllamaLLM, OllamaLLMError
from src.libs.llm.openai_llm import OpenAILLM, OpenAILLMError

pytestmark = pytest.mark.unit


class _FakeResponse:
    """最小 httpx 响应替身：只提供被测代码会用到的属性。

    职责：
        携带 ``status_code`` / JSON body / 纯文本 body，让 Provider 的解析与错误分支
        可以在完全离线的环境下执行。

    设计原则：
        - ``json()`` 返回构造时给定的对象，允许故意给非 dict 以验证结构校验。
        - ``text`` 始终存在：错误体解析的第三级会读取它。
    """

    def __init__(self, payload: object = None, status_code: int = 200, text: str = "") -> None:
        """初始化假响应。

        Args:
            payload: ``json()`` 的返回值。
            status_code: HTTP 状态码。
            text: 纯文本响应体（错误分支使用）。
        """
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def json(self) -> object:
        """返回构造时给定的 JSON 载荷。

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
        response: 返回的假响应；若为异常实例则直接抛出（模拟网络错误）。

    Returns:
        调用记录列表，每项含 ``url`` / ``headers`` / ``json``。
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


def test_openai_chat_parses_content_model_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：OpenAI chat 发 POST 到 /chat/completions 并解析 ChatResponse 三字段。"""
    response = _FakeResponse(
        {
            "choices": [{"message": {"content": "hello from openai"}}],
            "model": "gpt-test",
            "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
        }
    )
    calls = _patch_post(monkeypatch, response)
    llm = OpenAILLM(api_key="sk-unit", base_url="https://fake.example/v1")

    result = llm.chat([Message(role="user", content="hi")])

    assert result.content == "hello from openai"
    assert result.model == "gpt-test"
    assert result.usage == {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}
    assert len(calls) == 1
    assert calls[0]["url"] == "https://fake.example/v1/chat/completions"
    assert calls[0]["headers"]["Authorization"] == "Bearer sk-unit"  # type: ignore[index]
    payload = calls[0]["json"]
    assert payload["model"] == "gpt-4o-mini"  # type: ignore[index]
    assert payload["messages"] == [{"role": "user", "content": "hi"}]  # type: ignore[index]


def test_openai_chat_applies_per_call_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：单次 chat 的 model / temperature / max_tokens 覆盖实例默认值。"""
    response = _FakeResponse(
        {"choices": [{"message": {"content": "ok"}}], "model": "override-model"}
    )
    calls = _patch_post(monkeypatch, response)
    llm = OpenAILLM(api_key="k")

    result = llm.chat(
        [Message(role="user", content="hi")],
        model="override-model",
        temperature=0.7,
        max_tokens=12,
    )

    assert result.model == "override-model"
    payload = calls[0]["json"]
    assert payload["model"] == "override-model"  # type: ignore[index]
    assert payload["temperature"] == 0.7  # type: ignore[index]
    assert payload["max_tokens"] == 12  # type: ignore[index]


def test_openai_http_error_uses_error_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：非 2xx 抛 OpenAILLMError，且异常文本包含 HTTP 状态与厂商 error.message。"""
    response = _FakeResponse({"error": {"message": "invalid key"}}, status_code=401)
    _patch_post(monkeypatch, response)
    llm = OpenAILLM(api_key="bad")

    with pytest.raises(OpenAILLMError) as excinfo:
        llm.chat([Message(role="user", content="hi")])

    message = str(excinfo.value)
    assert "HTTP 401" in message
    assert "invalid key" in message


def test_azure_chat_payload_excludes_model_and_uses_api_key_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：Azure payload 不含 model，走 deployment 路由与 api-key 头。"""
    response = _FakeResponse(
        {
            "choices": [{"message": {"content": "azure answer"}}],
            "usage": {"total_tokens": 4},
        }
    )
    calls = _patch_post(monkeypatch, response)
    llm = AzureLLM(
        api_key="azure-key",
        base_url="https://demo.openai.azure.com/",
        deployment_name="deployment-x",
    )

    result = llm.chat([Message(role="user", content="ping")])

    assert result.content == "azure answer"
    # Azure 响应通常不带 model，退回 deployment 名，保证字段非空。
    assert result.model == "deployment-x"
    assert result.usage == {"total_tokens": 4}

    assert len(calls) == 1
    assert calls[0]["url"] == (
        "https://demo.openai.azure.com/openai/deployments/deployment-x"
        "/chat/completions?api-version=2024-02-15-preview"
    )
    headers = calls[0]["headers"]
    assert headers["api-key"] == "azure-key"  # type: ignore[index]
    assert "Authorization" not in headers  # type: ignore[operator]
    payload = calls[0]["json"]
    assert "model" not in payload  # type: ignore[operator]
    assert payload["messages"] == [{"role": "user", "content": "ping"}]  # type: ignore[index]


def test_azure_chat_http_error_includes_parsed_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：Azure 非 2xx 抛 AzureLLMError，异常文本带 HTTP 状态与错误详情。"""
    response = _FakeResponse({"error": {"message": "deployment not found"}}, status_code=404)
    _patch_post(monkeypatch, response)
    llm = AzureLLM(api_key="k", base_url="https://demo.openai.azure.com", deployment_name="d")

    with pytest.raises(AzureLLMError) as excinfo:
        llm.chat([Message(role="user", content="ping")])

    message = str(excinfo.value)
    assert "HTTP 404" in message
    assert "deployment not found" in message


def test_deepseek_does_not_read_llm_api_key_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：DeepSeek 只认显式参数与 DEEPSEEK_API_KEY，刻意忽略 llm.api_key。"""
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    base = load_settings()
    settings = replace(
        base,
        llm=replace(base.llm, provider="deepseek", api_key="yaml-openai-key"),
    )

    with pytest.raises(ValueError) as excinfo:
        DeepSeekLLM(settings)

    message = str(excinfo.value)
    assert "DEEPSEEK_API_KEY" in message
    assert "intentionally" in message


def test_deepseek_reads_deepseek_env_and_parses_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：DEEPSEEK_API_KEY 被采用，chat 请求走固定端点与 Bearer 鉴权。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-env-key")
    response = _FakeResponse(
        {
            "choices": [{"message": {"content": "deepseek answer"}}],
            "model": "deepseek-flash",
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
    )
    calls = _patch_post(monkeypatch, response)
    llm = DeepSeekLLM(model="deepseek-flash")

    result = llm.chat([Message(role="user", content="hello")])

    assert llm.api_key == "ds-env-key"
    assert result.content == "deepseek answer"
    assert result.model == "deepseek-flash"
    assert result.usage == {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    assert calls[0]["url"] == "https://api.deepseek.com/chat/completions"
    assert calls[0]["headers"]["Authorization"] == "Bearer ds-env-key"  # type: ignore[index]


def test_ollama_chat_maps_max_tokens_to_num_predict_and_parses_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：Ollama 用 options.num_predict 表达生成长度，并由计数器自拼 usage。"""
    response = _FakeResponse(
        {
            "message": {"content": "local answer"},
            "model": "qwen2.5",
            "eval_count": 7,
            "prompt_eval_count": 11,
        }
    )
    calls = _patch_post(monkeypatch, response)
    llm = OllamaLLM(base_url="http://localhost:11434", model="qwen2.5")

    result = llm.chat(
        [Message(role="user", content="hi")], temperature=0.2, max_tokens=32
    )

    assert result.content == "local answer"
    assert result.model == "qwen2.5"
    assert result.usage == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
    }
    assert calls[0]["url"] == "http://localhost:11434/api/chat"
    assert calls[0]["headers"] is None  # Ollama 无鉴权，不携带 Authorization
    payload = calls[0]["json"]
    assert payload["stream"] is False  # type: ignore[index]
    assert payload["options"]["num_predict"] == 32  # type: ignore[index]
    assert payload["options"]["temperature"] == 0.2  # type: ignore[index]


def test_ollama_chat_falls_back_to_response_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：缺少 message.content 时回退 /api/generate 风格的 response 字段。"""
    response = _FakeResponse({"response": "generate-style answer"})
    _patch_post(monkeypatch, response)
    llm = OllamaLLM(model="llama3")

    result = llm.chat([Message(role="user", content="hi")])

    assert result.content == "generate-style answer"
    # 响应无 model 时用请求模型名兜底。
    assert result.model == "llama3"


def test_ollama_connect_error_gives_actionable_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：ConnectError 被包装成带 ``ollama serve`` 提示的 OllamaLLMError。"""
    _patch_post(monkeypatch, httpx.ConnectError("connection refused"))
    llm = OllamaLLM(base_url="http://localhost:11434", model="llama3")

    with pytest.raises(OllamaLLMError) as excinfo:
        llm.chat([Message(role="user", content="hi")])

    message = str(excinfo.value)
    assert "Cannot connect to Ollama" in message
    assert "ollama serve" in message
    assert "ollama pull" in message


def test_provider_validates_messages_before_any_http_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：非法消息在发请求前以 ValueError 拒绝，HTTP 调用次数为 0。"""
    calls = _patch_post(monkeypatch, _FakeResponse({"choices": []}))
    llm = OpenAILLM(api_key="k")

    with pytest.raises(ValueError):
        llm.chat([])

    assert calls == []
