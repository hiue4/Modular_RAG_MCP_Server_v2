"""Azure Vision LLM 单元测试：URL / 鉴权头 / payload / 单次 requests 调用。

为什么需要这个文件
------------------
Azure 视觉实现是全库**唯一**使用 ``requests`` 的类，且协议细节最多：deployment 路由、
``api-key`` 头、payload 不含 model、Key 不回退 ``settings.llm.api_key``。任何一处写错，
图片打标都会以 401/404/400 的形式失败，且错误现场离配置根因很远。

设计原则：
- 全部 HTTP 调用都 monkeypatch ``requests.post``，断言"恰好调用一次"与完整入参。
- 环境变量在需要确定性的用例里被清空，避免开发机上的真实 Key 掩盖错误分支。
- 图片使用 base64 来源（不读盘），只验证请求组装与响应解析。

注意事项：
- ``AzureVisionLLM`` 的 temperature / max_tokens 只从 ``settings.llm`` 读取（规格 8.9-1），
  显式构造参数里没有这两个字段；测试通过 Settings 副本验证。
- 假响应必须实现 ``raise_for_status()``，4xx 分支依赖它抛 ``requests.HTTPError``。
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import requests

from src.core.settings import load_settings
from src.libs.llm import azure_vision_llm
from src.libs.llm.azure_vision_llm import AzureVisionLLM, AzureVisionLLMError
from src.libs.llm.base_vision_llm import ImageInput

pytestmark = pytest.mark.unit


class _FakeHTTPResponse:
    """最小 requests.Response 替身，驱动 Azure Vision 的解析与错误分支。"""

    def __init__(self, payload: object = None, status_code: int = 200) -> None:
        """初始化假响应。

        Args:
            payload: ``json()`` 的返回值。
            status_code: HTTP 状态码；4xx/5xx 时 ``raise_for_status`` 会抛错。
        """
        self._payload = payload
        self.status_code = status_code
        self.text = ""

    def raise_for_status(self) -> None:
        """模拟 requests 的状态码检查。

        Raises:
            requests.HTTPError: 状态码 >= 400 时。
        """
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"HTTP {self.status_code}", response=self  # type: ignore[arg-type]
            )

    def json(self) -> object:
        """返回构造时给定的 JSON 载荷。

        Returns:
            任意 Python 对象。
        """
        return self._payload


def _patch_requests_post(
    monkeypatch: pytest.MonkeyPatch,
    response: _FakeHTTPResponse | Exception,
) -> list[dict[str, object]]:
    """把 Azure Vision 模块内的 ``requests.post`` 替换成记录型假实现。

    Args:
        monkeypatch: pytest monkeypatch fixture。
        response: 假响应或要抛出的异常。

    Returns:
        调用记录列表，含 ``url`` / ``headers`` / ``json`` / ``timeout``。
    """
    calls: list[dict[str, object]] = []

    def fake_post(
        url: str,
        headers: dict[str, str] | None = None,
        json: object = None,
        timeout: float | None = None,
    ) -> _FakeHTTPResponse:
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(azure_vision_llm.requests, "post", fake_post)
    return calls


def _build_llm(**overrides: object) -> AzureVisionLLM:
    """构造一个不依赖真实配置的 Azure Vision 实例。

    Args:
        **overrides: 覆盖默认构造参数。

    Returns:
        已解析配置的实例（不会发起网络请求）。
    """
    params: dict[str, object] = {
        "api_key": "vision-key",
        "base_url": "https://demo.openai.azure.com/",
        "deployment_name": "gpt-4o-vision",
    }
    params.update(overrides)
    return AzureVisionLLM(**params)  # type: ignore[arg-type]


def test_chat_with_image_builds_url_headers_and_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：URL 为 deployment 路由、头含 api-key、payload 不含 model，且只 POST 一次。"""
    response = _FakeHTTPResponse(
        {
            "choices": [{"message": {"content": "一张红色图片"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        }
    )
    calls = _patch_requests_post(monkeypatch, response)
    llm = _build_llm()

    result = llm.chat_with_image("描述这张图", ImageInput(base64="QUJD"))

    assert result.content == "一张红色图片"
    # Azure 响应不带 model 时用 deployment 名兜底。
    assert result.model == "gpt-4o-vision"
    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}

    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == (
        "https://demo.openai.azure.com/openai/deployments/gpt-4o-vision"
        "/chat/completions?api-version=2024-02-15-preview"
    )
    assert call["headers"] == {
        "Content-Type": "application/json",
        "api-key": "vision-key",
    }
    assert call["timeout"] == 60.0

    payload = call["json"]
    assert "model" not in payload  # type: ignore[operator]
    assert payload["temperature"] == 0.0  # type: ignore[index]
    assert payload["max_tokens"] == 1024  # type: ignore[index]

    messages = payload["messages"]  # type: ignore[index]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert content[0] == {"type": "text", "text": "描述这张图"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == "data:image/png;base64,QUJD"


def test_temperature_and_max_tokens_come_from_llm_settings() -> None:
    """验证契约：vision 段不提供 temperature/max_tokens，取值只来自 settings.llm。"""
    base = load_settings()
    settings = replace(
        base,
        llm=replace(base.llm, provider="azure", temperature=0.3, max_tokens=222),
    )

    llm = _build_llm(settings=settings)

    assert llm.temperature == 0.3
    assert llm.max_tokens == 222


def test_history_messages_precede_current_image_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：可选历史消息在前、本轮图文消息在后，顺序不可颠倒。"""
    calls = _patch_requests_post(
        monkeypatch, _FakeHTTPResponse({"choices": [{"message": {"content": "ok"}}]})
    )
    llm = _build_llm()
    from src.libs.llm.base_llm import Message

    llm.chat_with_image(
        "再看一次",
        ImageInput(base64="QUJD"),
        messages=[Message(role="user", content="第一轮")],
    )

    messages = calls[0]["json"]["messages"]  # type: ignore[index]
    assert messages[0] == {"role": "user", "content": "第一轮"}
    assert isinstance(messages[1]["content"], list)


def test_http_error_includes_status_and_parsed_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：4xx 抛 AzureVisionLLMError，文本包含状态码与 error.message。"""
    response = _FakeHTTPResponse(
        {"error": {"message": "image too large"}}, status_code=413
    )
    _patch_requests_post(monkeypatch, response)

    with pytest.raises(AzureVisionLLMError) as excinfo:
        _build_llm().chat_with_image("描述", ImageInput(base64="QUJD"))

    message = str(excinfo.value)
    assert "HTTP 413" in message
    assert "image too large" in message


def test_connection_error_is_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：requests 连接异常被包装成 AzureVisionLLMError 并带端点信息。"""
    _patch_requests_post(monkeypatch, requests.ConnectionError("dns failure"))

    with pytest.raises(AzureVisionLLMError) as excinfo:
        _build_llm().chat_with_image("描述", ImageInput(base64="QUJD"))

    message = str(excinfo.value)
    assert "demo.openai.azure.com" in message
    assert "dns failure" in message


def test_none_json_payload_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：响应不是合法 JSON 对象时抛结构异常。"""
    _patch_requests_post(monkeypatch, _FakeHTTPResponse(["not", "an", "object"]))

    with pytest.raises(AzureVisionLLMError) as excinfo:
        _build_llm().chat_with_image("描述", ImageInput(base64="QUJD"))

    assert "top-level JSON is not an object" in str(excinfo.value)


def test_api_key_does_not_fall_back_to_llm_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：视觉 Key 只认 显式 → vision.api_key → 环境变量，不回退 llm.api_key。"""
    for name in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    base = load_settings()
    settings = replace(
        base,
        llm=replace(base.llm, api_key="llm-shared-key", azure_endpoint=None),
        vision_llm=replace(base.vision_llm, api_key="", azure_endpoint=None),  # type: ignore[arg-type]
    )

    with pytest.raises(ValueError) as excinfo:
        AzureVisionLLM(
            settings,
            base_url="https://demo.openai.azure.com",
            deployment_name="dep",
        )

    message = str(excinfo.value)
    assert "vision_llm.api_key" in message
    assert "AZURE_OPENAI_API_KEY" in message


def test_api_key_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证契约：显式与 vision 段都为空时，AZURE_OPENAI_API_KEY 是最后兜底。"""
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "env-vision-key")
    llm = AzureVisionLLM(
        base_url="https://demo.openai.azure.com", deployment_name="dep"
    )

    assert llm.api_key == "env-vision-key"


def test_deployment_falls_back_to_model_parameter() -> None:
    """验证契约：未给 deployment_name 时，显式 model 可充当部署名。"""
    llm = AzureVisionLLM(
        api_key="k",
        base_url="https://demo.openai.azure.com",
        model="gpt-4o-by-model",
    )

    assert llm.deployment_name == "gpt-4o-by-model"
    assert llm.model == "gpt-4o-by-model"


def test_invalid_text_or_image_fails_before_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证契约：空 prompt / 非法图片在发请求前抛 ValueError，HTTP 调用次数为 0。"""
    calls = _patch_requests_post(
        monkeypatch, _FakeHTTPResponse({"choices": [{"message": {"content": "ok"}}]})
    )
    llm = _build_llm()

    with pytest.raises(ValueError):
        llm.chat_with_image("   ", ImageInput(base64="QUJD"))
    with pytest.raises(ValueError):
        llm.chat_with_image("描述", ImageInput(base64="   "))

    assert calls == []
