"""DeepSeek 推理开关（``llm.thinking``）的单元测试。

覆盖点：

- 配置能解析 ``thinking`` 字段；
- 文本 LLM 在 ``thinking=disabled`` 时把 ``{"thinking": {"type": "disabled"}}`` 放进 payload；
- 未配置时不出现该字段（不改变原有行为）；
- DeepSeek 视觉实现同样带上该字段，而基类/OpenAI 实现不会。

背景：DeepSeek-V4.1 默认会"思考"，思考 token 按输出计费；实测一个真实 chunk 会
烧满 4096 个 completion token 且正文为空——这是上次 ¥9 账单的主因。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import httpx
import pytest

from src.core.settings import load_settings
from src.libs.llm.base_llm import Message
from src.libs.llm.base_vision_llm import ImageInput
from src.libs.llm.deepseek_llm import DeepSeekLLM
from src.libs.llm.deepseek_vision_llm import DeepSeekVisionLLM

pytestmark = pytest.mark.unit


class _FakeResponse:
    """最小可用的 httpx Response 替身。"""

    status_code = 200

    def __init__(self, payload: dict[str, Any]) -> None:
        """保存响应体。

        Args:
            payload: ``response.json()`` 要返回的字典。
        """
        self._payload = payload

    def json(self) -> dict[str, Any]:
        """返回预置响应体。

        Returns:
            构造时传入的字典。
        """
        return self._payload


def _install_fake_client(
    monkeypatch: pytest.MonkeyPatch,
    captured: list[dict[str, Any]],
    payload: dict[str, Any],
) -> None:
    """把 ``httpx.Client`` 换成记录请求体的假实现。

    Args:
        monkeypatch: pytest fixture。
        captured: 每发一次请求就往里追加一个 payload。
        payload: 假响应体。

    Returns:
        None。

    Raises:
        无。
    """

    class _FakeClient:
        """上下文管理器风格的假 httpx.Client。"""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """忽略超时等参数。"""

        def __enter__(self) -> _FakeClient:
            """进入上下文。"""
            return self

        def __exit__(self, *args: Any) -> bool:
            """退出上下文。"""
            return False

        def post(self, url: str, headers: Any = None, json: Any = None) -> _FakeResponse:
            """记录 payload 并返回假响应。"""
            captured.append(json or {})
            return _FakeResponse(payload)

    monkeypatch.setattr(httpx, "Client", _FakeClient)


def _settings_with_thinking(value: str | None):
    """返回一个把 ``llm.thinking`` 覆盖为指定值的 Settings。

    Args:
        value: ``enabled`` / ``disabled`` / None。

    Returns:
        新的 frozen Settings。

    Raises:
        无。
    """
    base = load_settings()
    return replace(base, llm=replace(base.llm, thinking=value))


def test_settings_parses_thinking_field() -> None:
    """仓库默认配置里 thinking=disabled 能被解析出来。"""
    settings = load_settings()

    assert settings.llm.thinking == "disabled"


def test_text_payload_includes_disabled_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    """thinking=disabled 时必须出现在文本 LLM 请求体里。"""
    captured: list[dict[str, Any]] = []
    _install_fake_client(
        monkeypatch,
        captured,
        {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
    )
    llm = DeepSeekLLM(settings=_settings_with_thinking("disabled"), api_key="sk-test")

    llm.chat([Message(role="user", content="hi")])

    assert captured[0]["thinking"] == {"type": "disabled"}


def test_text_payload_omits_thinking_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """未配置时不应多传字段（保持与官方 API 的兼容性）。"""
    captured: list[dict[str, Any]] = []
    _install_fake_client(
        monkeypatch,
        captured,
        {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
    )
    llm = DeepSeekLLM(settings=_settings_with_thinking(None), api_key="sk-test")

    llm.chat([Message(role="user", content="hi")])

    assert "thinking" not in captured[0]


def test_vision_payload_includes_disabled_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    """DeepSeek 视觉实现同样带 thinking 开关（避免思考占满输出）。"""
    captured: list[dict[str, Any]] = []
    _install_fake_client(
        monkeypatch,
        captured,
        {"choices": [{"message": {"content": "caption"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
    )
    llm = DeepSeekVisionLLM(
        settings=_settings_with_thinking("disabled"), api_key="sk-test", model="deepseek-flash"
    )

    llm.chat_with_image(text="describe", image=ImageInput(data=b"fake-image-bytes"))

    assert captured[0]["thinking"] == {"type": "disabled"}
