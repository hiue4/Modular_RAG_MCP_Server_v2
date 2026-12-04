"""DeepSeek 文本 LLM 实现（httpx 直连，OpenAI 兼容协议）。

为什么存在这个模块
------------------
DeepSeek 的 Chat Completions 与 OpenAI 官方协议同构（``/chat/completions`` + Bearer），
但它是一条**独立**的 Provider 而不是 OpenAI 配置的别名，原因有三：
1. 端点固定在 ``https://api.deepseek.com``，不跟随 OpenAI 的 Azure 兼容探测；
2. Key 只从 ``DEEPSEEK_API_KEY`` 读取，**不读** ``settings.llm.api_key``（避免误用 OpenAI 的 Key）；
3. 默认模型名与 OpenAI 不同，错误信息也要带 DeepSeek 字样。

它在流水线中的位置
-----------------
    ChunkRefiner / MetadataEnricher / LLMReranker
        └── BaseLLM.chat ──> DeepSeekLLM._call_api ──httpx──> https://api.deepseek.com/chat/completions

设计原则：
- **与 OpenAILLM 同构**：同样的五步流程与异常语义，读者不需要学第二套心智模型。
- **配置最小化**：只需一个 Key（和可选模型名），端点不开放配置以免指向错误服务。
- **失败可诊断**：HTTP 错误体按统一四级规则解析，异常信息带厂商名。

注意事项：
- 本实现**不读** ``settings.llm.api_key``（规格 8.1.3 表格）：文本 Key 与 DeepSeek Key
  混用会得到 401，而且错误信息完全指不出根因，因此这里刻意只认环境变量与显式参数。
- 也**不读** ``settings.llm.base_url``：端点固定，防止 yaml 里残留的 OpenAI 端点把请求劫走。
- 旧模型名 ``deepseek-chat`` 已弃用，模型名一律来自配置（规格 4.1 注释）。
"""

from __future__ import annotations

import os
from typing import Any

from src.core.settings import Settings
from src.libs.llm.base_llm import (
    BaseLLM,
    ChatResponse,
    Message,
    extract_usage,
    resolve_max_tokens,
    resolve_temperature,
)

# DeepSeek 官方端点（固定；不接受 yaml base_url 覆盖）。
DEFAULT_BASE_URL = "https://api.deepseek.com"

# 兜底模型名：仅在既没有显式参数、也没有 settings 时才用到。
DEFAULT_MODEL = "deepseek-chat"

DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 4096

# 单次请求超时（秒），与其它文本实现保持一致。
DEFAULT_TIMEOUT = 60.0


class DeepSeekLLMError(RuntimeError):
    """DeepSeek 文本 LLM 调用失败。

    职责：
        统一封装网络故障、HTTP 非 2xx、响应结构异常，供上层统一兜底（LLM 失败 → 规则兜底）。

    设计原则：
        继承 ``RuntimeError``；不与 :class:`OpenAILLMError` 共用，避免上层误以为"换个 Key 就能修"。

    Example:
        >>> try:
        ...     raise DeepSeekLLMError("DeepSeek API returned HTTP 401: invalid key")
        ... except RuntimeError as exc:
        ...     print(exc)
        DeepSeek API returned HTTP 401: invalid key
    """


class DeepSeekLLM(BaseLLM):
    """基于 httpx 的 DeepSeek Chat Completions 实现。

    职责：
        把 :class:`Message` 列表转成 OpenAI 兼容的请求体，发往 DeepSeek 并解析为
        :class:`ChatResponse`。

    设计原则：
        - **单一端点**：base_url 固定，唯一可变的只有显式参数（测试/私有网关用）。
        - **Key 隔离**：只认显式参数与 ``DEEPSEEK_API_KEY``，不碰 OpenAI 的 Key 链。
        - **行为一致**：参数合成、错误解析、响应字段与其它三家完全对齐。

    Attributes:
        api_key: 解析后的密钥（显式 → DEEPSEEK_API_KEY）。
        base_url: 端点（显式 → 固定默认）。
        model: 默认模型名；单次 ``chat(model=...)`` 可覆盖。
        temperature: 默认采样温度。
        max_tokens: 默认生成长度上限。
        timeout: 单次请求超时（秒）。

    Example:
        >>> llm = DeepSeekLLM(api_key="sk-test", model="deepseek-flash")  # 不发请求
        >>> llm.base_url, llm.model
        ('https://api.deepseek.com', 'deepseek-flash')

    Note:
        构造期缺 Key 抛 ``ValueError``，错误信息只提 DEEPSEEK_API_KEY——刻意不提 OPENAI_API_KEY，
        否则用户会去配一个根本不会被读取的变量。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化 DeepSeek 客户端配置（不发起任何网络请求）。

        Args:
            settings: 可选 Settings；None 时全部依赖显式参数与环境变量。
            api_key: 显式密钥，优先级最高。
            base_url: 显式端点（测试或私有网关用）；None 时固定官方端点。
            model: 显式模型名；None 时取 ``settings.llm.model``，再退到默认。
            **kwargs: 支持 ``temperature`` / ``max_tokens`` / ``timeout``。

        Returns:
            None。

        Raises:
            ValueError: 显式参数与 ``DEEPSEEK_API_KEY`` 都取不到 Key 时。

        Note:
            规格 8.1.3：本实现**不读** ``settings.llm.api_key`` 与 ``settings.llm.base_url``。
        """
        super().__init__(settings=settings, **kwargs)

        # Step 1: 取出 llm 段配置（只用于模型名与采样参数，不用于 Key / 端点）。
        llm_settings = settings.llm if settings is not None else None

        # Step 2: API Key：显式 → DEEPSEEK_API_KEY（规格 8.1.3，不读 yaml 的 api_key）。
        self.api_key: str = self._resolve_api_key(api_key)

        # Step 3: 端点：显式参数优先，否则固定官方地址（不读 yaml 的 llm.base_url）。
        self.base_url: str = (
            str(base_url).strip().rstrip("/") if base_url and str(base_url).strip()
            else DEFAULT_BASE_URL
        )

        # Step 4: 模型与采样参数：kwargs → yaml → 内置默认。
        self.model: str = (
            model
            or (llm_settings.model if llm_settings is not None else None)
            or DEFAULT_MODEL
        )
        settings_temperature = (
            llm_settings.temperature if llm_settings is not None else DEFAULT_TEMPERATURE
        )
        settings_max_tokens = (
            llm_settings.max_tokens if llm_settings is not None else DEFAULT_MAX_TOKENS
        )
        self.temperature: float = resolve_temperature(
            kwargs.get("temperature"), settings_temperature
        )
        self.max_tokens: int = resolve_max_tokens(
            kwargs.get("max_tokens"), settings_max_tokens
        )

        # Step 4b: 推理模式——显式参数 → settings.llm.thinking → None（不传）。
        # DeepSeek-V4.1 默认会"思考"，思考 token 按输出计费，且可能占满 max_tokens
        # 导致正文为空；清洗/元数据类任务应当设成 disabled。
        settings_thinking = llm_settings.thinking if llm_settings is not None else None
        resolved_thinking = str(kwargs.get("thinking") or settings_thinking or "").strip().lower()
        self.thinking: str | None = (
            resolved_thinking if resolved_thinking in {"enabled", "disabled"} else None
        )

        # Step 5: 超时（与 OpenAILLM 一致 60s）。
        self.timeout: float = float(kwargs.get("timeout") or DEFAULT_TIMEOUT)

    def chat(
        self, messages: list[Message], trace: Any = None, **kwargs: Any
    ) -> ChatResponse:
        """向 DeepSeek 发起一次非流式 Chat Completions 请求。

        Args:
            messages: 非空消息列表；元素必须是 :class:`Message`。
            trace: 可选 ``TraceContext``；仅保留接口（埋点由调用方做）。
            **kwargs: 单次覆盖项：``temperature`` / ``max_tokens`` / ``model``。

        Returns:
            :class:`ChatResponse`，``content`` 为生成文本。

        Raises:
            ValueError: messages 不合规，或覆盖参数类型非法时。
            DeepSeekLLMError: 网络失败、HTTP 非 2xx、响应结构异常时。

        Note:
            五步流程与 OpenAILLM 完全一致（规格 8.1.3 要求四实现同构）。
        """
        # Step 1: 前置校验。
        self.validate_messages(messages)

        # Step 2: 参数合成。
        model = str(kwargs.get("model") or self.model)
        temperature = resolve_temperature(kwargs.get("temperature"), self.temperature)
        max_tokens = resolve_max_tokens(kwargs.get("max_tokens"), self.max_tokens)

        # Step 3: 消息转 dict。
        payload_messages = [
            {"role": message.role, "content": message.content} for message in messages
        ]

        # Step 4: 单次 POST。
        response = self._call_api(payload_messages, model, temperature, max_tokens)

        # Step 5: 解析 choices[0].message.content。
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise DeepSeekLLMError(
                "Unexpected response format: missing 'choices[0].message.content'"
            ) from exc
        if not isinstance(content, str):
            raise DeepSeekLLMError(
                "Unexpected response format: message content is not a string"
            )

        # Step 6: 组装返回值。
        return ChatResponse(
            content=content,
            model=str(response.get("model") or model),
            usage=extract_usage(response.get("usage")),
            raw_response=response,
        )

    def _resolve_api_key(self, explicit: str | None) -> str:
        """解析 DeepSeek API Key（显式参数 → ``DEEPSEEK_API_KEY``）。

        Args:
            explicit: 构造函数传入的密钥。

        Returns:
            非空密钥字符串。

        Raises:
            ValueError: 两处都取不到时。

        Note:
            刻意**不**读 ``settings.llm.api_key``：那一栏属于 OpenAI/通用 Key，
            用它去请求 DeepSeek 只会得到 401，且错误信息指不出原因。
        """
        # Step 1: 显式参数。
        if explicit and str(explicit).strip():
            return str(explicit).strip()

        # Step 2: 环境变量（由 .env 注入）。
        env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if env_key:
            return env_key

        # Step 3: 缺失 → 只提示 DeepSeek 自己的变量名。
        raise ValueError(
            "DeepSeek API key not found. Pass api_key=... or export "
            "DEEPSEEK_API_KEY (e.g. in .env). Note: 'llm.api_key' is intentionally "
            "not used by DeepSeekLLM."
        )

    def _build_url(self) -> str:
        """拼出本次请求的完整 URL。

        Args:
            无。

        Returns:
            ``{base_url}/chat/completions``。

        Raises:
            无。

        Note:
            与 OpenAI 不同，这里没有 api-version 查询参数（DeepSeek 不区分版本）。
        """
        return f"{self.base_url}/chat/completions"

    def _build_headers(self) -> dict[str, str]:
        """构造 Bearer 鉴权头。

        Args:
            无。

        Returns:
            请求头字典。

        Raises:
            无。

        Note:
            DeepSeek 只接受 ``Authorization: Bearer``，没有 Azure 风格的 api-key 模式。
        """
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        """构造 Chat Completions 请求体（与 OpenAI 标准模式同构）。

        Args:
            messages: ``{"role","content"}`` 消息列表。
            model: 模型名。
            temperature: 采样温度。
            max_tokens: 生成长度上限。

        Returns:
            请求体字典。

        Raises:
            无。

        Note:
            DeepSeek 的 ``max_tokens`` 语义与 OpenAI 一致（不是 Ollama 的 num_predict）。
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # 显式推理开关：disabled 能显著降低输出 token（也避免"只思考不出文"）。
        if self.thinking is not None:
            payload["thinking"] = {"type": self.thinking}
        return payload

    def _call_api(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        """执行单次 HTTP POST 并返回解析后的 JSON。

        Args:
            messages: ``{"role","content"}`` 消息列表。
            model: 模型名。
            temperature: 采样温度。
            max_tokens: 生成长度上限。

        Returns:
            响应 JSON 反序列化后的 dict。

        Raises:
            DeepSeekLLMError: httpx 缺失、网络错误、HTTP 非 2xx、响应不是合法 JSON 对象时。
        """
        # Step 1: 延迟导入 httpx。
        try:
            import httpx
        except ImportError as exc:
            raise DeepSeekLLMError(
                "The 'httpx' package is required for DeepSeekLLM. Install it with "
                "`uv pip install httpx` (or `pip install httpx`)."
            ) from exc

        # Step 2: 组装请求三要素。
        url = self._build_url()
        headers = self._build_headers()
        payload = self._build_payload(messages, model, temperature, max_tokens)

        # Step 3: 单次 POST，不重试。
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.RequestError as exc:
            raise DeepSeekLLMError(
                f"Failed to reach DeepSeek API at {self.base_url}: {exc}"
            ) from exc

        # Step 4: 非 2xx → 统一错误体解析。
        if response.status_code >= 400:
            raise DeepSeekLLMError(
                f"DeepSeek API returned HTTP {response.status_code}: "
                f"{self._parse_error_response(response)}"
            )

        # Step 5: 解析 JSON 并确保顶层是对象。
        try:
            data = response.json()
        except ValueError as exc:
            raise DeepSeekLLMError(
                "Unexpected response format: response body is not valid JSON"
            ) from exc
        if not isinstance(data, dict):
            raise DeepSeekLLMError(
                "Unexpected response format: top-level JSON is not an object"
            )

        return data
