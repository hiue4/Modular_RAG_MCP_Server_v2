"""Ollama 文本 LLM 实现（httpx 直连本地服务，无鉴权）。

为什么存在这个模块
------------------
"本地优先"是项目的第一原则：没有 API Key 的机器也应该能跑完整链路（用本地小模型做
润色/元数据/打标）。Ollama 是本地推理最省事的载体，但它与 OpenAI 协议**不同构**：
- 端点 ``/api/chat``，请求体用 ``options.num_predict`` 表达生成长度，而不是 ``max_tokens``；
- 响应结构是 ``{"message": {"content": ...}}``，部分版本/端点回的是 ``{"response": ...}``；
- 没有 usage 字段，只有 ``eval_count`` / ``prompt_eval_count`` 两个计数器；
- 无鉴权，靠本机回环地址保护。

它在流水线中的位置
-----------------
    ChunkRefiner / MetadataEnricher / LLMReranker
        └── BaseLLM.chat ──> OllamaLLM._call_api ──httpx──> http://localhost:11434/api/chat

设计原则：
- **本地放宽超时**：120s（CPU 跑 7B 模型时首 token 就可能等半分钟），其它实现是 60s。
- **连接失败给运维提示**：``ConnectError`` 的异常信息直接告诉用户"先确认 ollama serve 在跑"，
  这是本地部署最常见、也最容易被误判成代码 bug 的故障。
- **无重试**：本地服务重启期间的请求没必要排队重试，交给上层决定。

注意事项：
- ``max_tokens`` 在 payload 里映射为 ``options.num_predict``（规格 8.1.3）；
  Ollama 默认 ``num_predict=-1``（无限），不显式传会让本地小模型一路生成到上下文上限。
- 本实现没有 api_key 概念：解析链为空，构造时**不会**因缺 Key 抛错。
- 强烈建议先 ``ollama pull <model>``：模型未拉取时 Ollama 返回 404，错误体里会说明。
"""

from __future__ import annotations

import os
from typing import Any

from src.core.settings import Settings
from src.libs.llm.base_llm import (
    BaseLLM,
    ChatResponse,
    Message,
    resolve_max_tokens,
    resolve_temperature,
)

# 默认本地端点；可用 OLLAMA_BASE_URL 或显式参数覆盖（如局域网内另一台推理机）。
DEFAULT_BASE_URL = "http://localhost:11434"

# 兜底模型名：仅当既没有显式参数、也没有 settings 时使用。
DEFAULT_MODEL = "llama3"

DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 4096

# 本地推理放宽到 120s（规格 8.1.3）：CPU 推理的首 token 延迟远高于云 API。
DEFAULT_TIMEOUT = 120.0


class OllamaLLMError(RuntimeError):
    """Ollama 文本 LLM 调用失败。

    职责：
        统一封装"本地服务没起来"、"模型不存在"、"响应结构异常"等故障，
        并让异常信息可被非开发者（运维/用户）直接照着修。

    设计原则：
        继承 ``RuntimeError``；与云厂商错误区分开，因为修复动作完全不同（启动服务 vs 换 Key）。

    Example:
        >>> try:
        ...     raise OllamaLLMError("Cannot connect to Ollama at http://localhost:11434")
        ... except RuntimeError as exc:
        ...     print(exc)
        Cannot connect to Ollama at http://localhost:11434
    """


class OllamaLLM(BaseLLM):
    """基于 httpx 的 Ollama ``/api/chat`` 实现。

    职责：
        把 :class:`Message` 列表发到本地 Ollama 服务，并解析成 :class:`ChatResponse`。

    设计原则：
        - **协议差异集中在本类**：``num_predict`` / ``message.content`` / 自拼 usage 三处特化，
          不污染抽象层与其它实现。
        - **可观测地失败**：连接错误、HTTP 错误、结构错误分别给出不同的可操作信息。
        - **不假设模型**：模型名来自配置；本类不自动 pull、不探测可用模型列表。

    Attributes:
        base_url: 解析后的本地端点（显式 → OLLAMA_BASE_URL → 默认）。
        model: 默认模型名；单次 ``chat(model=...)`` 可覆盖。
        temperature: 默认采样温度。
        max_tokens: 默认生成上限，发送时映射为 ``options.num_predict``。
        timeout: 单次请求超时（默认 120s）。

    Example:
        >>> llm = OllamaLLM(base_url="http://localhost:11434", model="qwen2.5")  # 不发请求
        >>> llm.timeout
        120.0

    Note:
        本类没有 API Key：构造永远不会因为"缺密钥"失败，因此工厂在无密钥环境也能实例化它。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化 Ollama 客户端配置（不发起任何网络请求）。

        Args:
            settings: 可选 Settings；None 时全部依赖显式参数与环境变量。
            api_key: 忽略。保留参数只为与其它 Provider 的构造签名统一（工厂按统一签名调用）。
            base_url: 显式端点；None 时取 ``OLLAMA_BASE_URL``，再退到本地默认。
            model: 显式模型名；None 时取 ``settings.llm.model``，再退到默认。
            **kwargs: 支持 ``temperature`` / ``max_tokens`` / ``timeout``。

        Returns:
            None。

        Raises:
            无。Ollama 无鉴权，因此本实现不会因配置缺失而构造失败。

        Note:
            ``api_key`` 被显式忽略：有的配置里可能残留一个 Key，静默忽略比报错更安全，
            但为了避免"以为它生效了"，这里在 docstring 里写明。
        """
        super().__init__(settings=settings, **kwargs)

        # Step 1: 取出 llm 段配置（只用于模型名与采样参数）。
        llm_settings = settings.llm if settings is not None else None

        # Step 2: 端点：显式 → 环境变量 OLLAMA_BASE_URL → 本机默认。
        self.base_url: str = self._resolve_base_url(base_url)

        # Step 3: 模型与采样参数：kwargs → yaml → 内置默认。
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

        # Step 4: 超时默认 120s（本地推理放宽），允许显式覆盖。
        self.timeout: float = float(kwargs.get("timeout") or DEFAULT_TIMEOUT)

    def chat(
        self, messages: list[Message], trace: Any = None, **kwargs: Any
    ) -> ChatResponse:
        """向本地 Ollama 发起一次非流式对话请求。

        Args:
            messages: 非空消息列表；元素必须是 :class:`Message`。
            trace: 可选 ``TraceContext``；仅保留接口（埋点由调用方做）。
            **kwargs: 单次覆盖项：``temperature`` / ``max_tokens`` / ``model``。

        Returns:
            :class:`ChatResponse`：``content`` 优先取 ``message.content``，缺失时回退 ``response``；
            ``usage`` 由 ``eval_count`` / ``prompt_eval_count`` 自拼。

        Raises:
            ValueError: messages 不合规，或覆盖参数类型非法时。
            OllamaLLMError: 连接失败、HTTP 非 2xx、响应缺字段时。

        Note:
            ``stream`` 固定为 False：本项目所有调用都是"等完整结果"，流式解析会让
            错误处理与 usage 统计复杂度翻倍，收益却为零。
        """
        # Step 1: 前置校验。
        self.validate_messages(messages)

        # Step 2: 参数合成（model 可按次覆盖，便于本地换小模型试效果）。
        model = str(kwargs.get("model") or self.model)
        temperature = resolve_temperature(kwargs.get("temperature"), self.temperature)
        max_tokens = resolve_max_tokens(kwargs.get("max_tokens"), self.max_tokens)

        # Step 3: 消息转 dict（Ollama 的 messages 形状与 OpenAI 相同）。
        payload_messages = [
            {"role": message.role, "content": message.content} for message in messages
        ]

        # Step 4: 单次 POST。
        response = self._call_api(payload_messages, model, temperature, max_tokens)

        # Step 5: 解析正文——先 ``message.content``，再回退 ``response``（规格 8.1.3 特化）。
        content = self._extract_content(response)

        # Step 6: 自拼 usage（Ollama 不返回 usage 对象，只有两个计数器）。
        usage = self._extract_ollama_usage(response)

        # Step 7: 组装返回值；Ollama 一般会回 model 字段，缺失时用请求模型兜底。
        return ChatResponse(
            content=content,
            model=str(response.get("model") or model),
            usage=usage,
            raw_response=response,
        )

    def _extract_content(self, response: dict[str, Any]) -> str:
        """按"message.content 优先、response 回退"提取生成文本。

        Args:
            response: 已解析的响应 dict。

        Returns:
            生成文本；两处都拿不到时抛异常，而不是返回空串。

        Raises:
            OllamaLLMError: ``message.content`` 与 ``response`` 都不存在，或类型不是 str 时。

        Note:
            回退分支是为了兼容 Ollama 的 ``/api/generate`` 风格响应（部分网关/代理会转发它）；
            但"字段存在却是 None"仍然算格式异常，不能当空串放过——那会静默丢掉模型输出。
        """
        # Step 1: 主路径：/api/chat 的 {"message": {"content": "..."}}。
        message = response.get("message")
        if isinstance(message, dict) and "content" in message:
            content = message.get("content")
            if isinstance(content, str):
                return content
            raise OllamaLLMError(
                "Unexpected response format: 'message.content' is not a string"
            )

        # Step 2: 回退路径：/api/generate 风格的 {"response": "..."}。
        if "response" in response:
            content = response.get("response")
            if isinstance(content, str):
                return content
            raise OllamaLLMError(
                "Unexpected response format: 'response' is not a string"
            )

        # Step 3: 两条路都没有 → 结构不符，统一报 Unexpected response format。
        raise OllamaLLMError(
            "Unexpected response format: missing both 'message.content' and 'response'"
        )

    @staticmethod
    def _extract_ollama_usage(response: dict[str, Any]) -> dict[str, int] | None:
        """由 ``eval_count`` / ``prompt_eval_count`` 自拼 usage。

        Args:
            response: 已解析的响应 dict。

        Returns:
            含 ``prompt_tokens`` / ``completion_tokens`` / ``total_tokens`` 的字典；
            两个计数器都缺失时返回 None。

        Raises:
            无。计数器是可选信息，形状异常时按"没有用量"处理。

        Note:
            键名与 OpenAI 对齐（而不是直接用 eval_count），这样上层统计 usage 的代码
            不需要为本地模型写分支。
        """
        # Step 1: 分别取两个计数器，非 int（或 bool）一律视为缺失。
        eval_count = response.get("eval_count")
        prompt_eval_count = response.get("prompt_eval_count")
        completion_tokens = (
            eval_count if isinstance(eval_count, int) and not isinstance(eval_count, bool) else None
        )
        prompt_tokens = (
            prompt_eval_count
            if isinstance(prompt_eval_count, int) and not isinstance(prompt_eval_count, bool)
            else None
        )

        # Step 2: 两个都缺 → 没有 usage 可言。
        if completion_tokens is None and prompt_tokens is None:
            return None

        # Step 3: 缺失的一侧按 0 计，total 取两者之和（Ollama 不提供 total 字段）。
        prompt_total = prompt_tokens or 0
        completion_total = completion_tokens or 0
        return {
            "prompt_tokens": prompt_total,
            "completion_tokens": completion_total,
            "total_tokens": prompt_total + completion_total,
        }

    def _resolve_base_url(self, explicit: str | None) -> str:
        """解析 Ollama 端点（显式 → ``OLLAMA_BASE_URL`` → 本地默认）。

        Args:
            explicit: 构造函数传入的端点。

        Returns:
            不带尾部斜杠的端点字符串。

        Raises:
            无。总有本地默认兜底。

        Note:
            本地默认不读 settings.llm.base_url：该字段是给云厂商用的，误用会把 Ollama
            请求发到一个 OpenAI 网关上去。
        """
        # Step 1: 显式参数。
        if explicit and str(explicit).strip():
            return str(explicit).strip().rstrip("/")

        # Step 2: 环境变量（容器/局域网部署时改这里）。
        env_base_url = os.environ.get("OLLAMA_BASE_URL", "").strip()
        if env_base_url:
            return env_base_url.rstrip("/")

        # Step 3: 本机默认端口。
        return DEFAULT_BASE_URL

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        """构造 Ollama ``/api/chat`` 请求体。

        Args:
            messages: ``{"role","content"}`` 消息列表。
            model: 模型名。
            temperature: 采样温度。
            max_tokens: 生成长度上限，映射为 ``options.num_predict``。

        Returns:
            请求体字典。

        Raises:
            无。

        Note:
            ``stream: False`` 是必须的：不传时 Ollama 默认返回 NDJSON 流，
            ``response.json()`` 会直接解析失败。``num_predict`` 才是 Ollama 的生成长度参数。
        """
        return {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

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
            OllamaLLMError: httpx 缺失、连接失败（含"确认 ollama serve 在跑"提示）、
                HTTP 非 2xx、响应不是合法 JSON 对象时。

        Note:
            ``ConnectError`` 单独捕获并给出运维提示：本地部署最常见的故障就是服务没启动，
            而 httpx 默认的 "[Errno 111] Connection refused" 很容易被误读为代码问题。
        """
        # Step 1: 延迟导入 httpx。
        try:
            import httpx
        except ImportError as exc:
            raise OllamaLLMError(
                "The 'httpx' package is required for OllamaLLM. Install it with "
                "`uv pip install httpx` (or `pip install httpx`)."
            ) from exc

        # Step 2: 组装请求三要素。
        url = f"{self.base_url}/api/chat"
        payload = self._build_payload(messages, model, temperature, max_tokens)

        # Step 3: 单次 POST；连接失败给出"启动服务 + 拉模型"的可操作提示。
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload)
        except httpx.ConnectError as exc:
            raise OllamaLLMError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "请确认 `ollama serve` 正在运行（默认端口 11434），"
                f"且模型 {model!r} 已通过 `ollama pull {model}` 拉取。原始错误：{exc}"
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaLLMError(
                f"Request to Ollama at {self.base_url} failed: {exc}"
            ) from exc

        # Step 4: 非 2xx → 统一错误体解析（Ollama 的 404 通常是"模型不存在"）。
        if response.status_code >= 400:
            raise OllamaLLMError(
                f"Ollama API returned HTTP {response.status_code}: "
                f"{self._parse_error_response(response)}"
            )

        # Step 5: 解析 JSON 并确保顶层是对象。
        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaLLMError(
                "Unexpected response format: response body is not valid JSON"
            ) from exc
        if not isinstance(data, dict):
            raise OllamaLLMError(
                "Unexpected response format: top-level JSON is not an object"
            )

        return data
