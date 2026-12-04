"""OpenAI 文本 LLM 实现（httpx 直连，不依赖 openai SDK）。

为什么存在这个模块
------------------
项目默认走 DeepSeek / 硅基流动等"OpenAI 兼容"网关。为了不在生产镜像里多背一个官方 SDK
（版本迭代快、异常体系与 httpx 不一致），文本 LLM 四实现统一用 **httpx 单次 POST**：
请求体与响应体都是标准 Chat Completions JSON，换端点只需换 URL 与鉴权头。

它在流水线中的位置
-----------------
    ChunkRefiner / MetadataEnricher / LLMReranker
        └── BaseLLM.chat ──> OpenAILLM._call_api ──httpx──> {base_url}/chat/completions

设计原则：
- **延迟导入**：``httpx`` 在 ``_call_api`` 内部 import，导入本模块不产生网络栈副作用。
- **无重试**：重试会放大计费且掩盖故障；是否重试由上层（Pipeline / CLI）统一决策。
- **单一失败语义**：所有异常统一包成 :class:`OpenAILLMError`，调用方只 catch 一种。
- **Azure 兼容**：``settings.llm.azure_endpoint`` 存在时构造 Azure 风格 URL 并改用 ``api-key`` 头，
  这样"同一份代码 + 不同 yaml"就能在 OpenAI 与 Azure 之间切换。

注意事项：
- 本实现**有意不读取** ``settings.llm.base_url``（规格 8.1.3）：base_url 只接受显式参数。
  这样 yaml 里残留一个指向别处的 base_url 不会"静默"把请求打到错误端点；
  需要自定义端点请用工厂的 ``base_url=`` 覆盖项。
- Azure 兼容模式下 ``api_version`` 缺省补 ``2024-02-15-preview``（与 AzureLLM 的默认一致），
  否则生成的 URL 缺少 ``?api-version=`` 会被网关直接拒绝。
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

# 官方默认端点与模型：显式参数、yaml、环境变量全都没有时的最后兜底。
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_API_VERSION = "2024-02-15-preview"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 4096

# 单次请求超时（秒）。文本补全的 P99 通常在 30s 内，60s 足以覆盖长输出且不会挂死进程。
DEFAULT_TIMEOUT = 60.0


class OpenAILLMError(RuntimeError):
    """OpenAI 文本 LLM 调用失败。

    职责：
        把网络异常、HTTP 非 2xx、响应格式异常这三类失败统一成一种可捕获类型，
        调用方（ChunkRefiner / MetadataEnricher）只需要 ``except OpenAILLMError``。

    设计原则：
        继承 ``RuntimeError`` 而非 ``Exception``：这类错误是"运行时外部依赖故障"，
        既不是调用方参数错误（ValueError），也不是需要特殊恢复的受检异常。

    Example:
        >>> try:
        ...     raise OpenAILLMError("HTTP 429: rate limited")
        ... except RuntimeError as exc:
        ...     print(exc)
        HTTP 429: rate limited
    """


class OpenAILLM(BaseLLM):
    """基于 httpx 的 OpenAI Chat Completions 实现（含 Azure 兼容模式）。

    职责：
        把 :class:`Message` 列表转成 Chat Completions 请求，调用后解析成 :class:`ChatResponse`。

    设计原则：
        - **端点可见**：base_url / api_version / 模型名都在构造期确定并作为属性暴露，便于日志排查。
        - **失败可诊断**：HTTP 错误体按四级规则解析（见 :func:`parse_error_response`），
          不把整段原始 JSON 直接塞进异常。
        - **无状态**：不缓存 client、不持有会话；每次 ``chat`` 都是一次独立 POST。

    Attributes:
        api_key: 解析后的密钥（显式 → llm.api_key → OPENAI_API_KEY）。
        base_url: 解析后的端点（显式 → Azure 分支 → 官方默认）。
        api_version: Azure 兼容模式下使用的 API 版本；标准模式为 None。
        model: 默认模型名；单次 ``chat(model=...)`` 可覆盖。
        temperature: 默认采样温度（0.0 表示尽量确定性）。
        max_tokens: 默认生成长度上限。
        timeout: 单次请求超时（秒）。

    Example:
        >>> llm = OpenAILLM(api_key="sk-test")  # 不发请求，仅解析配置
        >>> llm.base_url
        'https://api.openai.com/v1'
        >>> llm.model
        'gpt-4o-mini'

    Note:
        构造期只解析配置、不发网络请求；缺 Key 抛 ``ValueError``（工厂会包成 RuntimeError）。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化 OpenAI 客户端配置（不发起任何网络请求）。

        Args:
            settings: 可选 Settings；None 时全部依赖显式参数与环境变量。
            api_key: 显式密钥，优先级最高。
            base_url: 显式端点；None 时按"Azure 兼容 → 官方默认"解析。
            model: 显式模型名；None 时取 ``settings.llm.model``，再退到 ``DEFAULT_MODEL``。
            **kwargs: 支持 ``temperature`` / ``max_tokens`` / ``api_version`` / ``timeout``。

        Returns:
            None。

        Raises:
            ValueError: 三级密钥链都取不到 Key 时。

        Note:
            规格 8.1.3：本实现**不读** ``settings.llm.base_url``（只见上面的显式参数）。
        """
        super().__init__(settings=settings, **kwargs)

        # Step 1: 取出 llm 段配置（可能为 None，后续每处都做空值兜底）。
        llm_settings = settings.llm if settings is not None else None

        # Step 2: API Key：显式 → yaml 的 llm.api_key → 环境变量 OPENAI_API_KEY。
        self.api_key: str = self._resolve_api_key(api_key, llm_settings)

        # Step 3: Azure 兼容检测放在 base_url 解析之前——两者要一起决定"是否 Azure 模式"。
        azure_endpoint = llm_settings.azure_endpoint if llm_settings is not None else None

        # Step 4: base_url：显式 → Azure 分支 → 官方默认；显式给了 base_url 就不进 Azure 分支。
        self.base_url: str = self._resolve_base_url(base_url, llm_settings)

        # Step 5: api_version：显式 kwargs → yaml；Azure 兼容模式缺省补默认版本。
        resolved_api_version = kwargs.get("api_version") or (
            llm_settings.api_version if llm_settings is not None else None
        )
        azure_mode = base_url is None and bool(azure_endpoint)
        if not resolved_api_version and azure_mode:
            resolved_api_version = DEFAULT_API_VERSION
        self.api_version: str | None = resolved_api_version

        # Step 6: 只要命中 Azure 端点或显式 api_version，就走 Azure 鉴权头与查询参数。
        self._azure_mode: bool = azure_mode or bool(self.api_version)

        # Step 7: 模型与采样参数：kwargs → yaml → 内置默认；单次 chat 还可再覆盖。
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

        # Step 8: 超时只在 _call_api 构造 client 时使用，这里仅做类型归一。
        self.timeout: float = float(kwargs.get("timeout") or DEFAULT_TIMEOUT)

    def chat(
        self, messages: list[Message], trace: Any = None, **kwargs: Any
    ) -> ChatResponse:
        """发起一次非流式 Chat Completions 请求。

        Args:
            messages: 非空消息列表；元素必须是 :class:`Message`。
            trace: 可选 ``TraceContext``；仅保留接口，Provider 不写 trace（埋点由调用方做）。
            **kwargs: 单次覆盖项：``temperature`` / ``max_tokens`` / ``model``。

        Returns:
            :class:`ChatResponse`：``content`` 为生成文本，``usage`` 为 token 用量，
            ``raw_response`` 为原始 JSON（排障用）。

        Raises:
            ValueError: messages 不合规，或覆盖参数类型非法时。
            OpenAILLMError: 网络失败、HTTP 非 2xx、响应缺少 ``choices[0].message.content`` 时。

        Note:
            五步流程固定（规格 8.1.3）：校验 → 参数合成 → 消息转 dict → HTTP → 解析。
            这样四个文本实现的阅读顺序完全一致，排查时不必重新理解一遍代码。
        """
        # Step 1: 前置校验——形状错误不发请求，省一次注定失败的往返与配额。
        self.validate_messages(messages)

        # Step 2: 参数合成：kwargs 优先于实例默认，便于单次调用临时改模型/温度。
        model = str(kwargs.get("model") or self.model)
        temperature = resolve_temperature(kwargs.get("temperature"), self.temperature)
        max_tokens = resolve_max_tokens(kwargs.get("max_tokens"), self.max_tokens)

        # Step 3: 消息转 dict——Provider 之间只共享 Message，落到 HTTP 层才降级为字典。
        payload_messages = [
            {"role": message.role, "content": message.content} for message in messages
        ]

        # Step 4: 单次 POST（无重试：重试策略属于上层编排，避免放大计费）。
        response = self._call_api(payload_messages, model, temperature, max_tokens)

        # Step 5: 解析 choices[0].message.content；结构不符统一报 "Unexpected response format"。
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise OpenAILLMError(
                "Unexpected response format: missing 'choices[0].message.content'"
            ) from exc
        if not isinstance(content, str):
            raise OpenAILLMError(
                "Unexpected response format: message content is not a string"
            )

        # Step 6: 组装返回值；响应没带 model 时退回请求用的模型名，保证字段永远非空。
        return ChatResponse(
            content=content,
            model=str(response.get("model") or model),
            usage=extract_usage(response.get("usage")),
            raw_response=response,
        )

    def _resolve_api_key(self, explicit: str | None, llm_settings: Any) -> str:
        """按规格 8.1.3 的三级链解析 API Key。

        Args:
            explicit: 构造函数传入的密钥，最高优先级。
            llm_settings: ``LLMSettings`` 实例或 None。

        Returns:
            非空密钥字符串（已 strip）。

        Raises:
            ValueError: 三级都为空时，错误信息给出三条修复路径。

        Note:
            yaml 里的 ``api_key: ""`` 是占位符，必须当作"未配置"；直接 ``if api_key`` 会把
            空串当有效值传给网关，换来一个语焉不详的 401。
        """
        # Step 1: 显式参数最可信。
        if explicit and str(explicit).strip():
            return str(explicit).strip()

        # Step 2: yaml 的 llm.api_key（空串/纯空白视为未配置）。
        if (
            llm_settings is not None
            and getattr(llm_settings, "api_key", None)
            and str(llm_settings.api_key).strip()
        ):
            return str(llm_settings.api_key).strip()

        # Step 3: 环境变量（由 .env 经 python-dotenv 注入，CI 里可直接注入进程环境）。
        env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_key:
            return env_key

        # Step 4: 全都没有 → 带修复指引的 ValueError，工厂会统一包成 RuntimeError。
        raise ValueError(
            "OpenAI API key not found. Pass api_key=..., set 'llm.api_key' in "
            "config/settings.yaml, or export OPENAI_API_KEY (e.g. in .env)."
        )

    def _resolve_base_url(self, explicit: str | None, llm_settings: Any) -> str:
        """按"显式参数 → Azure 兼容 → 官方默认"解析 base_url。

        Args:
            explicit: 构造函数传入的端点；None 表示未显式指定。
            llm_settings: ``LLMSettings`` 实例或 None。

        Returns:
            不带尾部斜杠的端点字符串。

        Raises:
            无。缺省值保证一定返回可用字符串（Key 缺失的问题在上一步已处理）。

        Note:
            Azure 分支的路径 ``/openai/deployments/{deployment}`` 是 Azure 的固定路由格式，
            deployment 取 ``llm.deployment_name``，没有则退回模型名（Azure 常以模型名当部署名）。
        """
        # Step 1: 显式参数优先，去掉尾部斜杠避免拼出 "//chat/completions"。
        if explicit and str(explicit).strip():
            return str(explicit).strip().rstrip("/")

        # Step 2: Azure 兼容模式：endpoint + deployment 组成与 Azure 官方一致的路径。
        endpoint = getattr(llm_settings, "azure_endpoint", None) if llm_settings is not None else None
        if endpoint and str(endpoint).strip():
            deployment = (
                getattr(llm_settings, "deployment_name", None)
                or getattr(llm_settings, "model", None)
                or DEFAULT_MODEL
            )
            return f"{str(endpoint).strip().rstrip('/')}/openai/deployments/{deployment}"

        # Step 3: 官方默认（**不读** yaml 的 llm.base_url——规格 8.1.3）。
        return DEFAULT_BASE_URL

    def _build_url(self) -> str:
        """拼出本次请求的完整 URL（Azure 模式下带 api-version 查询参数）。

        Args:
            无。

        Returns:
            完整 URL 字符串。

        Raises:
            无。纯字符串拼接。

        Note:
            ``api_version`` 只有 Azure 兼容模式才会被赋值；标准 OpenAI 端点不会接受
            多余的 ``?api-version=``（部分网关会因此 400）。
        """
        url = f"{self.base_url}/chat/completions"
        if self.api_version:
            url = f"{url}?api-version={self.api_version}"
        return url

    def _build_headers(self) -> dict[str, str]:
        """构造请求头（Azure 模式用 ``api-key``，标准模式用 Bearer）。

        Args:
            无。

        Returns:
            请求头字典。

        Raises:
            无。

        Note:
            Azure 与 OpenAI 的鉴权头不同是两家协议的历史差异，不是笔误；
            客户端如果能同时带两种头，部分网关会因为"多个凭证"而拒绝。
        """
        headers = {"Content-Type": "application/json"}
        if self._azure_mode:
            headers["api-key"] = self.api_key
        else:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        """构造 Chat Completions 请求体。

        Args:
            messages: 已转成 ``{"role","content"}`` 的消息列表。
            model: 本次使用的模型名。
            temperature: 采样温度。
            max_tokens: 生成长度上限。

        Returns:
            可直接 ``json=`` 序列化的请求体字典。

        Raises:
            无。

        Note:
            OpenAILLM 的 Azure 兼容模式仍然携带 ``model``：Azure 会忽略它，但部分
            OpenAI 兼容网关（硅基流动等）依赖它路由模型，去掉反而出问题。
        """
        return {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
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
            OpenAILLMError: httpx 缺失、网络错误、HTTP 非 2xx、响应不是合法 JSON 对象时。

        Note:
            每个 Provider 各写一份 ``_call_api``（而不是抽到基类）是有意的：错误信息里要带
            各自厂商名与端点，日志才是可读的；同时避免基类被迫 import httpx。
        """
        # Step 1: 延迟导入 httpx——导入本模块不应拉起网络栈。
        try:
            import httpx
        except ImportError as exc:
            raise OpenAILLMError(
                "The 'httpx' package is required for OpenAILLM. Install it with "
                "`uv pip install httpx` (or `pip install httpx`)."
            ) from exc

        # Step 2: 组装 URL / 头 / 请求体（三者各自独立，便于单测逐段断言）。
        url = self._build_url()
        headers = self._build_headers()
        payload = self._build_payload(messages, model, temperature, max_tokens)

        # Step 3: 单次 POST，不重试；client 用 with 管理，保证连接池及时释放。
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.RequestError as exc:
            raise OpenAILLMError(
                f"Failed to reach OpenAI API at {self.base_url}: {exc}"
            ) from exc

        # Step 4: 非 2xx 统一走错误体解析，把厂商的真实原因带进异常。
        if response.status_code >= 400:
            raise OpenAILLMError(
                f"OpenAI API returned HTTP {response.status_code}: "
                f"{self._parse_error_response(response)}"
            )

        # Step 5: 解析 JSON；顶层必须是对象，否则后续的 choices 访问会变成难懂的 TypeError。
        try:
            data = response.json()
        except ValueError as exc:
            raise OpenAILLMError(
                "Unexpected response format: response body is not valid JSON"
            ) from exc
        if not isinstance(data, dict):
            raise OpenAILLMError(
                "Unexpected response format: top-level JSON is not an object"
            )

        return data
