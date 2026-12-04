"""Azure OpenAI 文本 LLM 实现（httpx 直连，deployment 路由）。

为什么存在这个模块
------------------
Azure OpenAI 与 OpenAI 官方协议有两处硬性差异，无法用同一份 URL/请求体覆盖：
1. 端点按 **deployment** 路由：``{endpoint}/openai/deployments/{deployment}/chat/completions``；
2. 模型由 deployment 决定，请求体里**不含 model**，API 版本走 ``?api-version=`` 查询参数。

它在流水线中的位置
-----------------
    ChunkRefiner / MetadataEnricher / LLMReranker
        └── BaseLLM.chat ──> AzureLLM._call_api ──httpx──> Azure deployment 端点

设计原则：
- **端点即配置**：endpoint / deployment / api_version 全部来自配置或环境变量，代码里没有硬编码资源。
- **失败语义与 OpenAILLM 一致**：统一抛 :class:`AzureLLMError`，调用方无需感知厂商差异。
- **无重试、无流式**：与其它三个文本实现保持同一套行为约定。

注意事项：
- payload **不含 model**（规格 8.1.3）：Azure 侧多传 model 会返回 400（deployment 已决定模型）。
- ``api_version`` 的默认值是 ``2024-02-15-preview``，与 Embedding 侧（``2024-02-01``）不同，
  这是两个服务各自的版本节奏，不能统一。
- Key 解析链：显式 → ``settings.llm.api_key`` → env ``AZURE_OPENAI_API_KEY``（规格 8.1.3 表格）。
  注意这与 Vision 侧的 Azure 实现不同——后者刻意不回退 ``settings.llm.api_key``。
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

# Azure 的 API 版本默认值（LLM 侧；Embedding 侧是 2024-02-01，见规格 8.2 备注）。
DEFAULT_API_VERSION = "2024-02-15-preview"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 4096

# 单次请求超时（秒），与 OpenAILLM 保持一致。
DEFAULT_TIMEOUT = 60.0


class AzureLLMError(RuntimeError):
    """Azure OpenAI 文本 LLM 调用失败。

    职责：
        统一封装端点未配置、鉴权失败、HTTP 非 2xx、响应结构异常等运行时故障。

    设计原则：
        继承 ``RuntimeError``，与其它三家文本实现保持同一异常语义，便于上层统一兜底。

    Example:
        >>> try:
        ...     raise AzureLLMError("Azure endpoint not configured")
        ... except RuntimeError as exc:
        ...     print(exc)
        Azure endpoint not configured
    """


class AzureLLM(BaseLLM):
    """基于 httpx 的 Azure OpenAI Chat Completions 实现。

    职责：
        把 :class:`Message` 列表发到指定 deployment 端点，并解析成 :class:`ChatResponse`。

    设计原则：
        - **职责单一**：只处理"Azure 协议差异"，抽象层契约与 OpenAILLM 完全一致。
        - **配置解析显式化**：每个字段一条私有解析方法，回退链一眼可见。
        - **失败可诊断**：HTTP 错误体复用基类的四级解析，不把原始 JSON 全塞进异常。

    Attributes:
        api_key: 解析后的密钥（显式 → llm.api_key → AZURE_OPENAI_API_KEY）。
        azure_endpoint: 解析后的资源端点（显式 → llm.azure_endpoint → AZURE_OPENAI_ENDPOINT）。
        base_url: 与 ``azure_endpoint`` 同值的别名，便于按统一属性名读取端点。
        deployment_name: 部署名（决定 URL 路由，也是响应里的模型标识兜底）。
        api_version: API 版本，默认 ``2024-02-15-preview``。
        temperature: 默认采样温度。
        max_tokens: 默认生成长度上限。
        timeout: 单次请求超时（秒）。

    Example:
        >>> llm = AzureLLM(base_url="https://demo.openai.azure.com", api_key="k",
        ...                deployment_name="gpt-4o")  # 不发请求
        >>> llm.build_url().endswith("?api-version=2024-02-15-preview")
        True

    Note:
        构造期缺 endpoint / deployment / key 都会抛 ``ValueError``（工厂包成 RuntimeError）。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化 Azure 客户端配置（不发起任何网络请求）。

        Args:
            settings: 可选 Settings；None 时全部依赖显式参数与环境变量。
            api_key: 显式密钥，优先级最高。
            base_url: 显式 Azure 资源端点（本类的 base_url 与 azure_endpoint 等价）。
            model: 显式部署名；作为 deployment_name 的兜底来源之一。
            **kwargs: 支持 ``deployment_name`` / ``api_version`` / ``temperature`` /
                ``max_tokens`` / ``timeout``。

        Returns:
            None。

        Raises:
            ValueError: endpoint / deployment / API Key 任一解析不到时。

        Note:
            部署名解析链：kwargs 的 deployment_name → llm.deployment_name → 显式 model →
            llm.model。最后一项成立是因为 Azure 用户常把部署名起成与模型同名。
        """
        super().__init__(settings=settings, **kwargs)

        # Step 1: 取出 llm 段配置（可能为 None）。
        llm_settings = settings.llm if settings is not None else None

        # Step 2: API Key：显式 → yaml 的 llm.api_key → 环境变量 AZURE_OPENAI_API_KEY。
        self.api_key: str = self._resolve_api_key(api_key, llm_settings)

        # Step 3: 资源端点：显式 base_url → llm.azure_endpoint → 环境变量。
        self.azure_endpoint: str = self._resolve_endpoint(base_url, llm_settings)

        # Step 3b: base_url 与 azure_endpoint 在本类里是同一个值（Azure 的调用路径由 build_url
        #          补齐）。同时暴露两个名字，是为了让"按统一构造签名传 base_url、再按统一属性读
        #          base_url"的调用方与测试也能正常工作。
        self.base_url: str = self.azure_endpoint

        # Step 4: 部署名：kwargs → llm.deployment_name → 显式 model → llm.model。
        deployment = (
            kwargs.get("deployment_name")
            or (llm_settings.deployment_name if llm_settings is not None else None)
            or model
            or (llm_settings.model if llm_settings is not None else None)
        )
        if not deployment or not str(deployment).strip():
            raise ValueError(
                "Azure deployment name not found. Set 'llm.deployment_name' (or "
                "'llm.model') in config/settings.yaml, or pass deployment_name=... ."
            )
        self.deployment_name: str = str(deployment).strip()

        # Step 5: API 版本：显式 kwargs → yaml → 默认 2024-02-15-preview。
        self.api_version: str = str(
            kwargs.get("api_version")
            or (llm_settings.api_version if llm_settings is not None else None)
            or DEFAULT_API_VERSION
        )

        # Step 6: 采样参数（单次 chat 可覆盖）与超时。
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
        self.timeout: float = float(kwargs.get("timeout") or DEFAULT_TIMEOUT)

    def chat(
        self, messages: list[Message], trace: Any = None, **kwargs: Any
    ) -> ChatResponse:
        """向 Azure deployment 发起一次非流式 Chat Completions 请求。

        Args:
            messages: 非空消息列表；元素必须是 :class:`Message`。
            trace: 可选 ``TraceContext``；仅保留接口（埋点由调用方做）。
            **kwargs: 单次覆盖项：``temperature`` / ``max_tokens``；``model`` 被忽略
                （Azure 由 deployment 决定模型，无法按次切换）。

        Returns:
            :class:`ChatResponse`，``content`` 为生成文本。

        Raises:
            ValueError: messages 不合规，或覆盖参数类型非法时。
            AzureLLMError: 网络失败、HTTP 非 2xx、响应结构异常时。

        Note:
            与 OpenAILLM 的五步流程完全一致，唯一差异在 ``_build_payload`` 不含 model。
        """
        # Step 1: 前置校验。
        self.validate_messages(messages)

        # Step 2: 参数合成——model 不可按次覆盖（deployment 已固化在 URL 里）。
        temperature = resolve_temperature(kwargs.get("temperature"), self.temperature)
        max_tokens = resolve_max_tokens(kwargs.get("max_tokens"), self.max_tokens)

        # Step 3: 消息转 dict。
        payload_messages = [
            {"role": message.role, "content": message.content} for message in messages
        ]

        # Step 4: 单次 POST。
        response = self._call_api(payload_messages, temperature, max_tokens)

        # Step 5: 解析 choices[0].message.content。
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AzureLLMError(
                "Unexpected response format: missing 'choices[0].message.content'"
            ) from exc
        if not isinstance(content, str):
            raise AzureLLMError(
                "Unexpected response format: message content is not a string"
            )

        # Step 6: 组装返回值；响应没带 model 时用 deployment 名兜底（Azure 常不返回它）。
        return ChatResponse(
            content=content,
            model=str(response.get("model") or self.deployment_name),
            usage=extract_usage(response.get("usage")),
            raw_response=response,
        )

    def _resolve_api_key(self, explicit: str | None, llm_settings: Any) -> str:
        """按规格 8.1.3 的三级链解析 Azure API Key。

        Args:
            explicit: 构造函数传入的密钥。
            llm_settings: ``LLMSettings`` 实例或 None。

        Returns:
            非空密钥字符串。

        Raises:
            ValueError: 三级都为空时。

        Note:
            与 Vision 侧不同，文本侧**允许**回退 ``settings.llm.api_key``——这是规格表格的明确要求。
        """
        # Step 1: 显式参数。
        if explicit and str(explicit).strip():
            return str(explicit).strip()

        # Step 2: yaml 的 llm.api_key（空串视为未配置）。
        if (
            llm_settings is not None
            and getattr(llm_settings, "api_key", None)
            and str(llm_settings.api_key).strip()
        ):
            return str(llm_settings.api_key).strip()

        # Step 3: 环境变量 AZURE_OPENAI_API_KEY。
        env_key = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
        if env_key:
            return env_key

        # Step 4: 全部缺失 → 带修复指引。
        raise ValueError(
            "Azure OpenAI API key not found. Pass api_key=..., set 'llm.api_key' in "
            "config/settings.yaml, or export AZURE_OPENAI_API_KEY (e.g. in .env)."
        )

    def _resolve_endpoint(self, explicit: str | None, llm_settings: Any) -> str:
        """按"显式参数 → yaml → 环境变量"解析 Azure 资源端点。

        Args:
            explicit: 构造函数传入的 base_url（作为端点）。
            llm_settings: ``LLMSettings`` 实例或 None。

        Returns:
            不带尾部斜杠的端点，如 ``https://demo.openai.azure.com``。

        Raises:
            ValueError: 三级都为空时。

        Note:
            端点与 base_url 在本类中是同一个概念：Azure 的调用路径由 ``_build_url`` 补齐，
            所以配置里只写资源域名即可，不需要写成完整 URL。
        """
        # Step 1: 显式参数。
        if explicit and str(explicit).strip():
            return str(explicit).strip().rstrip("/")

        # Step 2: yaml 的 llm.azure_endpoint。
        endpoint = (
            getattr(llm_settings, "azure_endpoint", None) if llm_settings is not None else None
        )
        if endpoint and str(endpoint).strip():
            return str(endpoint).strip().rstrip("/")

        # Step 3: 环境变量 AZURE_OPENAI_ENDPOINT。
        env_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()
        if env_endpoint:
            return env_endpoint.rstrip("/")

        # Step 4: 全都没有 → 端点缺失比 Key 缺失更难察觉，错误信息必须点名字段。
        raise ValueError(
            "Azure OpenAI endpoint not found. Pass base_url=..., set "
            "'llm.azure_endpoint' in config/settings.yaml, or export "
            "AZURE_OPENAI_ENDPOINT (e.g. in .env)."
        )

    def build_url(self) -> str:
        """拼出本次请求的完整 URL（含 api-version 查询参数）。

        Args:
            无。

        Returns:
            形如 ``{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=...``。

        Raises:
            无。纯字符串拼接。

        Note:
            方法名不带下划线：测试与排障常需要直接打印 URL 来核对资源配置。
        """
        return (
            f"{self.azure_endpoint}/openai/deployments/{self.deployment_name}"
            f"/chat/completions?api-version={self.api_version}"
        )

    def _build_url(self) -> str:
        """``build_url`` 的私有别名（与其它三个文本实现的内部方法名对齐）。

        Args:
            无。

        Returns:
            与 :meth:`build_url` 完全相同的地址。

        Raises:
            无。

        Note:
            四个文本实现的"内部构造 URL"方法名统一为 ``_build_url``，便于按同一套方式做
            Provider 冒烟测试；Azure 的公开入口仍是 :meth:`build_url`（排障时直接调用）。
        """
        return self.build_url()

    def _build_headers(self) -> dict[str, str]:
        """构造 Azure 请求头（``api-key`` 而非 Bearer）。

        Args:
            无。

        Returns:
            请求头字典。

        Raises:
            无。

        Note:
            Azure 不接受 ``Authorization: Bearer``（那会走到 OpenAI 官方协议分支），
            因此这里**只**放 ``api-key``。
        """
        return {"Content-Type": "application/json", "api-key": self.api_key}

    def _build_payload(
        self, messages: list[dict[str, Any]], temperature: float, max_tokens: int
    ) -> dict[str, Any]:
        """构造 Azure Chat Completions 请求体（**不含 model**）。

        Args:
            messages: ``{"role","content"}`` 消息列表。
            temperature: 采样温度。
            max_tokens: 生成长度上限。

        Returns:
            请求体字典。

        Raises:
            无。

        Note:
            不含 ``model`` 是规格 8.1.3 的明确要求：deployment 已经决定模型，
            多传一个 model 字段会被 Azure 判为非法请求。
        """
        return {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

    def _call_api(
        self, messages: list[dict[str, Any]], temperature: float, max_tokens: int
    ) -> dict[str, Any]:
        """执行单次 HTTP POST 并返回解析后的 JSON。

        Args:
            messages: ``{"role","content"}`` 消息列表。
            temperature: 采样温度。
            max_tokens: 生成长度上限。

        Returns:
            响应 JSON 反序列化后的 dict。

        Raises:
            AzureLLMError: httpx 缺失、网络错误、HTTP 非 2xx、响应不是合法 JSON 对象时。

        Note:
            URL 由 :meth:`build_url` 单独提供（公开方法），便于测试与排障直接核对。
        """
        # Step 1: 延迟导入 httpx。
        try:
            import httpx
        except ImportError as exc:
            raise AzureLLMError(
                "The 'httpx' package is required for AzureLLM. Install it with "
                "`uv pip install httpx` (or `pip install httpx`)."
            ) from exc

        # Step 2: 组装请求三要素。
        url = self.build_url()
        headers = self._build_headers()
        payload = self._build_payload(messages, temperature, max_tokens)

        # Step 3: 单次 POST，不重试。
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.RequestError as exc:
            raise AzureLLMError(
                f"Failed to reach Azure OpenAI endpoint {self.azure_endpoint}: {exc}"
            ) from exc

        # Step 4: 非 2xx → 四级规则解析错误体。
        if response.status_code >= 400:
            raise AzureLLMError(
                f"Azure OpenAI API returned HTTP {response.status_code}: "
                f"{self._parse_error_response(response)}"
            )

        # Step 5: 解析 JSON 并确保顶层是对象。
        try:
            data = response.json()
        except ValueError as exc:
            raise AzureLLMError(
                "Unexpected response format: response body is not valid JSON"
            ) from exc
        if not isinstance(data, dict):
            raise AzureLLMError(
                "Unexpected response format: top-level JSON is not an object"
            )

        return data
