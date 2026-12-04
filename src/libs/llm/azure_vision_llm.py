"""Azure OpenAI Vision LLM 实现（requests 直连，deployment 路由）。

为什么存在这个模块
------------------
Azure 的多模态端点同样是 deployment 路由（``{endpoint}/openai/deployments/{deployment}
/chat/completions?api-version=...``）、``api-key`` 鉴权、请求体不含 model。图片传递形态与
OpenAI 一致（data URL 内嵌），但传输栈按规格要求换成 ``requests``：
**本类是全库唯一使用 requests 的类**（规格 8.1.4），这样"某处 requests 调用"能立刻被定位。

它在流水线中的位置
-----------------
    ImageStorage → ImageCaptioner → BaseVisionLLM.chat_with_image
        └── AzureVisionLLM._call_api ──requests──> Azure deployment 端点

设计原则：
- **deployment 是唯一模型标识**：URL 路由由它决定，payload 里不出现 model。
- **Key 不回退 llm 段**：显式 → vision.api_key → ``AZURE_OPENAI_API_KEY``；文本侧 Key
  与视觉侧 Key 常常分属不同资源，串用只会得到 401（规格 8.1.4 明确要求）。
- **失败统一封装**：requests 的 HTTPError / ConnectionError / JSON 解码错误全部转成
  :class:`AzureVisionLLMError`，调用方按图粒度降级。

注意事项：
- deployment 的赋值是**两级**的：先显式参数与 vision 段，再用模型名兜底，**以最终一级为准**
  （规格 8.9-2 的既定行为，不要"顺手"合并成一行）。
- ``api_version`` 默认 ``2024-02-15-preview``（Vision 侧与文本 LLM 一致）。
- 相对路径的图片同样经 ``resolve_path`` 解析，不受进程 CWD 影响。
"""

from __future__ import annotations

import os
from typing import Any

import requests

from src.core.settings import Settings
from src.libs.llm.base_llm import (
    BaseLLM,
    ChatResponse,
    Message,
    extract_usage,
    resolve_max_tokens,
    resolve_temperature,
)
from src.libs.llm.base_vision_llm import (
    DEFAULT_MAX_IMAGE_SIZE,
    BaseVisionLLM,
    ImageInput,
    build_image_message_content,
    resize_image_if_needed,
)

# Azure 视觉侧默认 API 版本（与文本 LLM 侧保持一致）。
DEFAULT_API_VERSION = "2024-02-15-preview"

# 视觉场景兜底采样参数（与 OpenAI Vision 保持一致）。
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 1024

# requests.post 的超时（秒）：图片上传 + 多模态推理，60s 与其它实现对齐。
DEFAULT_TIMEOUT = 60.0


class AzureVisionLLMError(RuntimeError):
    """Azure Vision LLM 调用失败。

    职责：
        统一封装 endpoint / deployment / key 缺失、HTTP 非 2xx、图片编码失败与响应结构异常。

    设计原则：
        继承 ``RuntimeError``，与 OpenAI Vision 的异常语义一致；ImageCaptioner 只需
        ``except RuntimeError``（或本类）即可跳过该图。

    Example:
        >>> try:
        ...     raise AzureVisionLLMError("Azure vision endpoint not found")
        ... except RuntimeError as exc:
        ...     print(exc)
        Azure vision endpoint not found
    """


class AzureVisionLLM(BaseVisionLLM):
    """基于 requests 的 Azure OpenAI Vision 实现。

    职责：
        把"文本指令 + 一张图片"发到指定 deployment，返回图片描述。

    设计原则：
        - **协议差异集中**：deployment 路由、api-key 头、无 model 请求体、requests 传输，
          四件事只出现在本类，不影响其它 Provider。
        - **构造期 fail-fast**：endpoint / deployment / key 缺失立即抛 ``ValueError``，
          不要等到第一次打标才发现配置写错。
        - **图片处理复用基类**：压缩与 base64 归一化与 OpenAI 侧完全相同，避免两份实现漂移。

    Attributes:
        api_key: 密钥（显式 → vision.api_key → AZURE_OPENAI_API_KEY）。
        azure_endpoint: 资源端点（显式 → vision → 环境变量 → llm.azure_endpoint）。
        base_url: 与 ``azure_endpoint`` 同值的别名，便于按统一属性名读取端点。
        deployment_name: 部署名（URL 路由 + 响应模型标识兜底）。
        api_version: API 版本（默认 2024-02-15-preview）。
        model: 同 deployment_name，便于上层统一读 ``model``。
        temperature: 采样温度（只来自 settings.llm，规格 8.9-1）。
        max_tokens: 生成长度上限（同样只来自 settings.llm）。
        max_image_size: 送模型前最大边长（显式 → vision.max_image_size → 2048）。
        timeout: requests 超时（秒）。

    Example:
        >>> llm = AzureVisionLLM(base_url="https://demo.openai.azure.com", api_key="k",
        ...                      deployment_name="gpt-4o")  # 不发请求
        >>> llm.deployment_name
        'gpt-4o'

    Note:
        本类没有 OpenAI 兼容模式：它**只**说 Azure 协议，因此不需要 api_version 探测逻辑。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_image_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化 Azure Vision 客户端配置（不发起任何网络请求）。

        Args:
            settings: 可选 Settings；None 时全部依赖显式参数与环境变量。
            api_key: 显式密钥，优先级最高。
            base_url: 显式 Azure 资源端点（本类的 base_url 与 azure_endpoint 等价）。
            model: 显式部署名兜底来源之一（层级低于 deployment_name）。
            max_image_size: 显式最大边长；None 时走 vision 段与默认值。
            **kwargs: 支持 ``deployment_name`` / ``api_version`` / ``timeout``。

        Returns:
            None。

        Raises:
            ValueError: API Key / endpoint / deployment 任一解析不到时。

        Note:
            Key 链**不**回退 ``settings.llm.api_key``；endpoint 链**会**回退
            ``settings.llm.azure_endpoint``——两处差异都来自规格 8.1.4 的表格，不是笔误。
        """
        super().__init__(settings=settings, max_image_size=max_image_size, **kwargs)

        # Step 1: 取出 vision / llm 两段配置（vision 段可整段缺省）。
        vision_settings = settings.vision_llm if settings is not None else None
        llm_settings = settings.llm if settings is not None else None

        # Step 2: deployment 第一级——显式 kwargs 的 deployment_name → 显式 model 参数 →
        #         vision 段的 deployment_name（Azure 部署名优先于模型名）。
        deployment = str(kwargs.get("deployment_name") or "").strip()
        if not deployment and model and str(model).strip():
            deployment = str(model).strip()
        if not deployment and vision_settings is not None and vision_settings.deployment_name:
            deployment = str(vision_settings.deployment_name).strip()

        # Step 3: deployment 第二级（**以最终一级为准**，规格 8.9-2）——用模型名兜底：
        #         vision.model → llm.model。Azure 用户常把部署名起成与模型同名。
        deployment = (
            deployment
            or (str(vision_settings.model).strip() if vision_settings is not None else "")
            or (str(llm_settings.model).strip() if llm_settings is not None else "")
        )
        if not deployment:
            raise ValueError(
                "Azure vision deployment name not found. Set 'vision_llm.deployment_name' "
                "(or 'vision_llm.model') in config/settings.yaml, or pass "
                "deployment_name=/model=... ."
            )

        # Step 4: 部署名同时充当"模型标识"：URL 用它路由，ChatResponse.model 也用它兜底。
        self.deployment_name: str = deployment
        self.model: str = deployment

        # Step 5: API Key：显式 → vision.api_key → AZURE_OPENAI_API_KEY（**不**回退 llm.api_key）。
        self.api_key: str = self._resolve_api_key(api_key, vision_settings)

        # Step 6: 端点：显式 base_url → vision.azure_endpoint → 环境变量 → llm.azure_endpoint。
        self.azure_endpoint: str = self._resolve_endpoint(
            base_url, vision_settings, llm_settings
        )

        # Step 6b: base_url 与 azure_endpoint 同值（与父类/其它 Provider 的属性名对齐，
        #          方便按统一接口读取端点；Azure 的调用路径仍由 build_url 补齐）。
        self.base_url: str = self.azure_endpoint

        # Step 7: API 版本：显式 kwargs → vision → llm → 默认 2024-02-15-preview。
        self.api_version: str = str(
            kwargs.get("api_version")
            or (vision_settings.api_version if vision_settings is not None else None)
            or (llm_settings.api_version if llm_settings is not None else None)
            or DEFAULT_API_VERSION
        )

        # Step 8: temperature / max_tokens **只**从 settings.llm 读取（规格 8.9-1）。
        self.temperature: float = (
            llm_settings.temperature if llm_settings is not None else DEFAULT_TEMPERATURE
        )
        self.max_tokens: int = (
            llm_settings.max_tokens if llm_settings is not None else DEFAULT_MAX_TOKENS
        )

        # Step 9: 压缩上限：显式 → vision.max_image_size → 2048。
        self.max_image_size = (
            max_image_size
            or (vision_settings.max_image_size if vision_settings is not None else None)
            or DEFAULT_MAX_IMAGE_SIZE
        )

        # Step 10: 超时（requests.post 的 timeout 参数）。
        self.timeout: float = float(kwargs.get("timeout") or DEFAULT_TIMEOUT)

    def chat_with_image(
        self,
        text: str,
        image: ImageInput,
        messages: list[Message] | None = None,
        trace: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """把"文本指令 + 一张图片"发给 Azure deployment。

        Args:
            text: 打标/提问指令，不能为空。
            image: 图片输入（path / data / base64 三选一）。
            messages: 可选历史消息；None 或空列表表示只有本轮图文。
            trace: 可选 ``TraceContext``；仅保留接口（埋点由调用方做）。
            **kwargs: 单次覆盖项：``temperature`` / ``max_tokens``。

        Returns:
            :class:`ChatResponse`，``content`` 为模型对图片的描述文本。

        Raises:
            ValueError: text / image / 历史消息不合规时。
            AzureVisionLLMError: 图片编码失败、网络失败、HTTP 非 2xx、响应结构异常时。

        Note:
            与 OpenAI 侧唯一的结构差异在 ``_build_payload``（不含 model）与传输栈（requests）。
        """
        # Step 1: 校验文本、图片与可选历史消息（历史消息复用 BaseLLM 的规则）。
        self.validate_text(text)
        self.validate_image(image)
        if messages:
            BaseLLM.validate_messages(messages)

        # Step 2: 预处理（与 OpenAI 侧完全相同的等比压缩策略；base64 源跳过）。
        processed_image = self.preprocess_image(image, self.max_image_size)

        # Step 3: 归一化成 base64 并组装 data URL 内容列表。
        image_base64 = self._get_image_base64(processed_image)
        user_content = build_image_message_content(
            text, image_base64, processed_image.mime_type
        )

        # Step 4: 历史消息在前、本轮图文在后。
        payload_messages: list[dict[str, Any]] = [
            {"role": message.role, "content": message.content}
            for message in (messages or [])
        ]
        payload_messages.append({"role": "user", "content": user_content})

        # Step 5: 参数合成（model 不可按次覆盖：deployment 已固化在 URL 中）。
        temperature = resolve_temperature(kwargs.get("temperature"), self.temperature)
        max_tokens = resolve_max_tokens(kwargs.get("max_tokens"), self.max_tokens)

        # Step 6: 单次 POST。
        response = self._call_api(payload_messages, temperature, max_tokens)

        # Step 7: 解析 choices[0].message.content。
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AzureVisionLLMError(
                "Unexpected response format: missing 'choices[0].message.content'"
            ) from exc
        if not isinstance(content, str):
            raise AzureVisionLLMError(
                "Unexpected response format: message content is not a string"
            )

        # Step 8: 组装返回值；Azure 常不返回 model，用 deployment 名兜底。
        return ChatResponse(
            content=content,
            model=str(response.get("model") or self.deployment_name),
            usage=extract_usage(response.get("usage")),
            raw_response=response,
        )

    def preprocess_image(
        self, image: ImageInput, max_size: int | None = None
    ) -> ImageInput:
        """按最大边长等比压缩图片（与 OpenAI Vision 同一策略）。

        Args:
            image: 原始图片输入。
            max_size: 最大边长；None 表示用实例的 ``max_image_size``。

        Returns:
            压缩后的 :class:`ImageInput`；未触发缩放或失败时返回原对象。

        Raises:
            ValueError: ``image`` 不合法时。

        Note:
            复用共享的 ``resize_image_if_needed``：两家模型的图片上限要求相同，
            没必要维护两份 PIL 调用。
        """
        # Step 1: 统一校验，坏输入在这里就变成清晰的值错误。
        self.validate_image(image)

        # Step 2: 解析上限；非正值视为不压缩。
        limit = max_size if max_size is not None else self.max_image_size
        if limit is None or int(limit) <= 0:
            return image

        # Step 3: 交给共享缩放工具（PIL 延迟导入、失败静默降级）。
        return resize_image_if_needed(image, int(limit))

    def _resolve_api_key(self, explicit: str | None, vision_settings: Any) -> str:
        """按规格 8.1.4 的三级链解析 Azure Vision API Key。

        Args:
            explicit: 构造函数传入的密钥。
            vision_settings: ``VisionLLMSettings`` 或 None。

        Returns:
            非空密钥字符串。

        Raises:
            ValueError: 三级都为空时。

        Note:
            **不回退** ``settings.llm.api_key``：Azure 资源常按服务分开授权，
            串用 Key 会让 401 的根因难以定位。
        """
        # Step 1: 显式参数。
        if explicit and str(explicit).strip():
            return str(explicit).strip()

        # Step 2: vision 段自己的 Key。
        vision_key = (
            getattr(vision_settings, "api_key", None) if vision_settings is not None else None
        )
        if vision_key and str(vision_key).strip():
            return str(vision_key).strip()

        # Step 3: 环境变量 AZURE_OPENAI_API_KEY。
        env_key = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
        if env_key:
            return env_key

        # Step 4: 全部缺失 → 带修复指引。
        raise ValueError(
            "Azure vision API key not found. Pass api_key=..., set 'vision_llm.api_key' "
            "in config/settings.yaml, or export AZURE_OPENAI_API_KEY (e.g. in .env)."
        )

    def _resolve_endpoint(
        self,
        explicit: str | None,
        vision_settings: Any,
        llm_settings: Any,
    ) -> str:
        """按四级链解析 Azure 资源端点。

        Args:
            explicit: 构造函数传入的 base_url（作为端点）。
            vision_settings: ``VisionLLMSettings`` 或 None。
            llm_settings: ``LLMSettings`` 或 None。

        Returns:
            不带尾部斜杠的端点。

        Raises:
            ValueError: 四级都为空时。

        Note:
            与 Key 链不同，endpoint 允许回退 ``settings.llm.azure_endpoint``：
            同一资源端点通常被文本与视觉共用，规格 8.1.4 明确允许。
        """
        # Step 1: 显式参数。
        if explicit and str(explicit).strip():
            return str(explicit).strip().rstrip("/")

        # Step 2: vision 段的 azure_endpoint。
        vision_endpoint = (
            getattr(vision_settings, "azure_endpoint", None)
            if vision_settings is not None
            else None
        )
        if vision_endpoint and str(vision_endpoint).strip():
            return str(vision_endpoint).strip().rstrip("/")

        # Step 3: 环境变量。
        env_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()
        if env_endpoint:
            return env_endpoint.rstrip("/")

        # Step 4: 最后回退 llm 段的端点（同一 Azure 资源的常见复用）。
        llm_endpoint = (
            getattr(llm_settings, "azure_endpoint", None) if llm_settings is not None else None
        )
        if llm_endpoint and str(llm_endpoint).strip():
            return str(llm_endpoint).strip().rstrip("/")

        # Step 5: 全都没有 → 端点缺失无法拼 URL。
        raise ValueError(
            "Azure vision endpoint not found. Pass base_url=..., set "
            "'vision_llm.azure_endpoint' in config/settings.yaml, or export "
            "AZURE_OPENAI_ENDPOINT (e.g. in .env)."
        )

    def build_url(self) -> str:
        """拼出本次请求的完整 URL（deployment 路由 + api-version）。

        Args:
            无。

        Returns:
            形如 ``{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=...``。

        Raises:
            无。

        Note:
            公开方法（无下划线）：排障时直接打印它核对 deployment 是否配错，比翻代码快。
        """
        return (
            f"{self.azure_endpoint}/openai/deployments/{self.deployment_name}"
            f"/chat/completions?api-version={self.api_version}"
        )

    def _build_url(self) -> str:
        """``build_url`` 的私有别名（与父类 OpenAIVisionLLM 的内部方法名对齐）。

        Args:
            无。

        Returns:
            与 :meth:`build_url` 完全相同的地址。

        Raises:
            无。

        Note:
            三个 Vision 实现的内部构造方法统一为 ``_build_url``，便于用同一套方式做冒烟测试；
            公开入口仍是 :meth:`build_url`。
        """
        return self.build_url()

    def _build_headers(self) -> dict[str, str]:
        """构造 Azure 请求头（``api-key``）。

        Args:
            无。

        Returns:
            请求头字典。

        Raises:
            无。
        """
        return {"Content-Type": "application/json", "api-key": self.api_key}

    def _build_payload(
        self, messages: list[dict[str, Any]], temperature: float, max_tokens: int
    ) -> dict[str, Any]:
        """构造 Azure Vision 请求体（**不含 model**）。

        Args:
            messages: 消息列表；user 消息 content 为内容块列表。
            temperature: 采样温度。
            max_tokens: 生成长度上限。

        Returns:
            请求体字典。

        Raises:
            无。

        Note:
            deployment 已决定模型，多传 model 会被 Azure 判为非法（规格 8.1.3 的同样约束）。
        """
        return {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

    def _call_api(
        self, messages: list[dict[str, Any]], temperature: float, max_tokens: int
    ) -> dict[str, Any]:
        """用 requests 执行单次 POST 并返回解析后的 JSON。

        Args:
            messages: 消息列表（含图文内容块）。
            temperature: 采样温度。
            max_tokens: 生成长度上限。

        Returns:
            响应 JSON 反序列化后的 dict。

        Raises:
            AzureVisionLLMError: 连接失败、HTTP 非 2xx、响应不是合法 JSON 对象时。

        Note:
            **全库唯一使用 requests 的类**（规格 8.1.4）：``raise_for_status()`` 把 4xx/5xx
            统一转成 ``HTTPError``，再用继承来的四级规则解析错误体。
        """
        # Step 1: 组装请求三要素。
        url = self.build_url()
        headers = self._build_headers()
        payload = self._build_payload(messages, temperature, max_tokens)

        # Step 2: requests.post + raise_for_status；超时统一 60s。
        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=self.timeout
            )
            response.raise_for_status()
        except requests.HTTPError as exc:
            # Step 2a: 4xx/5xx——优先用错误体里的 message，其次退回响应文本。
            error_response = exc.response
            detail = (
                self._parse_error_response(error_response)
                if error_response is not None
                else "Unknown error"
            )
            status = getattr(error_response, "status_code", "unknown")
            raise AzureVisionLLMError(
                f"Azure vision API returned HTTP {status}: {detail}"
            ) from exc
        except requests.RequestException as exc:
            # Step 2b: 连接/超时类错误——带上端点，便于确认网络与资源名。
            raise AzureVisionLLMError(
                f"Failed to reach Azure vision endpoint {self.azure_endpoint}: {exc}"
            ) from exc

        # Step 3: 解析 JSON 并确保顶层是对象（网关偶尔返回 HTML 错误页）。
        try:
            data = response.json()
        except ValueError as exc:
            raise AzureVisionLLMError(
                "Unexpected response format: response body is not valid JSON"
            ) from exc
        if not isinstance(data, dict):
            raise AzureVisionLLMError(
                "Unexpected response format: top-level JSON is not an object"
            )

        return data
