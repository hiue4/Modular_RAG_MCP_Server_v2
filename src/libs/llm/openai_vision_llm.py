"""OpenAI Vision LLM 实现（httpx 直连，data URL 内嵌图片，含 Azure 兼容模式）。

为什么存在这个模块
------------------
ImageCaptioner 需要把图片变成一句可检索的描述。与文本 LLM 不同，多模态请求的 user 消息
``content`` 是**列表**（文本块 + image_url 块），图片以 data URL 内嵌 base64 传输——
本地优先部署时模型服务访问不到我们的内网路径，只能把字节随请求带走。

它在流水线中的位置
-----------------
    ImageStorage（图片落盘）→ ImageCaptioner → BaseVisionLLM.chat_with_image
        └── OpenAIVisionLLM._call_api ──httpx──> {base_url}/chat/completions

设计原则：
- **图片归一化前置**：``ImageInput`` 的三种来源在这里统一成 base64，Provider 只关心"怎么发"。
- **压缩是"够用就好"**：宽高均超限才等比缩放，保留原格式；PIL 缺失或解码失败静默跳过。
  打标是增强能力，不能因为一张坏图阻断整份文档的摄取。
- **Azure 自动兼容**：命中 ``azure_endpoint`` 就改走 deployment 路由与 ``api-key`` 头；
  ``DeepSeekVisionLLM`` 正是通过"总是显式传 base_url"来避免误入这个分支。

注意事项：
- **temperature / max_tokens 只从 settings.llm 读取**（规格 8.9-1）：vision 段不覆盖它们。
  这是有意的设计取舍，不要"顺手"改成 vision 优先。
- 压缩后**沿用入参 mime_type**（规格 8.9-4），不做二次探测。
- ``base64`` 来源跳过预处理：调用方已经自行编码，重新解码再编码只会引入不确定性。
- 子类通过覆盖 ``_error_cls`` 即可让父类抛出的异常变成自己的专属类型（DeepSeek 就这么做）。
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
from src.libs.llm.base_vision_llm import (
    DEFAULT_MAX_IMAGE_SIZE,
    BaseVisionLLM,
    ImageInput,
    build_image_message_content,
    resize_image_if_needed,
)

# 官方端点与模型兜底值；显式参数、yaml、环境变量都没有时才会用到。
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o"
DEFAULT_API_VERSION = "2024-02-15-preview"

# 视觉场景的兜底采样参数：打标这类任务不需要长输出，1024 足够且更省 token。
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 1024

# 单次请求超时（秒）：图片上传 + 多模态推理比纯文本慢，但仍沿用 60s。
DEFAULT_TIMEOUT = 60.0


class OpenAIVisionLLMError(RuntimeError):
    """OpenAI Vision LLM 调用失败。

    职责：
        统一封装网络故障、HTTP 非 2xx、图片编码失败、响应结构异常，
        让 ImageCaptioner 可以用一个 ``except`` 完成"跳过该图、继续处理下一张"的降级。

    设计原则：
        继承 ``RuntimeError``；``DeepSeekVisionLLMError`` 继承本类，便于"捕获所有 OpenAI 系
        Vision 故障"的写法。

    Example:
        >>> try:
        ...     raise OpenAIVisionLLMError("HTTP 400: image too large")
        ... except RuntimeError as exc:
        ...     print(exc)
        HTTP 400: image too large
    """


class OpenAIVisionLLM(BaseVisionLLM):
    """基于 httpx 的 OpenAI 多模态（Vision）实现。

    职责：
        把"文本指令 + 一张图片"发到 Chat Completions 端点，返回图片描述。

    设计原则：
        - **构造期完成全部解析**：模型 / 密钥 / 端点 / 压缩上限一次性定好，``chat_with_image``
          只做校验、编码、发送、解析四件事。
        - **失败可降级**：所有异常都是 ``OpenAIVisionLLMError``，调用方按图粒度跳过即可。
        - **配置解析链显式**：每条链一个私有方法/一段注释，回退顺序与规格表格逐行对应。

    Attributes:
        api_key: 密钥（显式 → vision.api_key → llm.api_key → OPENAI_API_KEY）。
        base_url: 端点（显式 → Azure 兼容分支 → 官方默认）。
        api_version: Azure 兼容模式下的 API 版本；标准模式为 None。
        model: 模型名（显式 → vision.deployment_name → vision.model → llm.model）。
        temperature: 采样温度（**只**来自 settings.llm，规格 8.9-1）。
        max_tokens: 生成长度上限（同样只来自 settings.llm）。
        max_image_size: 送模型前的最大边长（显式 → vision.max_image_size → 2048）。
        timeout: 单次请求超时（秒）。

    Example:
        >>> llm = OpenAIVisionLLM(api_key="sk-test", model="gpt-4o")  # 不发请求
        >>> llm.max_image_size
        2048
        >>> llm.preprocess_image(ImageInput(data=b"not-a-real-image")).data
        b'not-a-real-image'

    Note:
        ``OpenAIVisionLLMError`` 之外没有别的异常类型：``ValueError`` 只用于参数校验失败。
    """

    # 子类覆盖此属性即可让父类抛出的异常变成自己的专属类型（DeepSeekVisionLLM 利用它）。
    _error_cls: type[OpenAIVisionLLMError] = OpenAIVisionLLMError

    def __init__(
        self,
        settings: Settings | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_image_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化 Vision 客户端配置（不发起任何网络请求）。

        Args:
            settings: 可选 Settings；None 时全部依赖显式参数与环境变量。
            api_key: 显式密钥，优先级最高。
            base_url: 显式端点；None 时按"Azure 兼容 → 官方默认"解析。
            model: 显式模型名/部署名；None 时走 vision → llm 的回退链。
            max_image_size: 显式最大边长；None 时取 ``vision.max_image_size``，再退到 2048。
            **kwargs: 支持 ``api_version`` / ``timeout``。

        Returns:
            None。

        Raises:
            ValueError: 四级密钥链都取不到 Key 时。

        Note:
            规格 8.1.4：Azure 兼容检测"先查 vision 段，再回退 llm 段"的 ``azure_endpoint``。
        """
        super().__init__(settings=settings, max_image_size=max_image_size, **kwargs)

        # Step 1: 取出 vision / llm 两段配置（vision 段可整段缺省，因此处处判空）。
        vision_settings = settings.vision_llm if settings is not None else None
        llm_settings = settings.llm if settings is not None else None

        # Step 2: 模型：显式 → vision.deployment_name → vision.model → llm.model → 默认。
        #         Azure 兼容场景下 deployment_name 才是真正决定 URL 的部署名，故排在最前。
        self.model: str = (
            model
            or (vision_settings.deployment_name if vision_settings is not None else None)
            or (vision_settings.model if vision_settings is not None else None)
            or (llm_settings.model if llm_settings is not None else None)
            or DEFAULT_MODEL
        )

        # Step 3: temperature / max_tokens **只**从 settings.llm 读取（规格 8.9-1，有意为之）。
        self.temperature: float = (
            llm_settings.temperature if llm_settings is not None else DEFAULT_TEMPERATURE
        )
        self.max_tokens: int = (
            llm_settings.max_tokens if llm_settings is not None else DEFAULT_MAX_TOKENS
        )

        # Step 4: 压缩上限：显式 → vision.max_image_size → 2048。
        self.max_image_size = (
            max_image_size
            or (vision_settings.max_image_size if vision_settings is not None else None)
            or DEFAULT_MAX_IMAGE_SIZE
        )

        # Step 5: API Key 四级回退：显式 → vision.api_key → llm.api_key → OPENAI_API_KEY。
        self.api_key: str = self._resolve_api_key(api_key, vision_settings, llm_settings)

        # Step 6: Azure 兼容检测——先查 vision 段，再回退 llm 段（规格 8.1.4）。
        azure_endpoint = (
            vision_settings.azure_endpoint if vision_settings is not None else None
        ) or (llm_settings.azure_endpoint if llm_settings is not None else None)

        # Step 7: api_version 同样两级回退，供 Azure 分支拼查询参数。
        api_version = (
            kwargs.get("api_version")
            or (vision_settings.api_version if vision_settings is not None else None)
            or (llm_settings.api_version if llm_settings is not None else None)
        )

        # Step 8: 端点：显式 → Azure 分支（endpoint + deployment）→ 官方默认。
        self.base_url: str
        azure_mode = False
        if base_url and str(base_url).strip():
            # 显式给了 base_url 就不进 Azure 分支——这也是 DeepSeek 子类避开兼容模式的手段。
            self.base_url = str(base_url).strip().rstrip("/")
        elif azure_endpoint and str(azure_endpoint).strip():
            azure_mode = True
            self.base_url = (
                f"{str(azure_endpoint).strip().rstrip('/')}/openai/deployments/{self.model}"
            )
        else:
            self.base_url = DEFAULT_BASE_URL

        # Step 9: Azure 模式下 api_version 不能为空（否则 URL 缺查询参数会被网关拒绝）。
        if not api_version and azure_mode:
            api_version = DEFAULT_API_VERSION
        self.api_version: str | None = api_version

        # Step 10: 命中 Azure 端点或显式 api_version → 使用 api-key 头 + 查询参数。
        self._azure_mode: bool = azure_mode or bool(self.api_version)

        # Step 11: 超时（秒）。
        self.timeout: float = float(kwargs.get("timeout") or DEFAULT_TIMEOUT)

    def chat_with_image(
        self,
        text: str,
        image: ImageInput,
        messages: list[Message] | None = None,
        trace: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """把"文本指令 + 一张图片"发给多模态模型。

        Args:
            text: 打标/提问指令，不能为空。
            image: 图片输入（path / data / base64 三选一）。
            messages: 可选历史消息；None 或空列表表示只有本轮图文。
            trace: 可选 ``TraceContext``；仅保留接口（埋点由调用方做）。
            **kwargs: 单次覆盖项：``temperature`` / ``max_tokens`` / ``model``。

        Returns:
            :class:`ChatResponse`，``content`` 为模型对图片的描述文本。

        Raises:
            ValueError: text / image / 历史消息不合规时。
            OpenAIVisionLLMError: 图片编码失败、网络失败、HTTP 非 2xx、响应结构异常时。

        Note:
            图片块固定以 data URL 形式内嵌（规格 8.1.4），不依赖任何外部可访问 URL。
        """
        # Step 1: 校验文本与图片；历史消息复用 BaseLLM 的规则（非空才校验）。
        #         复用而不是重写一份，是为了让两条链路的 role/content 规则永远一致。
        self.validate_text(text)
        self.validate_image(image)
        if messages:
            BaseLLM.validate_messages(messages)

        # Step 2: 预处理（本类覆写为按最长边等比压缩；base64 源自动跳过）。
        processed_image = self.preprocess_image(image, self.max_image_size)

        # Step 3: 编码成 base64 并组装 data URL 形式的内容列表。
        image_base64 = self._get_image_base64(processed_image)
        user_content = build_image_message_content(
            text, image_base64, processed_image.mime_type
        )

        # Step 4: 历史消息在前、本轮图文在后，保证多轮语义顺序正确。
        payload_messages: list[dict[str, Any]] = [
            {"role": message.role, "content": message.content}
            for message in (messages or [])
        ]
        payload_messages.append({"role": "user", "content": user_content})

        # Step 5: 参数合成（默认值来自 settings.llm；vision 段不覆盖，规格 8.9-1）。
        model = str(kwargs.get("model") or self.model)
        temperature = resolve_temperature(kwargs.get("temperature"), self.temperature)
        max_tokens = resolve_max_tokens(kwargs.get("max_tokens"), self.max_tokens)

        # Step 6: 单次 POST。
        response = self._call_api(payload_messages, model, temperature, max_tokens)

        # Step 7: 解析 choices[0].message.content；用 self._error_cls 让子类抛自己的异常。
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise self._error_cls(
                "Unexpected response format: missing 'choices[0].message.content'"
            ) from exc
        if not isinstance(content, str):
            raise self._error_cls(
                "Unexpected response format: message content is not a string"
            )

        # Step 8: 组装返回值。
        return ChatResponse(
            content=content,
            model=str(response.get("model") or model),
            usage=extract_usage(response.get("usage")),
            raw_response=response,
        )

    def preprocess_image(
        self, image: ImageInput, max_size: int | None = None
    ) -> ImageInput:
        """按最大边长等比压缩图片（PIL 缺失或失败时原样返回）。

        Args:
            image: 原始图片输入。
            max_size: 最大边长；None 表示用实例的 ``max_image_size``。

        Returns:
            压缩后的 :class:`ImageInput`（``data`` 来源，沿用入参 mime_type）；
            未触发缩放或失败时返回原对象。

        Raises:
            ValueError: ``image`` 不合法时。

        Note:
            规格 8.1.4：只有**宽高均**超限才缩放，且用 LANCZOS 等比缩小、保留原格式。
            ``base64`` 来源跳过预处理——无法在不重新编码的前提下压缩它。
        """
        # Step 1: 统一校验，避免坏输入进入 PIL 分支后抛出一堆底层异常。
        self.validate_image(image)

        # Step 2: 解析上限；非正值视为"不压缩"（配置写错时不至于把图压成 1px）。
        limit = max_size if max_size is not None else self.max_image_size
        if limit is None or int(limit) <= 0:
            return image

        # Step 3: 交给共享的缩放工具（PIL 延迟导入、失败静默降级都在里面）。
        return resize_image_if_needed(image, int(limit))

    def _resolve_api_key(
        self,
        explicit: str | None,
        vision_settings: Any,
        llm_settings: Any,
    ) -> str:
        """按四级链解析 Vision API Key。

        Args:
            explicit: 构造函数传入的密钥。
            vision_settings: ``VisionLLMSettings`` 或 None。
            llm_settings: ``LLMSettings`` 或 None。

        Returns:
            非空密钥字符串。

        Raises:
            ValueError: 四级都为空时。

        Note:
            Vision 段允许回退 ``settings.llm.api_key``（规格 8.1.4）；这与 Azure Vision 不同，
            后者刻意不回退 llm 段（见 :class:`AzureVisionLLM`）。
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

        # Step 3: 回退文本 LLM 的 Key（同一账号开通了多模态时很常见）。
        llm_key = (
            getattr(llm_settings, "api_key", None) if llm_settings is not None else None
        )
        if llm_key and str(llm_key).strip():
            return str(llm_key).strip()

        # Step 4: 环境变量。
        env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_key:
            return env_key

        # Step 5: 全部缺失 → 带修复指引。
        raise ValueError(
            "OpenAI Vision API key not found. Pass api_key=..., set 'vision_llm.api_key' "
            "or 'llm.api_key' in config/settings.yaml, or export OPENAI_API_KEY (e.g. in .env)."
        )

    def _build_url(self) -> str:
        """拼出本次请求的完整 URL（Azure 模式下带 api-version）。

        Args:
            无。

        Returns:
            完整 URL 字符串。

        Raises:
            无。
        """
        url = f"{self.base_url}/chat/completions"
        if self.api_version:
            url = f"{url}?api-version={self.api_version}"
        return url

    def _build_headers(self) -> dict[str, str]:
        """构造请求头（Azure 模式 ``api-key``，标准模式 Bearer）。

        Args:
            无。

        Returns:
            请求头字典。

        Raises:
            无。

        Note:
            与文本侧同一条规则：两种鉴权头不能同时出现。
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
        """构造多模态 Chat Completions 请求体。

        Args:
            messages: 消息列表；user 消息的 content 是内容块列表。
            model: 模型名。
            temperature: 采样温度。
            max_tokens: 生成长度上限。

        Returns:
            请求体字典。

        Raises:
            无。

        Note:
            Azure 兼容模式仍带 ``model``：Azure 会忽略它，而 OpenAI 兼容网关依赖它路由。
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # 子类可追加 provider 专属字段（如 DeepSeek 的 thinking 开关）。
        payload.update(self._payload_extras())
        return payload

    def _payload_extras(self) -> dict[str, Any]:
        """返回 provider 专属的额外请求字段（基类为空）。

        Args:
            无。

        Returns:
            要并入 payload 的字段字典；基类返回 ``{}``。

        Raises:
            无。

        Note:
            这是给子类覆盖的扩展点：OpenAI 官方端点不认识 ``thinking`` 之类的字段，
            因此不能放进基类默认 payload。
        """
        return {}

    def _call_api(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        """执行单次 HTTP POST 并返回解析后的 JSON。

        Args:
            messages: 消息列表（含图文内容块）。
            model: 模型名。
            temperature: 采样温度。
            max_tokens: 生成长度上限。

        Returns:
            响应 JSON 反序列化后的 dict。

        Raises:
            OpenAIVisionLLMError: httpx 缺失、网络错误、HTTP 非 2xx、响应非 JSON 对象时。
        """
        # Step 1: 延迟导入 httpx。
        try:
            import httpx
        except ImportError as exc:
            raise self._error_cls(
                "The 'httpx' package is required for OpenAIVisionLLM. Install it with "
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
            raise self._error_cls(
                f"Failed to reach vision API at {self.base_url}: {exc}"
            ) from exc

        # Step 4: 非 2xx → 四级规则解析错误体。
        if response.status_code >= 400:
            raise self._error_cls(
                f"Vision API returned HTTP {response.status_code}: "
                f"{self._parse_error_response(response)}"
            )

        # Step 5: 解析 JSON 并确保顶层是对象。
        try:
            data = response.json()
        except ValueError as exc:
            raise self._error_cls(
                "Unexpected response format: response body is not valid JSON"
            ) from exc
        if not isinstance(data, dict):
            raise self._error_cls(
                "Unexpected response format: top-level JSON is not an object"
            )

        return data
