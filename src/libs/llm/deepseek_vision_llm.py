"""DeepSeek Vision LLM 实现（继承 OpenAIVisionLLM，只重写 URL / Key 解析）。

为什么存在这个模块
------------------
DeepSeek 的多模态接口与 OpenAI Chat Completions 同构：同样的 ``/chat/completions``、
同样的 Bearer 鉴权、同样的 ``{"choices": [{"message": {"content": ...}}]}`` 响应、同样的
data URL 图片形态。因此**不复制一份实现**，而是继承 :class:`OpenAIVisionLLM` 复用：
图片预处理、消息组装、响应解析、错误体解析、异常语义全部沿用父类。

它在流水线中的位置
-----------------
    ImageStorage → ImageCaptioner → BaseVisionLLM.chat_with_image
        └── DeepSeekVisionLLM（继承 OpenAIVisionLLM 的全部行为）
              └── 仅覆盖 __init__ 中的 base_url / api_key 解析

设计原则：
- **只改差异**：与父类不同的只有两件事——端点从哪来、Key 从哪来。
- **Key 隔离**：只认显式参数、``vision_llm.api_key`` 与 ``DEEPSEEK_API_KEY``，
  **不读** ``settings.llm.api_key``（与文本侧 DeepSeekLLM 的约定一致）。
- **异常可细分**：:class:`DeepSeekVisionLLMError` 继承 ``OpenAIVisionLLMError``，
  既能让"捕获所有 OpenAI 系 Vision 错误"的代码继续工作，也能被精确捕获。

注意事项：
- **必须总是显式给父类传 base_url**。父类会检查 ``vision_llm.azure_endpoint`` /
  ``llm.azure_endpoint``，一旦命中就切到 Azure 兼容模式（deployment 路由 + ``api-key`` 头），
  而 DeepSeek 需要的是标准 ``/chat/completions`` + Bearer。显式 base_url 让父类走
  "用户指定端点"分支，从源头避免误入 Azure 模式；随后再把可能从 llm 段继承的
  ``api_version`` 清空，彻底关掉查询参数与 api-key 头。
- 端点解析链允许读 ``vision_llm.base_url`` / ``llm.base_url``（与文本侧"固定端点"不同）：
  Vision 段本来就有 base_url 字段，且 DeepSeek 的兼容网关常自定义域名。
"""

from __future__ import annotations

import os
from typing import Any

from src.core.settings import Settings
from src.libs.llm.openai_vision_llm import OpenAIVisionLLM, OpenAIVisionLLMError

# DeepSeek 官方端点；显式参数与两段配置都没有时使用。
DEFAULT_BASE_URL = "https://api.deepseek.com"


class DeepSeekVisionLLMError(OpenAIVisionLLMError):
    """DeepSeek Vision LLM 调用失败（继承 OpenAI Vision 错误类型）。

    职责：
        在保持"OpenAI 系 Vision 异常"可统一捕获的前提下，给 DeepSeek 故障一个精确类型，
        便于日志/监控按厂商区分。

    设计原则：
        继承 :class:`OpenAIVisionLLMError` 而不是并列的 ``RuntimeError``：父类的
        ``_call_api`` 与响应解析都在用 ``self._error_cls`` 抛错，继承关系让
        ``except OpenAIVisionLLMError`` 依然能兜住 DeepSeek 的失败。

    Example:
        >>> isinstance(DeepSeekVisionLLMError("boom"), OpenAIVisionLLMError)
        True
    """


class DeepSeekVisionLLM(OpenAIVisionLLM):
    """DeepSeek 多模态实现（继承并复用 OpenAIVisionLLM 的全部行为）。

    职责：
        在父类的 OpenAI 兼容实现之上，替换端点与密钥的解析链。

    设计原则：
        - **最小覆写**：只重写 ``__init__``；``chat_with_image`` / 预处理 / 解析一律继承，
          保证 DeepSeek 与 OpenAI 两条链路的行为完全一致。
        - **显式传参隔离配置**：把解析好的 base_url / api_key 以显式参数交给父类，
          父类就不会再去读 settings 里的 Azure 字段（这是本类最重要的动机，见模块 docstring）。
        - **异常类型可替换**：覆盖 ``_error_cls``，父类抛错时自动变成 DeepSeek 专属异常。

    Attributes:
        api_key: 密钥（显式 → vision.api_key → DEEPSEEK_API_KEY）。
        base_url: 端点（显式 → vision.base_url → llm.base_url → 官方默认）。
        model: 模型名（继承父类的 vision.deployment_name → vision.model → llm.model 链）。
        temperature: 采样温度（只来自 settings.llm，规格 8.9-1）。
        max_tokens: 生成长度上限（同样只来自 settings.llm）。
        max_image_size: 送模型前最大边长（显式 → vision.max_image_size → 2048）。
        api_version: 恒为 None——DeepSeek 是标准协议，没有 api-version 概念。

    Example:
        >>> llm = DeepSeekVisionLLM(api_key="sk-test", model="deepseek-flash")  # 不发请求
        >>> llm.base_url
        'https://api.deepseek.com'
        >>> llm.api_version is None
        True

    Note:
        即使 ``settings.llm.azure_endpoint`` 有值，本类也**不会**走 Azure 兼容模式：
        显式 base_url 使父类跳过 Azure 分支，构造完成后还会清空 api_version。
    """

    # 让父类内部的抛错点自动使用 DeepSeek 的专属异常类型。
    _error_cls: type[OpenAIVisionLLMError] = DeepSeekVisionLLMError

    def __init__(
        self,
        settings: Settings | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_image_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        """解析 DeepSeek 专属的端点与密钥，然后把其余工作交给父类。

        Args:
            settings: 可选 Settings。
            api_key: 显式密钥，优先级最高。
            base_url: 显式端点，优先级最高。
            model: 显式模型名；None 时由父类按 vision → llm 链解析。
            max_image_size: 显式最大边长；None 时由父类按 vision 段与默认值解析。
            **kwargs: 透传给父类（如 timeout）。

        Returns:
            None。

        Raises:
            ValueError: 显式参数、``vision_llm.api_key``、``DEEPSEEK_API_KEY`` 都取不到 Key 时。

        Note:
            本方法必须**显式**把 base_url 传给 ``super().__init__``——这是避免父类误入
            Azure 兼容模式的关键（见模块 docstring 的"注意事项"）。
        """
        # Step 1: 取出 vision / llm 两段配置（vision 段可整段缺省）。
        vision_settings = settings.vision_llm if settings is not None else None
        llm_settings = settings.llm if settings is not None else None

        # Step 2: 端点：显式 → vision.base_url → llm.base_url → DeepSeek 官方默认。
        resolved_base_url = str(base_url).strip() if base_url and str(base_url).strip() else ""
        if not resolved_base_url and vision_settings is not None and vision_settings.base_url:
            resolved_base_url = str(vision_settings.base_url).strip()
        if not resolved_base_url and llm_settings is not None and llm_settings.base_url:
            resolved_base_url = str(llm_settings.base_url).strip()
        if not resolved_base_url:
            resolved_base_url = DEFAULT_BASE_URL

        # Step 3: Key：显式 → vision.api_key → DEEPSEEK_API_KEY（**不读** llm.api_key）。
        resolved_api_key = self._resolve_api_key(api_key, vision_settings)

        # Step 4: 显式传 base_url / api_key 给父类——父类因此不会去探测 Azure 端点。
        super().__init__(
            settings=settings,
            api_key=resolved_api_key,
            base_url=resolved_base_url,
            model=model,
            max_image_size=max_image_size,
            **kwargs,
        )

        # Step 5: 清掉父类可能从 llm 段继承的 api_version，并强制标准 Bearer 模式。
        #         父类的 _azure_mode 由"Azure 端点或 api_version"决定，这里两者一起归零。
        self.api_version = None
        self._azure_mode = False

        # Step 6: 推理模式——与文本 LLM 共用 settings.llm.thinking；图片打标同样不需要
        # "思考"，关掉可避免思考 token 占满 max_tokens 导致 caption 为空。
        settings_thinking = llm_settings.thinking if llm_settings is not None else None
        resolved_thinking = str(kwargs.get("thinking") or settings_thinking or "").strip().lower()
        self._thinking: str | None = (
            resolved_thinking if resolved_thinking in {"enabled", "disabled"} else None
        )

    def _payload_extras(self) -> dict[str, Any]:
        """给父类 payload 追加 DeepSeek 的推理开关。

        Args:
            无。

        Returns:
            ``{"thinking": {"type": "disabled"}}`` 之类；未配置时为空字典。

        Raises:
            无。

        Note:
            只在本子类里追加，保证 OpenAI/Azure 实现不会收到不认识的字段。
        """
        if self._thinking is None:
            return {}
        return {"thinking": {"type": self._thinking}}

    def _resolve_api_key(
        self,
        explicit: str | None,
        vision_settings: Any,
        llm_settings: Any = None,
    ) -> str:
        """解析 DeepSeek Vision API Key（显式 → vision.api_key → DEEPSEEK_API_KEY）。

        Args:
            explicit: 构造函数传入的密钥。
            vision_settings: ``VisionLLMSettings`` 或 None。
            llm_settings: ``LLMSettings`` 或 None。**刻意不使用**——签名与父类保持一致，
                以便父类的多态调用（父类会按三级链传参）不会因参数个数不同而 TypeError。

        Returns:
            非空密钥字符串。

        Raises:
            ValueError: 三处都取不到时。

        Note:
            **不读** ``settings.llm.api_key``：那是 OpenAI/通用 Key 的位置，
            拿它请求 DeepSeek 只会得到 401，且错误信息指不出根因。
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

        # Step 3: 环境变量 DEEPSEEK_API_KEY。
        env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if env_key:
            return env_key

        # Step 4: 缺失 → 只提示 DeepSeek 自己的变量名。
        raise ValueError(
            "DeepSeek vision API key not found. Pass api_key=..., set "
            "'vision_llm.api_key' in config/settings.yaml, or export DEEPSEEK_API_KEY "
            "(e.g. in .env). Note: 'llm.api_key' is intentionally not used by "
            "DeepSeekVisionLLM."
        )
