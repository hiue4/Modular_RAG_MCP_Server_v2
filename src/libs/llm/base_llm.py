"""文本 LLM 抽象层：Message / ChatResponse 数据契约与 BaseLLM 基类。

为什么存在这个模块
------------------
摄取链路的 ChunkRefiner / MetadataEnricher、查询链路的 LLMReranker 都要调用文本 LLM，
但"调用哪家厂商、走哪个端点"必须由 ``config/settings.yaml`` 决定，而不是写死在业务代码里。
本模块只定义契约（数据形状 + ``chat`` 接口 + 校验器），具体实现由 ``openai_llm`` /
``azure_llm`` / ``deepseek_llm`` / ``ollama_llm`` 提供，``llm_factory`` 负责路由。

它在流水线中的位置
-----------------
    ChunkRefiner / MetadataEnricher / LLMReranker（业务层）
        └── BaseLLM.chat(messages, trace=None) ──> 具体 Provider（内部走 HTTP）

设计原则：
- **契约最小化**：只暴露 ``chat`` 与消息校验，不泄露任何厂商 SDK 概念（无 client、无流式、
  无工具调用）。多出来的能力一旦进了基类，就会被某个调用方依赖，换厂商立刻变成兼容噩梦。
- **零导入期副作用**：本模块不 import 任何 HTTP 客户端；Provider 在方法内部延迟导入 httpx，
  这样 ``import src.libs.llm`` 不会把网络栈拖进冷启动路径。
- **校验前置**：消息形状错误在发请求前就以 ``ValueError`` 暴露，避免把配额浪费在注定失败的调用上。
- **settings 可为 None**：基类不解释配置，只持有引用；测试可以直接子类化而不构造 Settings。

注意事项：
- ``trace`` 参数是接口占位：按本项目约定（规格 6.3），trace 埋点由**调用方**在阶段边界记录，
  Provider 内部不写 trace，否则同一阶段会被重复记录、耗时统计也会失真。
- 错误体解析与参数归一化放在模块级函数里（``parse_error_response`` / ``extract_usage`` 等），
  因为 Vision 实现继承的是另一条基类，却需要完全相同的解析逻辑；放在模块级可被两条继承链共享。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.core.settings import Settings
from src.observability.logger import get_logger

# 合法角色白名单：与 OpenAI Chat Completions 的角色集合保持一致，四家 Provider 通用。
ALLOWED_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})


@dataclass
class Message:
    """对话中的一条消息（角色 + 正文）。

    职责：
        把"角色 + 文本"这一最小对话单元固化成类型，替代在各 Provider 之间传递裸 dict；
        拼错 role、漏写 content 这类错误因此能在批量校验时被一次性指出来。

    设计原则：
        - 构造期不校验：校验集中在 :meth:`BaseLLM.validate_messages`，"批量校验"只有一份规则，
          单条构造也能用于构造测试数据（例如故意造非法消息验证校验器）。
        - 保持可变：调用方偶尔需要改写 content（如追加引用编号），普通 dataclass 足够。

    Attributes:
        role: 角色，取值 ``"system"`` / ``"user"`` / ``"assistant"``（由 validate_messages 检查）。
        content: 消息正文；不允许为空或纯空白（同样由 validate_messages 检查）。

    Example:
        >>> message = Message(role="user", content="总结这段文字")
        >>> message.role, message.content
        ('user', '总结这段文字')

    Note:
        不要在这里塞 ``name`` / ``tool_calls`` 等字段：本项目的 LLM 调用都是纯文本补全，
        多一个字段就意味着四家 Provider 都要各自映射一遍。
    """

    role: str
    content: str


@dataclass
class ChatResponse:
    """一次文本补全的返回结果（业务层唯一消费的 LLM 输出结构）。

    职责：
        把"生成文本 + 实际模型名 + token 用量 + 原始响应"打包成一个与厂商无关的对象，
        上层（Refiner / Enricher / Reranker）只读 ``content``，排障时再看 ``usage`` / ``raw_response``。

    设计原则：
        - ``content`` 之外全部可选：不同厂商返回的字段差异很大，缺省值让解析代码不必写一堆 if。
        - ``raw_response`` 保留原始 JSON：线上出问题时能直接看到厂商到底回了什么，无需复现。
        - 不携带 trace / 耗时：那是 TraceContext 的职责，混进来会让本类变成"第二个 trace"。

    Attributes:
        content: 模型生成的文本（已去掉厂商包装，只留正文）。
        model: 实际响应里回报的模型名；响应未带时退回请求时使用的模型名。
        usage: token 用量字典，通常含 ``prompt_tokens`` / ``completion_tokens`` / ``total_tokens``；
            厂商未返回时为 None。
        raw_response: 调试用的原始响应（dict 或任意厂商对象），不会参与业务逻辑。

    Example:
        >>> response = ChatResponse(content="你好", model="deepseek-flash",
        ...                          usage={"total_tokens": 12})
        >>> response.content, response.usage["total_tokens"]
        ('你好', 12)
    """

    content: str
    model: str
    usage: dict[str, int] | None = None
    raw_response: Any = None


def parse_error_response(response: Any) -> str:
    """从厂商的错误响应里提取人类可读的错误信息。

    Args:
        response: 任意带 ``json()`` / ``text`` 的响应对象（``httpx.Response`` 或
            ``requests.Response``）。用 duck typing 而非 import 具体类型，基类因此保持零 HTTP 依赖。

    Returns:
        错误描述字符串，保证非空；四级都解析不出来时返回 ``"Unknown error"``。

    Raises:
        无。解析失败是正常分支（网关返回 HTML 502 页面很常见），不能因此再抛一次异常，
        否则真正的错误信息会被异常链里的第二个异常盖掉。

    Note:
        解析顺序固定为规格 8.1.3 规定的四级：``error.message`` → ``error`` → 纯文本 →
        ``"Unknown error"``；纯文本截断到 500 字符，避免把整页 HTML 塞进日志与异常。
    """
    # Step 1: 先尝试 JSON——OpenAI 系厂商的错误体统一是 {"error": {"message": ...}}。
    payload: Any = None
    try:
        payload = response.json()
    except Exception:  # noqa: BLE001 - 错误体解析失败必须降级，不能二次抛错
        payload = None

    # Step 2: payload 是 dict 时按 error 的两种形状取值（对象取 message，字符串直接用）。
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if message:
                return str(message)
        elif error:
            return str(error)

    # Step 3: 退化为纯文本响应体（部分自建网关直接返回一行中文错误）。
    text = str(getattr(response, "text", "") or "").strip()
    if text:
        return text[:500]

    # Step 4: 什么都没有——至少要知道"确实什么都没有"，而不是返回空串让上层日志空白。
    return "Unknown error"


def extract_usage(raw_usage: Any) -> dict[str, int] | None:
    """把厂商返回的 usage 归一化成"只含整数字段"的字典。

    Args:
        raw_usage: 响应里 ``usage`` 字段的原始值，通常是 dict，也可能缺失或为 None。

    Returns:
        整数值字典（保留原键名）；无有效字段时返回 None。

    Raises:
        无。任何形状异常都按"没有 usage"处理：用量统计是旁路信息，不值得为它中断主链路。

    Note:
        排除 ``bool``：Python 中 ``True`` 是 int 的子类，不显式拦掉会把布尔字段混进用量。
    """
    # Step 1: 非 dict / 空 dict 直接视为没有用量。
    if not isinstance(raw_usage, dict) or not raw_usage:
        return None

    # Step 2: 只保留数值字段并转 int；浮点（部分网关给 12.0）也接受。
    usage: dict[str, int] = {}
    for key, value in raw_usage.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        usage[str(key)] = int(value)

    # Step 3: 一个有效字段都没有时返回 None，而不是空 dict——上层用 `if usage` 判断更直观。
    return usage or None


def resolve_temperature(value: Any, default: float) -> float:
    """合并单次调用的 temperature 覆盖值。

    Args:
        value: 调用方通过 ``chat(..., temperature=...)`` 传入的值；None 表示沿用实例默认。
        default: 实例默认温度（来自 settings.llm.temperature 或实现类内置默认）。

    Returns:
        最终使用的浮点温度。

    Raises:
        ValueError: ``value`` 不是数字或无法转成 float 时。宁可报错也不要静默用默认值——
            静默会让"我明明传了 0.9 却没生效"变成难以定位的玄学。
    """
    # Step 1: None 表示不覆盖，直接返回实例默认。
    if value is None:
        return float(default)

    # Step 2: 其余值强制转 float，失败即抛带原值的 ValueError。
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"temperature must be a number, got {value!r}") from exc


def resolve_max_tokens(value: Any, default: int) -> int:
    """合并单次调用的 max_tokens 覆盖值。

    Args:
        value: 调用方通过 ``chat(..., max_tokens=...)`` 传入的值；None 表示沿用实例默认。
        default: 实例默认值（来自 settings.llm.max_tokens 或实现类内置默认）。

    Returns:
        最终使用的整数 token 上限。

    Raises:
        ValueError: ``value`` 不是整数（或为 bool）时。
    """
    # Step 1: None 表示不覆盖。
    if value is None:
        return int(default)

    # Step 2: bool 是 int 子类，必须显式拒绝，否则 max_tokens=True 会变成 1。
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"max_tokens must be an integer, got {value!r}")

    return value


class BaseLLM(ABC):
    """文本 LLM 抽象基类：定义 ``chat`` 契约、消息校验与错误体解析入口。

    职责：
        让业务层（ChunkRefiner / MetadataEnricher / LLMReranker）只依赖本类，换 provider 时零改码；
        同时提供"消息列表 → 合法请求"的共享校验规则。

    设计原则：
        - 抽象方法只有 ``chat``：Provider 之间唯一的共同点就是"给我消息，还我文本"。
        - ``__init__`` 不解释配置、不抛异常：settings=None 时子类仍可用显式参数构造，
          测试可以只子类化本类验证契约。
        - 共享校验/解析下沉到基类与模块函数，避免四个实现各写一份后逐渐分叉。

    Attributes:
        settings: 可选 ``Settings``；基类只保存引用，字段解析由子类负责。
        logger: 项目统一 logger（handler 固定写 stderr，MCP 模式下不污染 stdout）。

    Example:
        >>> class EchoLLM(BaseLLM):
        ...     def chat(self, messages, trace=None, **kwargs):
        ...         self.validate_messages(messages)
        ...         return ChatResponse(content=messages[-1].content, model="echo")
        >>> EchoLLM().chat([Message(role="user", content="hi")]).content
        'hi'

    Note:
        子类必须在 ``__init__`` 里完成密钥解析并**在缺 Key 时抛 ValueError**——工厂据此把
        初始化失败统一包装成 RuntimeError（规格 8.1.5）。
    """

    def __init__(self, settings: Settings | None = None, **kwargs: Any) -> None:
        """初始化基类状态（不读取任何配置字段、不发网络请求、不抛异常）。

        Args:
            settings: 可选配置对象；None 表示子类将完全依赖显式参数与环境变量。
            **kwargs: 预留的扩展参数。基类刻意忽略，子类自行消费（如 timeout / deployment_name）。

        Returns:
            None。

        Raises:
            无。基类构造绝不因配置缺失失败——缺 Key 的失败点在各 Provider 的 ``__init__``，
            这样才能被工厂统一包装成 RuntimeError。

        Note:
            ``kwargs`` 不落库为属性：把未知参数静默塞进实例，会让拼错的参数名永远不报错，
            子类需要哪个就显式取哪个。
        """
        # Step 1: 配置只保存引用，不在这里解释任何字段——基类不理解 provider 语义。
        self.settings: Settings | None = settings

        # Step 2: logger 名带层级前缀，便于按 "modular-rag.llm.*" 过滤整层日志。
        self.logger: logging.Logger = get_logger("modular-rag.llm")

    @abstractmethod
    def chat(
        self, messages: list[Message], trace: Any = None, **kwargs: Any
    ) -> ChatResponse:
        """向 LLM 发起一次补全请求并返回结构化结果（抽象方法）。

        Args:
            messages: 非空消息列表，元素为 :class:`Message`；最后一条通常是 user 消息。
            trace: 可选 ``TraceContext``；Provider 内部不消费，仅保留接口（埋点由调用方做）。
            **kwargs: 单次调用覆盖项，至少支持 ``temperature`` / ``max_tokens`` / ``model``。

        Returns:
            :class:`ChatResponse`，其中 ``content`` 是模型生成的正文。

        Raises:
            ValueError: messages 不合规，或覆盖参数类型非法时。
            RuntimeError: 各 Provider 的专属异常（均继承 RuntimeError）——网络失败、HTTP 非 2xx、
                响应结构不符合预期时。

        Note:
            这是唯一的抽象方法；任何"只在某家厂商才有"的能力都不应加到这里。
        """

    @staticmethod
    def validate_messages(messages: list[Message]) -> None:
        """校验消息列表符合所有 Provider 的共同前置条件。

        Args:
            messages: 待发送的消息列表。

        Returns:
            None（校验通过即静默返回）。

        Raises:
            ValueError: 不是非空 list、元素不是 :class:`Message`、role 不在白名单、
                content 不是非空白字符串时。

        Note:
            只校验"形状"，不校验长度/敏感内容：长度上限属于模型侧约束，本层不猜。
            错误信息带下标（``messages[2]``），多轮对话里能直接定位到出问题的那一条。
        """
        # Step 1: 空列表没有任何可发送内容——提前失败，避免把空请求发到厂商侧计费。
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list of Message objects")

        # Step 2: 逐条校验类型、角色、正文；三类错误共用同一个循环，一次调用即可全量发现。
        for index, message in enumerate(messages):
            if not isinstance(message, Message):
                raise ValueError(
                    f"messages[{index}] must be a Message instance, "
                    f"got {type(message).__name__}"
                )
            if message.role not in ALLOWED_ROLES:
                raise ValueError(
                    f"messages[{index}] has invalid role {message.role!r}; "
                    f"expected one of {sorted(ALLOWED_ROLES)}"
                )
            if not isinstance(message.content, str) or not message.content.strip():
                raise ValueError(f"messages[{index}] content must be a non-empty string")

    @staticmethod
    def _parse_error_response(response: Any) -> str:
        """解析厂商错误响应体（基类统一实现，四个文本实现共享）。

        Args:
            response: 带 ``json()`` / ``text`` 的响应对象。

        Returns:
            非空错误描述字符串。

        Raises:
            无。所有解析失败都被降级为 ``"Unknown error"`` 或纯文本响应体。

        Note:
            具体四级解析规则见模块级 :func:`parse_error_response`；这里保留同名方法是为了让
            "统一 ``_parse_error_response(resp)``"这一约定在四个实现类上都可直接调用。
        """
        return parse_error_response(response)
