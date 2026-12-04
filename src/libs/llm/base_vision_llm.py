"""视觉 LLM 抽象层：ImageInput 数据契约、BaseVisionLLM 基类与图片归一化工具。

为什么存在这个模块
------------------
ImageCaptioner（摄取 Stage 4）需要把 PDF 里抽出的图片送给多模态模型打标。图片有三种来源
（落盘文件 / 原始 bytes / 已编码 base64），如果不收敛成一个类型，每个 Provider 都要各自
处理三种分支，迟早出现"某家实现漏了 data 分支"的事故。

它在流水线中的位置
-----------------
    ImageStorage（图片落盘）─> ImageCaptioner ─> BaseVisionLLM.chat_with_image(text, ImageInput)
        └── OpenAIVisionLLM / AzureVisionLLM / DeepSeekVisionLLM ──> 图片描述文本

设计原则：
- **三选一显式化**：``ImageInput`` 在构造期强制"path / data / base64 恰好一个"，把歧义消灭在
  数据边界，Provider 内部不必再写"如果同时有 path 和 data 该用哪个"。
- **预处理是扩展点**：基类 ``preprocess_image`` 默认原样返回；压缩策略由具体实现决定
  （OpenAI 兼容系用 PIL 等比缩放，base64 源一律跳过）。
- **PIL 可选**：Pillow 是可选依赖，缺失时压缩静默跳过而不是让整条摄取链路崩溃。
- **零导入期重依赖**：PIL / httpx / requests 都不在本模块顶层 import。

注意事项：
- 图片以 **data URL** 形式内嵌 base64（``data:image/png;base64,...``），不做外链上传：
  本地优先部署时厂商侧根本拉不到内网图片。
- 压缩后**沿用入参 mime_type**（规格 8.9-4），不做二次格式探测：调用方给的 mime 就是事实，
  二次探测会引入"压缩前后 mime 不一致"的新问题。
- 相对路径一律经 :func:`src.core.settings.resolve_path` 锚定仓库根，保证与进程 CWD 无关。
"""

from __future__ import annotations

import base64
import io
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.settings import Settings, resolve_path
from src.libs.llm.base_llm import ChatResponse, Message, parse_error_response
from src.observability.logger import get_logger

# 未显式配置时的图片最长边上限（px）。2048 是主流多模态模型的舒适区：再大也只是浪费 token。
DEFAULT_MAX_IMAGE_SIZE = 2048

# mime_type → PIL 保存格式的兜底映射。PIL 打开过的图通常自带 format，这里是最后一道保险。
_FORMAT_BY_MIME: dict[str, str] = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    "image/webp": "WEBP",
    "image/gif": "GIF",
    "image/bmp": "BMP",
}

# 模块级 logger：图片预处理失败只降级 + 告警，不中断摄取，因此告警必须落到 stderr。
logger: logging.Logger = get_logger("modular-rag.llm.vision")


@dataclass
class ImageInput:
    """待送模型的图片输入（path / data / base64 三者必须且只能提供一个）。

    职责：
        把三种图片来源收敛成一个类型，并在构造期就消灭"多来源优先级"歧义，
        让每个 Vision Provider 只需实现"取 base64"这一个动作。

    设计原则：
        - **构造期校验**：非法组合立刻 ``ValueError``，而不是等发 HTTP 前才发现图片是空的。
        - **不做 I/O**：本类不读文件、不解码图片——它只是数据容器，读盘发生在
          ``BaseVisionLLM._get_image_base64``，这样构造 ``ImageInput`` 永远没有副作用。
        - **保留 mime_type**：Provider 拼接 data URL 时需要它；压缩后也沿用它，不重新探测。

    Attributes:
        path: 图片文件路径（可为 str 或 Path）；相对路径在读盘时经 resolve_path 解析。
        data: 图片原始字节（如从 PDF 中直接抽出的 bytes）。
        base64: 已编码的 base64 字符串（可能带 ``data:`` 前缀，由内容构造方兜底处理）。
        mime_type: 图片 MIME 类型，默认 ``"image/png"``；压缩前后都使用同一个值。

    Example:
        >>> ImageInput(path="data/images/a.png").mime_type
        'image/png'
        >>> ImageInput(data=b"\\x89PNG", mime_type="image/png").path is None
        True

    Note:
        三个来源字段全部为 None 或同时给两个以上都会抛 ``ValueError``——这是本类存在的核心价值，
        下游因此可以无条件假设"恰好有一个来源可用"。
    """

    path: str | Path | None = None
    data: bytes | None = None
    base64: str | None = None
    mime_type: str = "image/png"

    def __post_init__(self) -> None:
        """校验"三者必须且只能提供一个"。

        Args:
            无（由 dataclass 构造自动调用）。

        Returns:
            None。

        Raises:
            ValueError: 同时提供多个来源或一个都没提供时。

        Note:
            判断依据是 ``is not None``：空 bytes / 空串在这里算"已提供"，其内容合法性
            由 ``BaseVisionLLM.validate_image`` 在发送前检查（两层职责分开，错误信息更精确）。
        """
        # Step 1: 统计非 None 的来源数量。
        provided = [
            name
            for name, value in (
                ("path", self.path),
                ("data", self.data),
                ("base64", self.base64),
            )
            if value is not None
        ]

        # Step 2: 必须恰好一个来源；多来源会引入隐藏优先级，零来源则无图可发。
        if len(provided) != 1:
            raise ValueError(
                "ImageInput requires exactly one of 'path', 'data' or 'base64' "
                f"(got {len(provided)}: {provided or 'none'})"
            )


def build_image_message_content(
    text: str, image_base64: str, mime_type: str
) -> list[dict[str, Any]]:
    """构造"文本 + 图片"的 user content 列表（OpenAI Vision 兼容格式）。

    Args:
        text: 与图片一起发送的提示词（如打标模板）。
        image_base64: 图片的 base64 字符串；若已带 ``data:`` 前缀则原样复用。
        mime_type: 图片 MIME 类型，用于拼 data URL。

    Returns:
        形如 ``[{"type": "text", ...}, {"type": "image_url", ...}]`` 的内容列表，
        可直接作为 ``messages[].content``（OpenAI / Azure / DeepSeek 三家共用此形态）。

    Raises:
        无。纯字符串拼接，不做校验（文本与图片的合法性在校验阶段已保证）。

    Note:
        data URL 内嵌 base64 是本项目的既定形态（规格 8.1.4）：本地部署场景下模型服务
        无法访问我们的内网文件路径，只能把字节随请求带走。
    """
    # Step 1: 已经是完整 data URL 时直接复用，避免拼出 "data:...;base64,data:..." 的畸形串。
    if image_base64.startswith("data:"):
        data_url = image_base64
    else:
        # Step 2: 按统一形态内嵌 base64。
        data_url = f"data:{mime_type};base64,{image_base64}"

    # Step 3: 顺序固定为 text → image_url：多数多模态模型对"先指令后图片"的遵循度更好。
    return [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]


def _format_from_mime(mime_type: str) -> str:
    """按 MIME 类型推断 PIL 保存格式（仅在图片本身没有 format 时使用）。

    Args:
        mime_type: 图片 MIME 类型，如 ``"image/png"``。

    Returns:
        PIL 可识别的格式名（``"PNG"`` / ``"JPEG"`` 等）；未知类型退回 ``"PNG"``。

    Raises:
        无。未知 mime 用 PNG 兜底——PNG 无损且支持透明通道，是最安全的默认。

    Note:
        只在"PIL 打开的对象没有 format 属性"时走到这里（例如从 raw bytes 构造的图像）。
    """
    # Step 1: 统一小写查表；未知类型用 PNG 兜底。
    return _FORMAT_BY_MIME.get(mime_type.lower().strip(), "PNG")


def resize_image_if_needed(image: ImageInput, max_size: int) -> ImageInput:
    """按最长边限制对图片做等比缩放（宽高均超限时才缩，保留原格式）。

    Args:
        image: 输入图片；``base64`` 来源会被直接跳过（调用方已自行编码，重编码会破坏其假设）。
        max_size: 允许的最大边长（px），必须为正数。

    Returns:
        新的 :class:`ImageInput`（``data`` 来源、沿用入参 ``mime_type``）；未触发缩放、
        PIL 缺失或解码失败时返回**原对象**。

    Raises:
        无。所有失败（ImportError / 解码异常 / 编码异常）都降级为"返回原图"。

    Note:
        - 规格 8.1.4 的缩放条件是"**宽高均**超限"，只有一边超限时保持原图——
          对一张 3000×400 的横幅强行缩放收益很低，反而可能糊掉小字。
        - 重编码保留原格式：PNG 转 JPEG 会丢掉透明通道，对截图类图片是明显劣化。
        - 打标是增强能力，压缩失败必须让主链路继续跑，因此这里只 warning 不抛错。
    """
    # Step 1: base64 源直接跳过——重新解码→编码会引入格式与 mime 双份不确定性。
    if image.base64 is not None:
        return image

    # Step 2: 延迟导入 PIL：Pillow 是可选依赖，缺失时静默跳过（规格 8.1.4）。
    try:
        from PIL import Image as PILImage
    except ImportError:
        return image

    # Step 3: 把两种字节来源统一成 PIL 能打开的输入；path 先经 resolve_path 锚定仓库根。
    if image.data is not None:
        source: Any = io.BytesIO(image.data)
    else:
        source = str(resolve_path(str(image.path)))

    try:
        # Step 4: with 打开保证文件句柄/内存流及时释放（批量打标时图片数量可能上百）。
        with PILImage.open(source) as pil_image:
            width, height = pil_image.size

            # Step 5: 宽高都没超限 → 原样返回，不做无意义的重编码。
            if width <= max_size and height <= max_size:
                return image

            # Step 6: 取两个方向比例的最小值，保证缩放后两边都落在限制内。
            ratio = min(max_size / width, max_size / height)
            new_size = (max(1, int(width * ratio)), max(1, int(height * ratio)))

            # Step 7: LANCZOS 在缩小场景下细节保留最好（Pillow 官方推荐的重采样器）。
            resized = pil_image.resize(new_size, PILImage.Resampling.LANCZOS)

            # Step 8: 保留原格式重编码；PIL 拿不到 format 时按 mime 推断。
            image_format = pil_image.format or _format_from_mime(image.mime_type)
            buffer = io.BytesIO()
            resized.save(buffer, format=image_format)
            payload = buffer.getvalue()
    except Exception as exc:  # noqa: BLE001 - 压缩是增强能力，任何失败都只降级
        # Step 9: 解码/编码失败只告警不抛错，让 ImageCaptioner 继续处理下一张图。
        logger.warning("Image preprocessing skipped (unreadable image): %s", exc)
        return image

    # Step 10: 沿用入参 mime_type，不根据重编码结果二次探测（规格 8.9-4）。
    return ImageInput(data=payload, mime_type=image.mime_type)


class BaseVisionLLM(ABC):
    """视觉 LLM 抽象基类：定义 ``chat_with_image`` 契约与图片/文本共享校验。

    职责：
        让 ImageCaptioner 只依赖本类；换视觉模型厂商时改 yaml 即可，业务代码零改动。
        同时提供图片归一化（取 base64）与预处理扩展点。

    设计原则：
        - 抽象方法只有 ``chat_with_image``：差异只在"怎么发请求"，不在"怎么理解图片"。
        - **预处理可覆写**：基类默认原样返回，具体实现可按自己的模型限制做压缩。
        - ``__init__`` 允许 settings=None 且不抛异常，便于测试子类化。
        - 与 :class:`BaseLLM` 共享 ``ChatResponse`` / ``Message`` 数据契约，上层解析代码可复用。

    Attributes:
        settings: 可选 ``Settings``；基类只保存引用。
        max_image_size: 可选最大边长（px）；None 表示实现类自行决定默认值。
        logger: 项目统一 logger（handler 固定 stderr）。

    Example:
        >>> class FakeVision(BaseVisionLLM):
        ...     def chat_with_image(self, text, image, messages=None, trace=None, **kwargs):
        ...         self.validate_text(text)
        ...         self.validate_image(image)
        ...         return ChatResponse(content="一张图", model="fake")
        >>> FakeVision().chat_with_image("描述", ImageInput(data=b"x")).content
        '一张图'

    Note:
        子类的构造签名统一为 ``(settings=None, api_key=None, base_url=None, model=None,
        max_image_size=None, **kwargs)``，工厂统一用位置参数传 settings。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        max_image_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化基类状态（不解析配置、不读图片、不发请求）。

        Args:
            settings: 可选配置对象；None 表示子类完全依赖显式参数与环境变量。
            max_image_size: 可选最大边长；None 表示由子类在解析链里补默认值。
            **kwargs: 预留扩展参数，基类忽略。

        Returns:
            None。

        Raises:
            无。基类不校验配置，保证测试可以无配置子类化。

        Note:
            ``max_image_size`` 在这里只是"记录显式入参"，真正的解析链
            （显式 → vision_llm.max_image_size → 2048）在具体实现里完成。
        """
        # Step 1: 配置只保存引用；字段语义由具体 Provider 解释。
        self.settings: Settings | None = settings

        # Step 2: 记录显式传入的最大边长，None 留给子类补默认。
        self.max_image_size: int | None = max_image_size

        # Step 3: 视觉链路独立 logger 命名空间，便于和文本 LLM 日志分开看。
        self.logger: logging.Logger = get_logger("modular-rag.llm.vision")

    @abstractmethod
    def chat_with_image(
        self,
        text: str,
        image: ImageInput,
        messages: list[Message] | None = None,
        trace: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """把"文本指令 + 一张图片"发给多模态模型并返回结构化结果（抽象方法）。

        Args:
            text: 与图片同发的指令文本（通常是打标 prompt）。
            image: 图片输入，三选一来源由 :class:`ImageInput` 保证。
            messages: 可选的历史对话消息（多轮场景）；None 表示只有本轮图文。
            trace: 可选 ``TraceContext``；Provider 内部不消费（埋点由调用方做）。
            **kwargs: 单次调用覆盖项，至少支持 ``temperature`` / ``max_tokens`` / ``model``。

        Returns:
            :class:`ChatResponse`，``content`` 是模型对图片的描述文本。

        Raises:
            ValueError: text 为空、image 不合法、历史消息不合规时。
            RuntimeError: 各 Provider 的专属异常——网络失败、HTTP 非 2xx、响应结构异常时。

        Note:
            图片必须由实现方以 data URL 内嵌到 user content 列表里（规格 8.1.4），
            不要上传到第三方存储再传链接。
        """

    @staticmethod
    def validate_text(text: str) -> None:
        """校验指令文本非空。

        Args:
            text: 待发送的指令文本。

        Returns:
            None。

        Raises:
            ValueError: 不是 str、或全是空白时。

        Note:
            空白 prompt 会让部分模型返回空串，白花一次调用，因此在发送前拦截。
        """
        # Step 1: 类型与内容一起查，错误信息区分"不是字符串"和"是空白"。
        if not isinstance(text, str):
            raise ValueError(f"text must be a str, got {type(text).__name__}")
        if not text.strip():
            raise ValueError("text must be a non-empty string")

    @staticmethod
    def validate_image(image: ImageInput) -> None:
        """校验图片输入的类型与内容。

        Args:
            image: 待校验的图片输入。

        Returns:
            None。

        Raises:
            ValueError: 不是 :class:`ImageInput`，或对应来源为空（空 bytes / 空白 base64 /
                空白 path）时。

        Note:
            这里**不检查文件是否存在**：存在性属于读盘时的 I/O 错误（FileNotFoundError），
            在 ``_get_image_base64`` 里自然抛出，错误信息同样清晰，没必要读两遍盘。
        """
        # Step 1: 先保证类型正确，否则后面的属性访问会抛 AttributeError（信息很难看）。
        if not isinstance(image, ImageInput):
            raise ValueError(
                f"image must be an ImageInput instance, got {type(image).__name__}"
            )

        # Step 2: 按来源分别检查内容是否为空——空数据发过去只会换来一个 400。
        if image.base64 is not None and not image.base64.strip():
            raise ValueError("ImageInput.base64 must be a non-empty string")
        if image.data is not None and not image.data:
            raise ValueError("ImageInput.data must be non-empty bytes")
        if image.path is not None and not str(image.path).strip():
            raise ValueError("ImageInput.path must be a non-empty path string")

    def preprocess_image(
        self, image: ImageInput, max_size: int | None = None
    ) -> ImageInput:
        """预处理图片（扩展点）：基类默认原样返回。

        Args:
            image: 原始图片输入。
            max_size: 可选最大边长；None 表示由实现类的默认策略决定。

        Returns:
            处理后的 :class:`ImageInput`；基类实现返回入参本身。

        Raises:
            ValueError: ``image`` 不合法时（复用 :meth:`validate_image` 的校验）。

        Note:
            本方法的契约是"返回一个可被 ``_get_image_base64`` 消费的 ImageInput"，
            至于是否压缩、压到多大，由具体 Provider 按模型限制决定（规格 8.1.2）。
        """
        # Step 1: 先做统一校验，避免实现类覆写时各自漏掉空数据检查。
        self.validate_image(image)

        # Step 2: 默认不做任何处理——"不认识的实现不要乱改用户数据"。
        return image

    @staticmethod
    def _parse_error_response(response: Any) -> str:
        """解析视觉厂商的错误响应体（与文本侧共用同一套四级规则）。

        Args:
            response: 带 ``json()`` / ``text`` 的响应对象（httpx 或 requests 均可）。

        Returns:
            非空错误描述字符串。

        Raises:
            无。解析失败降级为纯文本或 ``"Unknown error"``。

        Note:
            视觉链路同样需要"error.message → error → 纯文本"的解析顺序（规格 8.1.3），
            复用一个实现可以保证文本与视觉两边的错误信息格式始终一致。
        """
        return parse_error_response(response)

    def _get_image_base64(self, image: ImageInput) -> str:
        """把 ImageInput 归一化成不带 data URL 前缀的 base64 字符串。

        Args:
            image: 图片输入，来源由 :class:`ImageInput` 保证唯一。

        Returns:
            base64 编码后的 ASCII 字符串（若入参本身带 ``data:`` 前缀则原样返回）。

        Raises:
            FileNotFoundError: path 来源且文件不存在时。
            OSError: path 存在但读取失败（权限/损坏）时。

        Note:
            返回值**不含** ``data:{mime};base64,`` 前缀——data URL 由
            :func:`build_image_message_content` 统一拼接，这样同一份 base64 能复用于不同 mime。
        """
        # Step 1: 调用方已给 base64 → 直用（是否带 data: 前缀由内容构造方兜底）。
        if image.base64 is not None:
            return image.base64

        # Step 2: 原始字节 → 标准 base64（encodebytes 会插换行，这里必须用 b64encode）。
        if image.data is not None:
            return base64.b64encode(image.data).decode("ascii")

        # Step 3: 文件路径 → 先 resolve_path 锚定仓库根，再读盘编码（避免 CWD 差异）。
        path = resolve_path(str(image.path))
        return base64.b64encode(path.read_bytes()).decode("ascii")
