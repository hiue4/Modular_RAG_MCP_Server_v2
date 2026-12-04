"""递归字符切分器：按"段落 → 行 → 句末 → 逗号 → 空格 → 字符"的优先级切分文本。

为什么存在这个模块
------------------
中文/英文混合的 Markdown 文档没有固定长度的"自然块"，但存在明确的语义边界：段落是
最强边界，其次是换行，再次是句末标点。``RecursiveCharacterTextSplitter`` 的价值就是
**先试强边界、切不动再退到弱边界**，避免把一句话从中间劈开。

    文本 ──"\\n\\n"──> 仍超长？──"\\n"──> 仍超长？──". " / "! " / "? "──> … ──""(逐字符)

它是 Splitter 抽象层的默认实现（``ingestion.splitter: recursive``），也是当前唯一的
生产实现。

设计原则：
- **配置驱动**：参数解析链为"显式参数 → settings.ingestion → 模块默认值"，方便单元
  测试直接传参，也方便 pipeline 只传 settings。
- **Markdown 感知**：默认分隔符从空行（段落）开始，让标题/列表尽量落在块边界。
- **至少一块**：LangChain 对某些输入可能返回空列表；这里回退成 ``[text]``，保证
  DocumentChunker 永远拿到至少一个 chunk。
- **不静默产空**：输入校验与输出校验都复用 BaseSplitter 的共享方法。

注意事项：
- langchain-text-splitters 是运行时依赖，但本模块**仍做导入保护**：缺包时模块可导入、
  仅构造实例时抛 ImportError。这样 ``src.libs.splitter`` 包与工厂模块不会因为缺包而
  整体崩溃（规格 8.4 要求工厂在缺包时静默跳过注册）。
- ``chunk_size`` 的度量是 ``len``（字符数），不是 token 数。中文场景下 1 字符≈1 token
  量级，配置里默认的 1000 字是刻意选择，不要改成 tokenizer 计数。
- ``**kwargs`` 当前显式忽略，保留给未来扩展（如 ``keep_separator``）；不要用它偷偷
  覆盖 ``chunk_size``，解析链只认显式参数与 settings。
"""

from __future__ import annotations

from typing import Any

from src.core.settings import Settings
from src.libs.splitter.base_splitter import BaseSplitter
from src.observability.logger import get_logger

logger = get_logger("modular-rag.libs.splitter.recursive")

# 默认分隔符优先级：段落 → 行 → 句末 → 分号 → 逗号 → 空格 → 逐字符。
# 最后一项空字符串是"兜底切法"，保证任何超长无标点文本也能被切成 <= chunk_size 的块。
DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]

# 参数默认值（规格 8.4）：settings 缺省时使用，与 config/settings.yaml 的取值保持一致。
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    LANGCHAIN_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - 仅在未安装 langchain-text-splitters 时命中
    RecursiveCharacterTextSplitter = None  # type: ignore[assignment,misc]
    LANGCHAIN_AVAILABLE = False


class RecursiveSplitter(BaseSplitter):
    """基于 LangChain ``RecursiveCharacterTextSplitter`` 的递归切分实现。

    职责：按分隔符优先级把长文本递归切分为不超过 ``chunk_size`` 的片段，相邻片段保留
    ``chunk_overlap`` 个字符的重叠以维持上下文连续性。

    设计原则：
    - **显式优先**：构造函数参数 > ``settings.ingestion`` > 模块默认值；测试不必构造
      Settings 也能精确控制切分参数。
    - **边界优先**：分隔符列表从段落开始，尽量让块以自然语义结束，而不是硬切字符。
    - **可预测**：``length_function=len``、``is_separator_regex=False``，长度与分隔符
      语义完全确定，不受 locale 或正则转义影响。

    Attributes:
        settings: 构造时传入的配置对象；None 表示完全使用显式参数/默认值。
        chunk_size: 生效的目标块长度（字符数）。
        chunk_overlap: 生效的相邻块重叠长度（字符数），保证 ``< chunk_size``。
        separators: 生效的分隔符优先级列表（已复制，外部修改入参不会影响本实例）。

    Example:
        >>> splitter = RecursiveSplitter(settings=None, chunk_size=60, chunk_overlap=10)
        >>> chunks = splitter.split_text("第一段内容。\\n\\n" + "第二段内容。" * 20)
        >>> len(chunks) > 1
        True
        >>> all(chunk.strip() for chunk in chunks)
        True

    Note:
        ``trace`` 参数只用于 debug 日志，不参与切分决策；切分是纯本地 CPU 计算，
        失败时统一包装 ``RuntimeError`` 并附带文本长度与当前参数，便于排障。
    """

    def __init__(
        self,
        settings: Settings | None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        separators: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """构造递归切分器。

        Args:
            settings: 全局配置；可为 None。非 None 且含 ``ingestion`` 段时，其
                ``chunk_size`` / ``chunk_overlap`` 作为第二优先级来源。
            chunk_size: 显式块长度（字符）；None 表示走解析链。
            chunk_overlap: 显式重叠长度（字符）；None 表示走解析链。
            separators: 显式分隔符优先级列表；None 表示使用 ``DEFAULT_SEPARATORS``。
            **kwargs: 预留扩展参数，当前忽略。

        Returns:
            无（构造函数返回实例本身）。

        Raises:
            ImportError: ``langchain-text-splitters`` 未安装时。
            ValueError: ``chunk_size`` 非正整数、``chunk_overlap`` 为负或
                ``chunk_overlap >= chunk_size`` 时。

        Note:
            参数校验发生在构造期而非 ``split_text`` 期：配置错误应当在流水线启动时就暴露，
            而不是处理到第 100 个文件时才失败。
        """
        # Step 1: 硬依赖检查——没有 LangChain 无法递归切分，构造期给出安装提示。
        if not LANGCHAIN_AVAILABLE:
            raise ImportError(
                "langchain-text-splitters is required by RecursiveSplitter but is not "
                "installed. Install it with: pip install 'langchain-text-splitters>=0.3.0'"
            )

        # Step 2: 保存配置引用（只读使用，不修改 frozen Settings）。
        self.settings: Settings | None = settings
        self.chunk_size: int = self._resolve_chunk_size(settings, chunk_size)
        self.chunk_overlap: int = self._resolve_chunk_overlap(settings, chunk_overlap)

        # Step 3: 统一校验参数关系——overlap 必须严格小于 size，否则 LangChain 行为未定义。
        self._validate_params(self.chunk_size, self.chunk_overlap)

        # Step 4: 分隔符做浅拷贝，避免调用方后续修改传入列表影响已构造的实例。
        self.separators: list[str] = (
            list(separators) if separators is not None else list(DEFAULT_SEPARATORS)
        )

        # Step 5: 构造底层切分器；长度函数固定 len，分隔符按字面量匹配（非正则）。
        self._splitter: Any = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False,
        )

        # Step 6: 保留 kwargs 的显式说明——当前不支持任何额外参数，避免调用方误以为生效。
        if kwargs:
            logger.debug("Ignoring unsupported RecursiveSplitter options: %s", sorted(kwargs))

    @staticmethod
    def _resolve_chunk_size(settings: Settings | None, explicit: int | None) -> int:
        """按解析链确定生效的 ``chunk_size``。

        Args:
            settings: 全局配置；可为 None。
            explicit: 显式传入的块长度；None 表示继续沿解析链查找。

        Returns:
            生效的块长度（字符数）：显式参数 → ``settings.ingestion.chunk_size`` →
            ``DEFAULT_CHUNK_SIZE``。

        Raises:
            无。返回值是否合法交由 :meth:`_validate_params` 统一校验。

        Note:
            这里不校验类型：把"解析"和"校验"分开，才能让错误信息统一且只写一处。
        """
        # Step 1: 显式参数优先级最高——测试与调用方覆盖配置时最直观。
        if explicit is not None:
            return explicit

        # Step 2: 其次读 settings.ingestion；ingestion 段是 Optional，必须逐层判空。
        if settings is not None and settings.ingestion is not None:
            configured = settings.ingestion.chunk_size
            if configured is not None:
                return configured

        # Step 3: 配置缺省时用模块默认值，保证"不传任何参数"也能工作。
        return DEFAULT_CHUNK_SIZE

    @staticmethod
    def _resolve_chunk_overlap(settings: Settings | None, explicit: int | None) -> int:
        """按解析链确定生效的 ``chunk_overlap``。

        Args:
            settings: 全局配置；可为 None。
            explicit: 显式传入的重叠长度；None 表示继续沿解析链查找。

        Returns:
            生效的重叠长度：显式参数 → ``settings.ingestion.chunk_overlap`` →
            ``DEFAULT_CHUNK_OVERLAP``。

        Raises:
            无。合法性由 :meth:`_validate_params` 校验。

        Note:
            与 ``chunk_size`` 的解析链保持完全对称，避免"一个参数读配置、另一个不读"的
            隐性不一致。
        """
        # Step 1: 显式参数优先。
        if explicit is not None:
            return explicit

        # Step 2: 读取配置中的 overlap；同样逐层判空。
        if settings is not None and settings.ingestion is not None:
            configured = settings.ingestion.chunk_overlap
            if configured is not None:
                return configured

        # Step 3: 配置缺省时用模块默认值。
        return DEFAULT_CHUNK_OVERLAP

    @staticmethod
    def _validate_params(chunk_size: int, chunk_overlap: int) -> None:
        """校验切分参数的类型与大小关系。

        Args:
            chunk_size: 块长度（字符）。
            chunk_overlap: 相邻块重叠长度（字符）。

        Returns:
            None。

        Raises:
            ValueError: ``chunk_size`` 不是正整数，或 ``chunk_overlap`` 不是非负整数，
                或 ``chunk_overlap >= chunk_size`` 时。

        Note:
            ``bool`` 是 ``int`` 的子类，必须显式排除——``True`` 当 chunk_size 显然是误用。
        """
        # Step 1: chunk_size 必须是正整数（bool 先排除，否则 True 会被当作 1 放过）。
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")

        # Step 2: chunk_overlap 必须是非负整数（0 表示不重叠，是合法配置）。
        if (
            isinstance(chunk_overlap, bool)
            or not isinstance(chunk_overlap, int)
            or chunk_overlap < 0
        ):
            raise ValueError(
                f"chunk_overlap must be a non-negative integer, got {chunk_overlap!r}"
            )

        # Step 3: 重叠必须严格小于块长，否则窗口无法前进（LangChain 会抛更难懂的错误）。
        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size, "
                f"got chunk_overlap={chunk_overlap} >= chunk_size={chunk_size}"
            )

    def split_text(self, text: str, trace: Any = None, **kwargs: Any) -> list[str]:
        """把文本递归切分为若干片段。

        Args:
            text: 待切分文本；必须非空且不是纯空白。
            trace: 可选 TraceContext，仅用于 debug 日志。
            **kwargs: 预留扩展参数，当前忽略。

        Returns:
            非空字符串列表；LangChain 返回空列表时回退为 ``[text]``，保证至少一个 chunk。

        Raises:
            ValueError: ``text`` 为空、纯空白或不是字符串时（由 ``validate_text`` 抛出）。
            RuntimeError: 底层切分器执行失败，或输出不满足契约（空列表兜底后仍异常）时。
                异常消息包含文本长度与当前 ``chunk_size`` / ``chunk_overlap``。

        Note:
            输入校验放在 try 之外：调用方传错参数应当得到 ``ValueError``，而不是被包装成
            "切分器内部故障"的 ``RuntimeError``。
        """
        # Step 1: 输入校验在 try 之外——空文本是调用方错误，保持 ValueError 语义。
        self.validate_text(text)

        try:
            # Step 2: 调用 LangChain 切分；其内部按分隔符优先级递归下降。
            raw_chunks = self._splitter.split_text(text)

            # Step 3: 空返回兜底为 [text]——某些实现面对极短/特殊文本会返回空列表，
            # 但契约要求至少一个 chunk，否则 DocumentChunker 会把整篇文档丢掉。
            if not raw_chunks:
                logger.debug("LangChain returned no chunks; falling back to the full text")
                raw_chunks = [text]

            # Step 4: 共享输出校验，保证非空列表 + 每项非空字符串。
            chunks = self.validate_chunks(raw_chunks)
        except Exception as exc:
            # Step 5: 任何底层异常都带上文本长度与参数上下文，排障时无需反复复现。
            raise RuntimeError(
                f"Failed to split text (length={len(text)}, chunk_size={self.chunk_size}, "
                f"chunk_overlap={self.chunk_overlap}, separators={len(self.separators)}): {exc}"
            ) from exc

        # Step 6: trace 只做旁路记录——切分结果不因 trace 存在与否而改变。
        if trace is not None:
            logger.debug(
                "RecursiveSplitter produced %d chunks under trace %s",
                len(chunks),
                getattr(trace, "trace_id", "-"),
            )

        return chunks
