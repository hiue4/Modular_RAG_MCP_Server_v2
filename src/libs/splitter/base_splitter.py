"""Splitter 抽象基类：定义"长文本 → 纯字符串片段列表"的统一契约。

为什么存在这个模块
------------------
切分质量直接决定召回质量：块太大，向量被多个主题稀释；块太小，上下文断裂。把切分策略
抽象成可插拔组件后，``DocumentChunker`` 只依赖本基类，换切分算法（递归 / 语义 / 固定
窗口）不需要改流水线。

**为什么返回纯字符串而不是 Chunk**：``chunk_id`` 生成、metadata 继承、块内图片子集
裁剪都是 :class:`src.ingestion.chunking.document_chunker.DocumentChunker` 的职责。
Splitter 若直接构造 Chunk，就必须知道 doc_id / source_path / chunk_index 等上层概念，
既产生循环依赖，也无法用一段裸字符串做单元测试。因此本层只回答"文本怎么切"。

设计原则：
- **输入校验前置**：空文本/空白文本是调用方 bug，必须在切分前抛 ``ValueError``。
- **输出校验兜底**：不同切分器可能返回空列表或空串；基类统一收口，保证调用方拿到的
  一定是"非空列表 + 每项非空字符串"。
- **trace 可选**：trace 只用于可观测性，不能成为调用负担或影响切分结果。

注意事项：
- ``validate_text`` / ``validate_chunks`` 是**共享**校验入口（规格 8.4）：子类必须调用，
  不要各自实现一套，否则"空块"会从某个 provider 悄悄漏进流水线。
- 本层不修改文本内容（不 strip、不替换空白），只做判定；任何内容变换属于 Transform 层。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.observability.logger import get_logger

logger = get_logger("modular-rag.libs.splitter")


class BaseSplitter(ABC):
    """所有切分器实现的抽象基类。

    职责：把一段非空文本切成若干字符串片段，并统一输入/输出校验语义。

    设计原则：
    - **契约最小**：只有一个抽象方法 ``split_text``，参数保留 ``trace`` 与 ``**kwargs``
      以兼容不同实现的可选配置。
    - **纯函数倾向**：切分不产生副作用（不写盘、不改全局状态），同一输入应得到同一输出。

    Attributes:
        无。基类不保存切分配置；具体参数（chunk_size / overlap / separators）由实现类
        的构造函数持有。

    Example:
        >>> class TwoPartSplitter(BaseSplitter):
        ...     def split_text(self, text, trace=None, **kwargs):
        ...         self.validate_text(text)
        ...         middle = len(text) // 2
        ...         return self.validate_chunks([text[:middle], text[middle:]])
        >>> chunks = TwoPartSplitter().split_text("abcdefghij")
        >>> chunks
        ['abcde', 'fghij']

    Note:
        返回值是**纯字符串列表**，顺序与原文一致；下游 DocumentChunker 依赖该顺序生成
        递增的 ``chunk_index``。
    """

    @abstractmethod
    def split_text(self, text: str, trace: Any = None, **kwargs: Any) -> list[str]:
        """把文本切分为若干片段（纯字符串列表）。

        Args:
            text: 待切分的非空文本。
            trace: 可选 TraceContext，仅用于链路追踪；None 表示不追踪。
            **kwargs: 预留的实现相关可选参数（如 keep_separator），基类不解释。

        Returns:
            非空字符串列表，顺序与原文一致；每项都是非空 ``str``。

        Raises:
            ValueError: ``text`` 为空、纯空白或不是字符串时。
            RuntimeError: 底层切分器执行失败时。
        """
        # 抽象方法：子类必须覆盖；这里只固定签名与文档，不提供默认切分策略。
        raise NotImplementedError

    @staticmethod
    def validate_text(text: str) -> str:
        """校验待切分文本的类型与非空性。

        Args:
            text: 待校验文本。

        Returns:
            原样返回输入的 ``text``，便于调用方链式使用（``self.validate_text(text)``）。

        Raises:
            ValueError: ``text`` 不是 ``str``，或去除首尾空白后为空时。

        Note:
            纯空白文本在 LangChain 中会返回空列表，若不在入口拦下，错误会延迟到
            "切分结果为空"时爆发，堆栈距离真正的调用方很远。
        """
        # Step 1: 类型检查——传 None/bytes 属于调用方 bug，必须立刻说清楚。
        if not isinstance(text, str):
            raise ValueError(f"Text must be a str, got {type(text).__name__}")

        # Step 2: 空/纯空白文本切分后必然没有有效内容，提前失败比下游拿到空列表更好。
        if not text.strip():
            raise ValueError("Text must not be empty or whitespace-only")

        return text

    @staticmethod
    def validate_chunks(chunks: list[str]) -> list[str]:
        """校验切分结果结构（非空列表 + 每项非空字符串）。

        Args:
            chunks: 切分器返回的候选片段列表。

        Returns:
            原样返回 ``chunks``，便于 ``return self.validate_chunks(...)``。

        Raises:
            ValueError: ``chunks`` 不是 list、为空列表、含非字符串项或含空/纯空白项时。

        Note:
            这里只做判定不做清洗：若某个切分器产生了空块，应当修实现，而不是在基类悄悄
            过滤——静默过滤会掩盖问题并让 chunk 数对不上 trace 记录。
        """
        # Step 1: 结果必须是列表（防止实现返回 str 被误当作"字符列表"）。
        if not isinstance(chunks, list):
            raise ValueError(f"Chunks must be a list, got {type(chunks).__name__}")

        # Step 2: 空列表意味着整段文本丢失，属于严重错误。
        if not chunks:
            raise ValueError("Splitter returned no chunks")

        # Step 3: 逐项检查类型与非空，错误信息带上索引便于定位是哪个分隔符导致空块。
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, str):
                raise ValueError(
                    f"Chunk at index {index} must be a str, got {type(chunk).__name__}"
                )
            if not chunk.strip():
                raise ValueError(f"Chunk at index {index} is empty or whitespace-only")

        return chunks
