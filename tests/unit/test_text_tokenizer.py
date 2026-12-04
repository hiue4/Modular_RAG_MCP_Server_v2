"""BM25 共享分词器（src/core/text_tokenizer.py）的单元测试。

覆盖点（对应规格 7.1 的历史缺陷清单）：

- ASCII 复合词不被 jieba 切碎（``machine-learning`` / ``GPT-4``）。
- CJK 单字不被最小长度过滤误杀。
- 顺序与重复保留；标点/空白丢弃；lowercase 开关生效。

设计原则：
- 只断言稳定行为：jieba 的细分结果可能随词典版本变化，因此整句断言只用在
  规格里写死的示例上，其余用"包含 / 不包含"式断言。
"""

from __future__ import annotations

from src.core.text_tokenizer import DEFAULT_MIN_TERM_LENGTH, tokenize


def test_spec_example() -> None:
    """规格 7.1 写死的示例必须逐字通过。"""
    assert tokenize("machine-learning 与 GPT-4") == ["machine-learning", "与", "gpt-4"]


def test_empty_and_punctuation_only() -> None:
    """空文本 / 纯标点必须返回空列表，而不是 [''] 或异常。"""
    assert tokenize("") == []
    assert tokenize("   \n\t ") == []
    assert tokenize("，。！？—— …") == []


def test_cjk_single_char_is_kept() -> None:
    """中文单字是合法检索单位，绝不能被 min_term_length=2 过滤掉。"""
    assert tokenize("图") == ["图"]
    # 单字与复合词混排时，单字依然保留。
    assert "云" in tokenize("云原生架构")


def test_ascii_short_tokens_are_dropped() -> None:
    """ASCII 单字母 token 在默认 min_term_length=2 下被丢弃。"""
    tokens = tokenize("a b RAG")

    assert "a" not in tokens
    assert "b" not in tokens
    assert "rag" in tokens


def test_min_term_length_can_be_relaxed() -> None:
    """显式传 min_term_length=1 时单字母 ASCII token 应被保留。"""
    assert "a" in tokenize("a b", min_term_length=1)


def test_lowercase_toggle() -> None:
    """lowercase=False 时保留原始大小写（供 CLI/trace 展示）。"""
    assert tokenize("RAG 检索", lowercase=False)[0] == "RAG"
    assert tokenize("RAG 检索")[0] == "rag"


def test_order_and_duplicates_are_preserved() -> None:
    """分词结果保留出现顺序与重复：词频统计由调用方负责。"""
    tokens = tokenize("RAG 与 BM25 与 RAG")

    assert tokens.count("rag") == 2
    # "与" 出现在 "rag" 之后、"bm25" 之前。
    assert tokens.index("rag") < tokens.index("bm25")


def test_compound_words_keep_internal_separators() -> None:
    """复合词内部的 . _ - 必须保留（v4.1 / node.js / machine-learning）。"""
    tokens = tokenize("v4.1 node.js machine-learning")

    assert "v4.1" in tokens
    assert "node.js" in tokens
    assert "machine-learning" in tokens


def test_trailing_period_is_stripped() -> None:
    """句尾点号要去掉，但内部点（v4.1）要保留。"""
    tokens = tokenize("demo. v4.1")

    assert "demo" in tokens
    assert "v4.1" in tokens
    assert "demo." not in tokens


def test_default_min_term_length_constant() -> None:
    """默认最小长度常量必须是 2（契约值，防止被顺手改成 3）。"""
    assert DEFAULT_MIN_TERM_LENGTH == 2


def test_non_string_input_is_safe() -> None:
    """非字符串输入返回空列表而非抛异常（metadata 取值可能是 None）。"""
    assert tokenize(None) == []  # type: ignore[arg-type]
