"""QueryProcessor（src/core/query_engine/query_processor.py）的单元测试。

覆盖点（对应 PROJECT_SPEC 7.2）：

- ``collection:papers`` / ``tag:a,b`` 等过滤语法的抽取、键名归一与从查询串中剔除；
- 中文/英文停用词过滤、大小写保留与小写去重、``max_keywords`` 截断；
- 空查询的契约（空 keywords/filters，不抛异常）与非字符串入参的 ``ValueError``；
- 运行期 ``add_stopwords`` / ``remove_stopwords`` 与工厂参数覆盖。

测试完全离线：这里只依赖共享分词器（本地 jieba），不触碰任何外部服务。
"""

from __future__ import annotations

import pytest

from src.core.query_engine.query_processor import (
    DEFAULT_STOPWORDS,
    QueryProcessor,
    QueryProcessorConfig,
    create_query_processor,
)

pytestmark = pytest.mark.unit


def test_parses_collection_and_tag_filters() -> None:
    """``collection:papers tag:a,b`` 应解析为 collection + tags 列表，且无关键词。"""
    processed = QueryProcessor().process("collection:papers tag:a,b")

    assert processed.filters == {"collection": "papers", "tags": ["a", "b"]}
    assert processed.keywords == []
    assert processed.original_query == "collection:papers tag:a,b"


def test_filter_key_aliases_are_normalized() -> None:
    """别名键（col/t/src）必须归一成下游认识的规范键名，自定义键原样保留。"""
    processed = QueryProcessor().process("col:x t:pdf src:docs/a.pdf tag:a,b author:smith")

    assert processed.filters["collection"] == "x"
    assert processed.filters["doc_type"] == "pdf"
    assert processed.filters["source_path"] == "docs/a.pdf"
    assert processed.filters["tags"] == ["a", "b"]
    # 未在别名表里的键保持用户写法，交给 HybridSearch 的精确匹配分支。
    assert processed.filters["author"] == "smith"


def test_filter_syntax_is_removed_from_query() -> None:
    """过滤语法必须从查询串中删除，不能残留 ``collection`` / ``papers`` 关键词。"""
    processed = QueryProcessor().process("RAG 的论文 collection:papers")

    assert processed.keywords == ["RAG", "论文"]
    assert "papers" not in processed.keywords
    assert "collection" not in processed.keywords


def test_tag_values_drop_empty_items() -> None:
    """``tag:a,,b`` 的连续逗号只产生有效标签。"""
    processed = QueryProcessor().process("tag:a,,b")

    assert processed.filters == {"tags": ["a", "b"]}


def test_repeated_filter_key_keeps_last_value() -> None:
    """同名过滤器后出现者覆盖先出现者（规格约定的覆盖语义）。"""
    processed = QueryProcessor().process("tag:x tag:y")

    assert processed.filters == {"tags": ["y"]}


def test_chinese_and_english_stopwords_are_filtered() -> None:
    """疑问词/助词/英文虚词都不应进入 BM25 关键词列表。"""
    chinese = QueryProcessor().process("什么是 RAG 的检索")
    english = QueryProcessor().process("What is RAG")

    assert "什么" not in chinese.keywords
    assert "的" not in chinese.keywords
    assert "RAG" in chinese.keywords
    assert english.keywords == ["RAG"]


def test_keyword_case_is_preserved_and_deduped_case_insensitively() -> None:
    """关键词保留首次出现的原形，重复项按小写判定后只保留一个。"""
    processed = QueryProcessor().process("RAG rag Rag machine-learning")

    assert processed.keywords == ["RAG", "machine-learning"]


def test_max_keywords_truncates_in_original_order() -> None:
    """``max_keywords`` 按原文出现顺序截断，不是随机/字母序。"""
    processor = create_query_processor(max_keywords=2)
    processed = processor.process("RAG BM25 dense sparse")

    assert processed.keywords == ["RAG", "BM25"]


def test_whitespace_is_collapsed_but_original_query_kept() -> None:
    """空白折叠只影响解析；``original_query`` 必须是用户原样输入。"""
    raw = "  RAG   检索  "
    processed = QueryProcessor().process(raw)

    assert processed.keywords == ["RAG", "检索"]
    assert processed.original_query == raw


@pytest.mark.parametrize("query", ["", "   ", "\n\t "])
def test_empty_query_returns_empty_contract(query: str) -> None:
    """空查询返回空 keywords/filters（不抛错），供 MCP 层决定如何提示。"""
    processed = QueryProcessor().process(query)

    assert processed.keywords == []
    assert processed.filters == {}
    assert processed.expanded_terms == []
    assert processed.original_query == query


def test_non_string_query_raises_value_error() -> None:
    """非字符串入参是调用方错误，必须显式抛 ``ValueError``。"""
    with pytest.raises(ValueError, match="Query must be a string"):
        QueryProcessor().process(None)  # type: ignore[arg-type]


def test_filter_parsing_can_be_disabled() -> None:
    """关闭过滤解析后，``key:value`` 整串都当普通查询文本处理。"""
    processor = create_query_processor(enable_filter_parsing=False)
    processed = processor.process("collection:papers")

    assert processed.filters == {}
    assert processed.keywords == ["collection", "papers"]


def test_add_and_remove_stopwords_at_runtime() -> None:
    """运行期增删停用词立即生效，且删除后关键词恢复。"""
    processor = QueryProcessor()

    processor.add_stopwords(["RAG"])
    assert processor.process("RAG BM25").keywords == ["BM25"]

    processor.remove_stopwords(["rag"])
    assert processor.process("RAG BM25").keywords == ["RAG", "BM25"]


def test_custom_stopwords_replace_default_table() -> None:
    """工厂传入的 stopwords 是**替换**默认表，而不是追加。"""
    processor = create_query_processor(stopwords={"rag"})
    processed = processor.process("RAG 的检索")

    assert "RAG" not in processed.keywords
    # 默认表已被替换，中文助词 "的" 不再被过滤。
    assert "的" in processed.keywords


def test_config_validation_rejects_non_positive_values() -> None:
    """``max_keywords`` / ``min_keyword_length`` 必须是正整数。"""
    with pytest.raises(ValueError, match="max_keywords must be a positive integer"):
        QueryProcessorConfig(max_keywords=0)
    with pytest.raises(ValueError, match="min_keyword_length must be a positive integer"):
        QueryProcessorConfig(min_keyword_length=0)


def test_config_exposes_default_stopwords_copy() -> None:
    """默认配置持有 DEFAULT_STOPWORDS 的独立拷贝，实例间互不污染。"""
    config = QueryProcessorConfig()
    config.stopwords.add("__probe__")

    assert "__probe__" in config.stopwords
    assert "__probe__" not in DEFAULT_STOPWORDS


def test_processor_config_property_returns_same_object() -> None:
    """``config`` property 返回构造时使用的同一配置对象（运行期可变）。"""
    config = QueryProcessorConfig(max_keywords=5)
    processor = QueryProcessor(config=config)

    assert processor.config is config
