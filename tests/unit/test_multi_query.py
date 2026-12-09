"""查询改写（``QueryRewriter``）与多查询检索（``MultiQuerySearch``）的单元测试。

覆盖点：

- 关闭时只返回原始 query；
- ``rule`` 模式产出关键词变体，且去掉疑问词；
- ``llm`` 模式严格解析 JSON（含 Markdown 围栏 / 前后杂文本），并写入缓存；
- LLM 失败时降级为"只用原始 query"，不抛异常；
- 多查询：单变体直接返回、多变体走 RRF 融合、单变体失败不影响整体；
- 全部失败时抛 RuntimeError（系统性问题必须暴露）。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.core.query_engine.multi_query import MultiQuerySearch
from src.core.query_engine.query_rewriter import QueryRewriter
from src.core.settings import load_settings
from src.core.types import RetrievalResult

pytestmark = pytest.mark.unit


def _settings(**overrides: Any):
    """构造带 multi_query 配置的 Settings。"""
    base = load_settings()
    config: dict[str, Any] = {"enabled": True, "mode": "rule", "max_variants": 3}
    config.update(overrides)
    return replace(base, retrieval=replace(base.retrieval, multi_query=config))


class _FakeLLM:
    """返回固定内容的假 LLM。"""

    def __init__(self, content: str = '["变体一", "变体二"]', error: Exception | None = None) -> None:
        """保存返回值与异常。"""
        self.content = content
        self.error = error
        self.calls = 0

    def chat(self, messages: Any, **kwargs: Any) -> Any:
        """返回预置响应。"""
        self.calls += 1
        if self.error is not None:
            raise self.error

        class _Resp:
            content = self.content
            model = "fake-model"
            usage = {"prompt_tokens": 20, "completion_tokens": 10}

        return _Resp()


class _FakeSearch:
    """按 variant 返回预置结果的假 HybridSearch。"""

    def __init__(self, mapping: dict[str, list[RetrievalResult]], error: Exception | None = None) -> None:
        """保存映射与可选异常。"""
        self.mapping = mapping
        self.error = error
        self.queries: list[str] = []

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: Any = None,
        trace: Any = None,
    ) -> list[RetrievalResult]:
        """记录 query 并返回对应结果。"""
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return list(self.mapping.get(query, []))


class _FixedRewriter:
    """返回固定变体列表的假改写器。"""

    def __init__(self, variants: list[str]) -> None:
        """保存变体。"""
        self.variants = variants

    def rewrite(self, query: str) -> list[str]:
        """忽略输入，返回预置变体。"""
        return list(self.variants)


def _hit(chunk_id: str) -> RetrievalResult:
    """构造一条检索结果。"""
    return RetrievalResult(
        chunk_id=chunk_id,
        score=1.0,
        text=f"text-{chunk_id}",
        metadata={"source_path": "doc.pdf"},
    )


# ---------------------------------------------------------------- QueryRewriter
def test_disabled_returns_original_only() -> None:
    """关闭时不做任何扩展。"""
    rewriter = QueryRewriter(_settings(enabled=False))

    assert rewriter.rewrite("怎么推转移方程") == ["怎么推转移方程"]


def test_rule_mode_extracts_keywords() -> None:
    """规则模式去掉疑问词，产出关键词式变体。"""
    rewriter = QueryRewriter(_settings(mode="rule"))

    variants = rewriter.rewrite("动态规划怎么推转移方程")

    assert variants[0] == "动态规划怎么推转移方程"
    assert len(variants) >= 2
    assert "怎么" not in variants[1]


def test_llm_mode_parses_fenced_json_and_caches(tmp_path) -> None:
    """LLM 模式能剥掉 Markdown 围栏解析数组，并写入缓存避免重复调用。"""
    fake = _FakeLLM(content='```json\n["状态转移方程怎么推导", "动态规划递推关系"]\n```')
    rewriter = QueryRewriter(_settings(mode="llm"), llm=fake)
    rewriter.cache_dir = tmp_path

    first = rewriter.rewrite("怎么推转移方程")
    assert first[1:] == ["状态转移方程怎么推导", "动态规划递推关系"]
    assert fake.calls == 1

    second = QueryRewriter(_settings(mode="llm"), llm=fake)
    second.cache_dir = tmp_path
    assert second.rewrite("怎么推转移方程")[1:] == first[1:]
    assert fake.calls == 1  # 命中缓存


def test_llm_failure_degrades_to_original(tmp_path) -> None:
    """LLM 抛异常时只用原始 query，不向上抛。"""
    rewriter = QueryRewriter(_settings(mode="llm"), llm=_FakeLLM(error=RuntimeError("boom")))
    rewriter.cache_dir = tmp_path

    assert rewriter.rewrite("问题") == ["问题"]


def test_malformed_llm_output_degrades_to_original(tmp_path) -> None:
    """模型输出不是 JSON 数组时降级，而不是抛错。"""
    rewriter = QueryRewriter(_settings(mode="llm"), llm=_FakeLLM(content="抱歉，我无法完成"))
    rewriter.cache_dir = tmp_path

    assert rewriter.rewrite("问题") == ["问题"]


def test_variant_count_is_capped(tmp_path) -> None:
    """额外变体数受 max_variants 限制。"""
    fake = _FakeLLM(content='["a", "b", "c", "d", "e", "f"]')
    rewriter = QueryRewriter(_settings(mode="llm", max_variants=2), llm=fake)
    rewriter.cache_dir = tmp_path

    variants = rewriter.rewrite("q")

    assert len(variants) == 3  # 原始 + 2 变体


# ------------------------------------------------------------- MultiQuerySearch
def test_single_variant_returns_directly() -> None:
    """只有一个变体时不做二次融合。"""
    search = _FakeSearch({"q": [_hit("a"), _hit("b")]})
    multi = MultiQuerySearch(search, _FixedRewriter(["q"]), per_variant_k=10)  # type: ignore[arg-type]

    results = multi.search("q", top_k=5)

    assert [item.chunk_id for item in results] == ["a", "b"]


def test_multiple_variants_are_fused() -> None:
    """多个变体的结果被融合去重，命中多个变体的 chunk 排更前。"""
    search = _FakeSearch(
        {
            "q": [_hit("a"), _hit("b")],
            "q1": [_hit("b"), _hit("c")],
            "q2": [_hit("b"), _hit("d")],
        }
    )
    multi = MultiQuerySearch(
        search, _FixedRewriter(["q", "q1", "q2"]), per_variant_k=10  # type: ignore[arg-type]
    )

    results = multi.search("q", top_k=10)

    ids = [item.chunk_id for item in results]
    assert ids[0] == "b"  # 三个变体都命中，融合分最高
    assert set(ids) == {"a", "b", "c", "d"}
    assert search.queries == ["q", "q1", "q2"]


def test_failed_variant_is_skipped() -> None:
    """某变体检索失败时，其余变体照常返回。"""
    search = _FakeSearch({"q1": [_hit("x")]})
    multi = MultiQuerySearch(search, _FixedRewriter(["q", "q1"]), per_variant_k=10)  # type: ignore[arg-type]

    results = multi.search("q", top_k=5)

    assert [item.chunk_id for item in results] == ["x"]


def test_all_variants_empty_raises() -> None:
    """全部变体都没有召回时抛 RuntimeError（系统性问题）。"""
    search = _FakeSearch({})
    multi = MultiQuerySearch(search, _FixedRewriter(["q"]), per_variant_k=10)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="All query variants failed"):
        multi.search("q", top_k=5)


def test_invalid_per_variant_k_raises() -> None:
    """非法 per_variant_k 在构造期报错。"""
    with pytest.raises(ValueError, match="per_variant_k"):
        MultiQuerySearch(_FakeSearch({}), _FixedRewriter(["q"]), per_variant_k=0)  # type: ignore[arg-type]
