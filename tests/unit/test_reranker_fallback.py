"""CoreReranker 降级测试：后端异常 → 原序返回 + used_fallback 与 metadata 标记。

为什么需要这个文件
------------------
精排是最容易失败的一环（模型未下载、LLM 超时、Key 过期）。查询链路必须"可失败"：
后端异常时返回原序并打上可观测标记，而不是让整个查询报错。规格要求降级结果满足：
``used_fallback=True``、``fallback_reason`` 非空、每条 metadata 含
``reranked=False`` / ``rerank_fallback=True``，且输入对象不被污染。

设计原则：
- 注入假后端（成功/失败两种），不创建真实模型、不发网络请求。
- 同时验证成功路径的 metadata（reranked=True / rerank_score / original_score），
  避免测试只覆盖降级而漏掉正常语义。
- 显式断言"原始 RetrievalResult 未被修改"，这是 Dashboard 做前后对比的前提。

注意事项：
- CoreReranker 在结果 ≤ 1 条时短路，不会调用后端；降级测试必须提供 ≥ 2 条。
- ``fallback_on_error=False`` 时抛 ``RerankError``，这是调用方显式要求"失败即报错"。
"""

from __future__ import annotations

from typing import Any

import pytest

from src.core.query_engine.reranker import CoreReranker, RerankConfig, RerankError
from src.core.types import RetrievalResult
from src.libs.reranker.base_reranker import BaseReranker

pytestmark = pytest.mark.unit


class _FailingReranker(BaseReranker):
    """精排后端替身：rerank 必定抛错，用于验证降级。"""

    def __init__(self, message: str = "model unavailable") -> None:
        """保存错误信息。

        Args:
            message: 抛出异常时使用的文本。
        """
        self.message = message

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """模拟后端故障。

        Args:
            query: 忽略。
            candidates: 忽略。
            trace: 忽略。
            **kwargs: 忽略。

        Raises:
            RuntimeError: 总是抛出。
        """
        self.validate_query(query)
        self.validate_candidates(candidates)
        raise RuntimeError(self.message)


class _ScoringReranker(BaseReranker):
    """精排后端替身：按输入顺序给递增分数（最后一个最高）。"""

    def __init__(self) -> None:
        """初始化调用计数器。"""
        self.calls = 0

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """为每条候选写 rerank_score 并按分数降序返回。

        Args:
            query: 查询。
            candidates: 候选列表。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            新候选列表，最后一条分数最高。
        """
        self.validate_query(query)
        self.validate_candidates(candidates)
        self.calls += 1
        decorated = []
        for index, candidate in enumerate(candidates):
            copied = dict(candidate)
            copied["rerank_score"] = float(index + 1)
            decorated.append(copied)
        decorated.sort(key=lambda item: item["rerank_score"], reverse=True)
        return decorated


def _results() -> list[RetrievalResult]:
    """构造三条带 source_path 的检索结果（分数递减）。

    Returns:
        RetrievalResult 列表。
    """
    return [
        RetrievalResult(
            chunk_id=f"chunk-{index}",
            score=1.0 - index * 0.1,
            text=f"text-{index}",
            metadata={"source_path": "doc.pdf", "index": index},
        )
        for index in range(3)
    ]


def test_successful_rerank_sets_reranked_metadata() -> None:
    """验证契约：成功重排按后端顺序返回，metadata 追加三枚对比字段。"""
    backend = _ScoringReranker()
    reranker = CoreReranker(
        reranker=backend,
        config=RerankConfig(enabled=True, top_k=2),
    )

    result = reranker.rerank("q", _results())

    assert result.used_fallback is False
    assert result.fallback_reason is None
    assert result.original_order is False
    assert [item.chunk_id for item in result.results] == ["chunk-2", "chunk-1"]
    top = result.results[0]
    assert top.score == 3.0
    assert top.metadata["reranked"] is True
    assert top.metadata["rerank_score"] == 3.0
    assert top.metadata["original_score"] == pytest.approx(0.8)
    assert backend.calls == 1


def test_backend_failure_falls_back_to_original_order() -> None:
    """验证契约：后端抛错时返回原序 + used_fallback/fallback_reason 与降级标记。"""
    reranker = CoreReranker(
        reranker=_FailingReranker("model exploded"),
        config=RerankConfig(enabled=True, top_k=5),
    )
    originals = _results()

    result = reranker.rerank("q", originals)

    assert result.used_fallback is True
    assert result.original_order is True
    assert result.fallback_reason is not None
    assert "model exploded" in result.fallback_reason
    assert [item.chunk_id for item in result.results] == ["chunk-0", "chunk-1", "chunk-2"]
    assert [item.score for item in result.results] == [1.0, pytest.approx(0.9), pytest.approx(0.8)]
    for item in result.results:
        assert item.metadata["reranked"] is False
        assert item.metadata["rerank_fallback"] is True
        assert item.metadata["source_path"] == "doc.pdf"


def test_fallback_does_not_mutate_original_results() -> None:
    """验证契约：降级标记写在副本上，输入 RetrievalResult 的 metadata 保持干净。"""
    originals = _results()
    reranker = CoreReranker(
        reranker=_FailingReranker(),
        config=RerankConfig(enabled=True),
    )

    reranker.rerank("q", originals)

    for item in originals:
        assert "reranked" not in item.metadata
        assert "rerank_fallback" not in item.metadata


def test_fallback_respects_top_k_truncation() -> None:
    """验证契约：降级结果同样按 top_k 截断，且保持原顺序。"""
    reranker = CoreReranker(
        reranker=_FailingReranker(),
        config=RerankConfig(enabled=True, top_k=2),
    )

    result = reranker.rerank("q", _results())

    assert [item.chunk_id for item in result.results] == ["chunk-0", "chunk-1"]


def test_fallback_disabled_raises_rerank_error() -> None:
    """验证契约：fallback_on_error=False 时后端异常转成 RerankError 并保留 cause。"""
    reranker = CoreReranker(
        reranker=_FailingReranker("boom"),
        config=RerankConfig(enabled=True, fallback_on_error=False),
    )

    with pytest.raises(RerankError) as excinfo:
        reranker.rerank("q", _results())

    assert "Rerank failed" in str(excinfo.value)
    assert "boom" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_single_result_short_circuits_without_backend_call() -> None:
    """验证契约：单条结果无排序空间，直接原序返回且不调用后端。"""
    backend = _FailingReranker()
    reranker = CoreReranker(reranker=backend, config=RerankConfig(enabled=True))

    result = reranker.rerank("q", _results()[:1])

    assert result.used_fallback is False
    assert result.original_order is True
    assert [item.chunk_id for item in result.results] == ["chunk-0"]


def test_disabled_configuration_is_passthrough() -> None:
    """验证契约：enabled=False 时即使注入后端也不调用，原序返回。"""
    backend = _FailingReranker()
    reranker = CoreReranker(
        reranker=backend, config=RerankConfig(enabled=False, top_k=5)
    )

    result = reranker.rerank("q", _results())

    assert reranker.is_enabled is False
    assert result.used_fallback is False
    assert [item.chunk_id for item in result.results] == ["chunk-0", "chunk-1", "chunk-2"]


def test_empty_results_return_empty_rerank_result() -> None:
    """验证契约：空输入返回空结果，不调用后端。"""
    reranker = CoreReranker(reranker=_FailingReranker(), config=RerankConfig(enabled=True))

    result = reranker.rerank("q", [])

    assert result.results == []
    assert result.used_fallback is False
    assert result.original_order is True


def test_invalid_results_or_top_k_raise_value_error() -> None:
    """验证契约：results 非 list 或 top_k 为负/非整数时抛 ValueError。"""
    reranker = CoreReranker(reranker=_FailingReranker(), config=RerankConfig(enabled=True))

    with pytest.raises(ValueError):
        reranker.rerank("q", "not-a-list")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        reranker.rerank("q", _results(), top_k=-1)
    with pytest.raises(ValueError):
        reranker.rerank("q", _results(), top_k=True)  # type: ignore[arg-type]
