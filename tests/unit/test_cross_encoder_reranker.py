"""CrossEncoderReranker 单元测试：批量打分、降序重排、top_k 与失败语义。

为什么需要这个文件
------------------
Cross-Encoder 是"高精度但较慢"的精排后端，它的核心性能契约是**一次批量 predict**
（而不是逐条推理），排序契约是 ``rerank_score`` 降序且不覆盖原 ``score``。
失败语义同样关键：模型异常必须抛 ``CrossEncoderRerankError``，绝不能内部静默降级——
是否回退由 CoreReranker 统一决策。

设计原则：
- 通过 ``model=`` 注入假模型，完全绕开 sentence-transformers 与权重下载。
- 假模型记录 ``predict`` 的入参，断言只调用一次、句对数量与文本正确。
- 覆盖 list / 二维数组 / 长度不匹配 / 非数值等输出形态，验证严格解析。

注意事项：
- ``timeout`` 只保存为属性，不做强制超时；测试只断言属性值。
- 排序是稳定的：同分时保持原始相对顺序，便于回归对比。
"""

from __future__ import annotations

from typing import Any

import pytest

from src.libs.reranker.cross_encoder_reranker import (
    CrossEncoderReranker,
    CrossEncoderRerankError,
    _candidate_text,
)

pytestmark = pytest.mark.unit


class _FakeModel:
    """可编程的 CrossEncoder 替身，记录 predict 调用。"""

    def __init__(self, scores: Any, error: Exception | None = None) -> None:
        """保存输出与可选异常。

        Args:
            scores: ``predict`` 的返回值。
            error: 非 None 时 ``predict`` 直接抛出。
        """
        self.scores = scores
        self.error = error
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> Any:
        """记录句对并返回预设结果。

        Args:
            pairs: ``(query, passage)`` 句对。

        Returns:
            预设 scores。

        Raises:
            Exception: ``error`` 非 None 时抛出。
        """
        self.calls.append(list(pairs))
        if self.error is not None:
            raise self.error
        return self.scores


def _candidates() -> list[dict[str, Any]]:
    """构造三条带原分数的候选（顺序即输入顺序）。

    Returns:
        候选列表。
    """
    return [
        {"id": "a", "text": "alpha passage", "score": 0.9},
        {"id": "b", "text": "beta passage", "score": 0.8},
        {"id": "c", "content": "gamma passage", "score": 0.7},
    ]


def test_batches_all_pairs_in_a_single_predict_call() -> None:
    """验证契约：一次 predict 覆盖全部 (query, passage) 句对，顺序与候选一致。"""
    model = _FakeModel([0.1, 0.2, 0.3])
    reranker = CrossEncoderReranker(model=model)

    reranker.rerank("my query", _candidates())

    assert len(model.calls) == 1
    assert model.calls[0] == [
        ("my query", "alpha passage"),
        ("my query", "beta passage"),
        ("my query", "gamma passage"),
    ]


def test_results_sorted_by_rerank_score_desc_and_original_score_preserved() -> None:
    """验证契约：按 rerank_score 降序，保留原 score，且每项写入新键。"""
    reranker = CrossEncoderReranker(model=_FakeModel([0.2, 0.9, 0.5]))

    results = reranker.rerank("q", _candidates())

    assert [item["id"] for item in results] == ["b", "c", "a"]
    assert [item["rerank_score"] for item in results] == [0.9, 0.5, 0.2]
    assert [item["score"] for item in results] == [0.8, 0.7, 0.9]
    assert all(item["rerank_score"] != item["score"] for item in results)


def test_top_k_truncates_after_sorting() -> None:
    """验证契约：top_k 在排序后截断，保留分值最高的若干条。"""
    reranker = CrossEncoderReranker(model=_FakeModel([0.1, 0.9, 0.5]))

    results = reranker.rerank("q", _candidates(), top_k=2)

    assert [item["id"] for item in results] == ["b", "c"]


def test_ties_are_stable() -> None:
    """验证契约：同分时保持原始相对顺序（稳定排序）。"""
    reranker = CrossEncoderReranker(model=_FakeModel([0.5, 0.5, 0.5]))

    results = reranker.rerank("q", _candidates())

    assert [item["id"] for item in results] == ["a", "b", "c"]


def test_two_dimensional_scores_use_first_column() -> None:
    """验证契约：部分模型返回 shape=(n,1)，取每项第 0 个元素作为分数。"""
    reranker = CrossEncoderReranker(model=_FakeModel([[0.1], [0.7], [0.3]]))

    results = reranker.rerank("q", _candidates())

    assert [item["rerank_score"] for item in results] == [0.7, 0.3, 0.1]


def test_empty_candidates_short_circuit_without_predict() -> None:
    """验证契约：空候选直接返回 ``[]``，不触发模型推理。"""
    model = _FakeModel([])
    reranker = CrossEncoderReranker(model=model)

    assert reranker.rerank("q", []) == []
    assert model.calls == []


def test_predict_failure_is_wrapped_and_propagated() -> None:
    """验证契约：模型异常抛 CrossEncoderRerankError（不内部降级）。"""
    reranker = CrossEncoderReranker(model=_FakeModel([], error=RuntimeError("gpu oom")))

    with pytest.raises(CrossEncoderRerankError) as excinfo:
        reranker.rerank("q", _candidates())

    message = str(excinfo.value)
    assert "predict failed" in message
    assert "gpu oom" in message


def test_score_count_mismatch_raises() -> None:
    """验证契约：输出条数与候选数不一致时抛 CrossEncoderRerankError，不能错位对齐。"""
    reranker = CrossEncoderReranker(model=_FakeModel([0.1, 0.2]))

    with pytest.raises(CrossEncoderRerankError) as excinfo:
        reranker.rerank("q", _candidates())

    assert "score count mismatch" in str(excinfo.value)


def test_malformed_scores_raise() -> None:
    """验证契约：输出不是可迭代数值时抛结构异常。"""
    reranker = CrossEncoderReranker(model=_FakeModel([0.1, "not-a-number", 0.3]))

    with pytest.raises(CrossEncoderRerankError) as excinfo:
        reranker.rerank("q", _candidates())

    assert "malformed scores" in str(excinfo.value)


def test_invalid_top_k_raises_value_error() -> None:
    """验证契约：top_k 非正整数（含 bool）时抛 ValueError。"""
    reranker = CrossEncoderReranker(model=_FakeModel([0.1, 0.2, 0.3]))

    for bad_top_k in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            reranker.rerank("q", _candidates(), top_k=bad_top_k)


def test_query_and_candidates_are_validated() -> None:
    """验证契约：空 query / 非列表候选在推理前抛 ValueError。"""
    model = _FakeModel([0.1])
    reranker = CrossEncoderReranker(model=model)

    with pytest.raises(ValueError):
        reranker.rerank("   ", _candidates())
    with pytest.raises(ValueError):
        reranker.rerank("q", "not-a-list")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        reranker.rerank("q", ["not-a-mapping"])  # type: ignore[list-item]
    assert model.calls == []


def test_injected_model_is_exposed_and_timeout_is_advisory() -> None:
    """验证契约：注入的模型可通过属性读取；timeout 仅保存、不影响调用。"""
    model = _FakeModel([0.1, 0.2, 0.3])
    reranker = CrossEncoderReranker(model=model, timeout=1.5)

    assert reranker.model is model
    assert reranker.timeout == 1.5


def test_candidate_text_falls_back_to_content_and_stringifies() -> None:
    """验证契约：文本键兼容 text/content，非字符串值用 str() 兜底。"""
    assert _candidate_text({"text": "plain"}) == "plain"
    assert _candidate_text({"content": "content-key"}) == "content-key"
    assert _candidate_text({"text": 123}) == "123"
    assert _candidate_text({}) == ""
