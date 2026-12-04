"""``CompositeEvaluator`` 的单元测试。

覆盖点（对应规格 12.3）：

- 多个子评估器按顺序合并指标，同名指标由后者覆盖；
- 单个后端失败只 warning，其余后端继续执行并返回指标；
- 全部后端失败抛 ``RuntimeError``，message 汇总每个后端的错误；
- 空组合在 ``evaluate`` 时抛 ``RuntimeError``；无 ``evaluators`` 且无 ``settings``
  构造时抛 ``ValueError``；
- ``evaluators`` 属性返回副本，外部修改不影响执行顺序。

设计原则：
- 子评估器都是 ``BaseEvaluator`` 的轻量假实现，不依赖任何第三方评估库。
"""

from __future__ import annotations

from typing import Any

import pytest

from src.libs.evaluator.base_evaluator import BaseEvaluator
from src.observability.evaluation.composite_evaluator import CompositeEvaluator

pytestmark = pytest.mark.unit


class _FakeEvaluator(BaseEvaluator):
    """返回固定指标或抛指定异常的假子评估器。

    Attributes:
        metrics: 成功时返回的指标字典。
        error: 非 None 时 ``evaluate`` 抛该异常。
        calls: 逐次调用的入参快照。
    """

    def __init__(
        self,
        metrics: dict[str, float] | None = None,
        error: BaseException | None = None,
    ) -> None:
        """初始化假评估器。

        Args:
            metrics: 成功时返回的指标；None 表示空 dict。
            error: 非 None 时抛出的异常实例。
        """
        self.metrics = dict(metrics or {})
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[Any],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """记录入参后返回指标或抛异常。

        Args:
            query: 查询文本。
            retrieved_chunks: 检索结果。
            generated_answer: 生成回答。
            ground_truth: 标准答案。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            指标字典副本。

        Raises:
            BaseException: 构造时注入了 error 时原样抛出。
        """
        self.calls.append(
            {
                "query": query,
                "chunks": list(retrieved_chunks),
                "generated_answer": generated_answer,
                "ground_truth": ground_truth,
            }
        )
        if self.error is not None:
            raise self.error
        return dict(self.metrics)


def test_merge_metrics_later_evaluator_overrides() -> None:
    """同名指标由后面的子评估器覆盖，其余指标保留。"""
    first = _FakeEvaluator({"hit_rate": 1.0, "mrr": 0.5})
    second = _FakeEvaluator({"hit_rate": 0.25})
    composite = CompositeEvaluator(evaluators=[first, second])

    result = composite.evaluate("query", [{"id": "c1"}])

    assert result == {"hit_rate": 0.25, "mrr": 0.5}
    assert len(first.calls) == 1
    assert len(second.calls) == 1


def test_partial_failure_continues_with_remaining_backends() -> None:
    """第一个后端失败不影响第二个后端；整体返回成功后端的指标。"""
    failing = _FakeEvaluator(error=RuntimeError("backend down"))
    succeeding = _FakeEvaluator({"mrr": 0.75})
    composite = CompositeEvaluator(evaluators=[failing, succeeding])

    result = composite.evaluate("query", [{"id": "c1"}])

    assert result == {"mrr": 0.75}
    assert len(failing.calls) == 1
    assert len(succeeding.calls) == 1


def test_all_backends_failed_raises_runtime_error() -> None:
    """全部后端失败时抛 RuntimeError，message 含每个后端的错误。"""
    composite = CompositeEvaluator(
        evaluators=[
            _FakeEvaluator(error=ValueError("first boom")),
            _FakeEvaluator(error=RuntimeError("second boom")),
        ]
    )

    with pytest.raises(RuntimeError) as excinfo:
        composite.evaluate("query", [{"id": "c1"}])

    message = str(excinfo.value)
    assert "All composite evaluation backends failed" in message
    assert "ValueError: first boom" in message
    assert "RuntimeError: second boom" in message


def test_empty_combination_raises_on_evaluate() -> None:
    """``evaluators=[]`` 构造合法，但 evaluate 时抛 RuntimeError。"""
    composite = CompositeEvaluator(evaluators=[])

    assert composite.evaluators == []
    with pytest.raises(RuntimeError) as excinfo:
        composite.evaluate("query", [{"id": "c1"}])

    assert "no child evaluators" in str(excinfo.value)


def test_requires_evaluators_or_settings() -> None:
    """既无 evaluators 又无 settings 时构造直接 ValueError。"""
    with pytest.raises(ValueError) as excinfo:
        CompositeEvaluator()

    assert "evaluators" in str(excinfo.value)


def test_non_mapping_result_counts_as_failure() -> None:
    """后端返回非 mapping 时按失败处理；全部如此则 RuntimeError。"""

    class _BadResultEvaluator(_FakeEvaluator):
        """返回 list 而不是 mapping 的坏后端。"""

        def evaluate(self, *args: Any, **kwargs: Any) -> Any:
            """返回不可合并的 list。"""
            return [1, 2, 3]

    composite = CompositeEvaluator(evaluators=[_BadResultEvaluator()])

    with pytest.raises(RuntimeError) as excinfo:
        composite.evaluate("query", [{"id": "c1"}])

    assert "expected mapping" in str(excinfo.value)


def test_evaluators_property_returns_copy() -> None:
    """``evaluators`` 返回浅拷贝，修改副本不影响内部执行列表。"""
    first = _FakeEvaluator({"hit_rate": 1.0})
    composite = CompositeEvaluator(evaluators=[first])

    snapshot = composite.evaluators
    snapshot.clear()

    assert composite.evaluators == [first]
    assert composite.evaluate("query", [{"id": "c1"}]) == {"hit_rate": 1.0}


def test_validates_query_and_chunks() -> None:
    """空 query / 空 chunk 列表按基类契约抛 ValueError，不进入子评估器。"""
    inner = _FakeEvaluator({"hit_rate": 1.0})
    composite = CompositeEvaluator(evaluators=[inner])

    with pytest.raises(ValueError):
        composite.evaluate("   ", [{"id": "c1"}])
    with pytest.raises(ValueError):
        composite.evaluate("query", [])

    assert inner.calls == []
