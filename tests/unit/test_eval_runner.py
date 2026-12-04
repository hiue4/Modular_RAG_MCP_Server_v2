"""``EvalRunner`` / golden set 加载的单元测试。

覆盖点（对应规格 12.1 / 15.3）：

- ``load_test_set`` 读取真实 fixture 的 5 条用例，并对缺失文件 / 坏 JSON / 缺
  ``test_cases`` 键 / 非 object 用例给出明确错误；
- 假 evaluator（``BaseEvaluator`` 子类返回固定指标）+ 假 hybrid_search（带 ``chunk_id``
  的结果）→ 逐 query 明细与跨 query 平均；
- ``EvalReport.to_dict`` / ``QueryResult.to_dict`` 的分值 round 4；
- 回答三级回退：人工 override 优先于生成器，生成器优先于 chunk 拼接；
- 空测试集与缺失 evaluator 都抛 ``ValueError``（硬错误，不静默跑 0 条）。

设计原则：
- 不实例化任何真实检索器 / 评估器；全部通过构造器注入替身。
- 临时 golden set 写入 ``tmp_path``，不修改仓库 fixture。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.libs.evaluator.base_evaluator import BaseEvaluator
from src.observability.evaluation.eval_runner import (
    EvalRunner,
    GoldenTestCase,
    load_test_set,
)

pytestmark = pytest.mark.unit

_REAL_FIXTURE = "tests/fixtures/golden_test_set.json"


class _FixedMetricsEvaluator(BaseEvaluator):
    """返回固定指标字典的假评估器。

    职责：
        记录每次 ``evaluate`` 的入参，便于断言 EvalRunner 的编排（尤其是
        ``generated_answer`` 与 ``ground_truth`` 的构造）。

    Attributes:
        metrics: 每次返回的指标字典。
        calls: 逐次调用的入参快照列表。
    """

    def __init__(self, metrics: dict[str, float] | None = None) -> None:
        """初始化假评估器。

        Args:
            metrics: 固定返回的指标；None 时返回 ``{"hit_rate": 1.0, "mrr": 0.5}``。
        """
        self.metrics = metrics if metrics is not None else {"hit_rate": 1.0, "mrr": 0.5}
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
        """记录入参并返回固定指标。

        Args:
            query: 查询文本。
            retrieved_chunks: 检索结果。
            generated_answer: 实际送评的回答。
            ground_truth: 标准答案。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            固定指标字典的副本。
        """
        self.calls.append(
            {
                "query": query,
                "chunks": list(retrieved_chunks),
                "generated_answer": generated_answer,
                "ground_truth": ground_truth,
            }
        )
        return dict(self.metrics)


class _PerQueryMetricsEvaluator(BaseEvaluator):
    """按 query 返回不同指标的假评估器（用于验证聚合平均）。"""

    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[Any],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """q1 命中、其余未命中；mrr 固定 1/3 以验证 round 4。"""
        return {
            "hit_rate": 1.0 if query == "q1" else 0.0,
            "mrr": 1.0 / 3.0,
        }


class _FakeHybridSearch:
    """返回固定检索结果的假 HybridSearch。

    Attributes:
        results: 每次 ``search`` 返回的结果列表。
        calls: 逐次调用的参数快照。
    """

    def __init__(self, results: list[dict[str, Any]] | None = None) -> None:
        """初始化假检索器。

        Args:
            results: 固定返回结果；None 时返回两个带 chunk_id 的 chunk。
        """
        self.results = (
            results
            if results is not None
            else [
                {"chunk_id": "c1", "text": "alpha"},
                {"chunk_id": "c2", "text": "beta"},
            ]
        )
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        query: str,
        top_k: int = 10,
        return_details: bool = False,
        filters: Any = None,
    ) -> list[dict[str, Any]]:
        """记录检索参数并返回固定结果。

        Args:
            query: 查询文本。
            top_k: 请求条数。
            return_details: 忽略。
            filters: collection 过滤（规格 7.6 的形态）。

        Returns:
            结果列表副本。
        """
        self.calls.append(
            {"query": query, "top_k": top_k, "return_details": return_details, "filters": filters}
        )
        return list(self.results)


def _write_test_set(path: Path, cases: list[dict[str, Any]]) -> Path:
    """把用例写成 golden set 的磁盘格式。

    Args:
        path: 目标 JSON 路径。
        cases: ``test_cases`` 列表。

    Returns:
        写入的路径。
    """
    path.write_text(
        json.dumps({"test_cases": cases}, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def test_load_real_fixture_has_five_cases() -> None:
    """真实 golden set 必须加载出 5 条带 query 的用例。"""
    cases = load_test_set(_REAL_FIXTURE)

    assert len(cases) == 5
    assert all(isinstance(case, GoldenTestCase) for case in cases)
    assert all(case.query.strip() for case in cases)
    assert all(case.reference_answer.strip() for case in cases)


def test_load_test_set_normalizes_short_single_id() -> None:
    """单字符串 expected_chunk_ids 被归一成单元素列表（手工维护格式容错）。"""
    data = {"query": "q", "expected_chunk_ids": " c1 ", "reference_answer": " a "}
    case = GoldenTestCase.from_dict(data)

    assert case.expected_chunk_ids == ["c1"]
    assert case.reference_answer == "a"
    assert case.to_dict()["expected_chunk_ids"] == ["c1"]


def test_load_test_set_missing_file_raises(tmp_path: Path) -> None:
    """文件不存在时抛 FileNotFoundError，信息含绝对路径。"""
    missing = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError) as excinfo:
        load_test_set(missing)

    assert "Golden test set not found" in str(excinfo.value)


@pytest.mark.parametrize(
    "payload",
    [
        "{not-json",
        json.dumps([1, 2, 3]),
        json.dumps({"no_cases": []}),
        json.dumps({"test_cases": "not-a-list"}),
        json.dumps({"test_cases": [1]}),
    ],
)
def test_load_test_set_rejects_invalid_payloads(tmp_path: Path, payload: str) -> None:
    """坏 JSON / 非 object 根 / 缺键 / 非 list / 非 object 用例全部 ValueError。"""
    path = tmp_path / "case.json"
    path.write_text(payload, encoding="utf-8")

    with pytest.raises(ValueError):
        load_test_set(path)


def test_run_aggregates_metrics_and_rounds(tmp_path: Path) -> None:
    """跨 query 指标取平均；报告序列化把分值 round 4。"""
    test_set = _write_test_set(
        tmp_path / "golden.json",
        [
            {"query": "q1", "expected_chunk_ids": ["c1"]},
            {"query": "q2", "expected_chunk_ids": ["c3"]},
        ],
    )
    evaluator = _PerQueryMetricsEvaluator()
    runner = EvalRunner(
        settings=None,
        hybrid_search=_FakeHybridSearch(),
        evaluator=evaluator,
    )

    report = runner.run(test_set, top_k=2)

    assert len(report.query_results) == 2
    assert report.aggregate_metrics["hit_rate"] == pytest.approx(0.5)
    assert report.aggregate_metrics["mrr"] == pytest.approx(1.0 / 3.0)
    payload = report.to_dict()
    assert payload["aggregate_metrics"]["mrr"] == 0.3333
    assert payload["query_results"][0]["metrics"]["mrr"] == 0.3333
    assert payload["query_results"][0]["retrieved_chunk_ids"] == ["c1", "c2"]
    assert payload["evaluator_name"] == "_PerQueryMetricsEvaluator"
    assert payload["total_elapsed_ms"] >= 0.0


def test_answer_override_wins_over_generator(tmp_path: Path) -> None:
    """人工 override 必须优先于 answer_generator。"""
    test_set = _write_test_set(tmp_path / "golden.json", [{"query": "q1"}])
    evaluator = _FixedMetricsEvaluator()
    runner = EvalRunner(
        settings=None,
        hybrid_search=_FakeHybridSearch(),
        evaluator=evaluator,
        answer_generator=lambda _query, _chunks: "generated answer",
        answer_overrides={0: "manual answer"},
    )

    report = runner.run(test_set, top_k=2)

    assert report.query_results[0].generated_answer == "manual answer"
    assert evaluator.calls[0]["generated_answer"] == "manual answer"
    assert evaluator.calls[0]["ground_truth"] == {"ids": []}


def test_answer_override_by_query_text(tmp_path: Path) -> None:
    """按 query 文本的 override 同样生效（脚本/测试便捷写法）。"""
    test_set = _write_test_set(tmp_path / "golden.json", [{"query": "hello"}])
    runner = EvalRunner(
        settings=None,
        hybrid_search=_FakeHybridSearch(),
        evaluator=_FixedMetricsEvaluator(),
        answer_overrides={"hello": "query-keyed answer"},
    )

    report = runner.run(test_set, top_k=2)

    assert report.query_results[0].generated_answer == "query-keyed answer"


def test_answer_falls_back_to_chunk_text(tmp_path: Path) -> None:
    """无 override、无生成器时拼接前 5 个 chunk 文本。"""
    test_set = _write_test_set(tmp_path / "golden.json", [{"query": "q1"}])
    runner = EvalRunner(
        settings=None,
        hybrid_search=_FakeHybridSearch(),
        evaluator=_FixedMetricsEvaluator(),
    )

    report = runner.run(test_set, top_k=2)

    assert report.query_results[0].generated_answer == "alpha\n\nbeta"


def test_empty_test_set_raises_value_error(tmp_path: Path) -> None:
    """空测试集是硬错误，抛 ValueError（不能静默产出 0 指标报告）。"""
    test_set = _write_test_set(tmp_path / "empty.json", [])
    runner = EvalRunner(settings=None, evaluator=_FixedMetricsEvaluator())

    with pytest.raises(ValueError) as excinfo:
        runner.run(test_set)

    assert "empty" in str(excinfo.value).lower()


def test_missing_evaluator_raises_before_reading_file(tmp_path: Path) -> None:
    """evaluator 缺失时先抛 ValueError，不会去读不存在的测试集。"""
    runner = EvalRunner(settings=None, evaluator=None)

    with pytest.raises(ValueError) as excinfo:
        runner.run(tmp_path / "does-not-exist.json")

    assert "requires an evaluator" in str(excinfo.value)


@pytest.mark.parametrize("top_k", [0, -1, True, "3"])
def test_invalid_top_k_raises_value_error(tmp_path: Path, top_k: Any) -> None:
    """top_k 必须是正整数（bool / 字符串 / 非正数都被拒绝）。"""
    test_set = _write_test_set(tmp_path / "golden.json", [{"query": "q1"}])
    runner = EvalRunner(settings=None, evaluator=_FixedMetricsEvaluator())

    with pytest.raises(ValueError):
        runner.run(test_set, top_k=top_k)


def test_retrieval_failure_degrades_to_empty(tmp_path: Path) -> None:
    """检索器抛错时该 query 仍产出结果（metrics 由评估器决定，不中断整轮）。"""

    class _BrokenSearch:
        """任何调用都抛异常。"""

        def search(self, *args: Any, **kwargs: Any) -> list[Any]:
            """模拟检索后端故障。"""
            raise RuntimeError("search exploded")

    test_set = _write_test_set(tmp_path / "golden.json", [{"query": "q1"}])
    evaluator = _FixedMetricsEvaluator()
    runner = EvalRunner(settings=None, hybrid_search=_BrokenSearch(), evaluator=evaluator)

    report = runner.run(test_set, top_k=2)

    assert len(report.query_results) == 1
    assert report.query_results[0].retrieved_chunk_ids == []
    assert report.query_results[0].generated_answer == ""
    assert evaluator.calls[0]["chunks"] == []


def test_evaluator_failure_yields_empty_metrics(tmp_path: Path) -> None:
    """评估器抛错时只记录 warning，该 query metrics 为空 dict。"""

    class _BrokenEvaluator(BaseEvaluator):
        """任何评估都抛异常。"""

        def evaluate(
            self,
            query: str,
            retrieved_chunks: list[Any],
            generated_answer: str | None = None,
            ground_truth: Any | None = None,
            trace: Any | None = None,
            **kwargs: Any,
        ) -> dict[str, float]:
            """模拟评估后端故障。"""
            raise RuntimeError("evaluator exploded")

    test_set = _write_test_set(tmp_path / "golden.json", [{"query": "q1"}])
    runner = EvalRunner(
        settings=None,
        hybrid_search=_FakeHybridSearch(),
        evaluator=_BrokenEvaluator(),
    )

    report = runner.run(test_set, top_k=2)

    assert report.query_results[0].metrics == {}
    assert report.aggregate_metrics == {}
