"""``RagasEvaluator`` 与 Ragas 导入兼容层的单元测试。

覆盖点（对应规格 12.2 / 12.4）：

- ``_import_ragas`` 在真实环境可导入，并能取到三个 reference-free 指标类；
- 导入失败时 ``_ragas_compat.ragas_import_error_message`` 含可操作诊断；
- ``__init__`` 拒绝不支持的指标；从配置读取时静默过滤 custom 指标；
- ``evaluate`` 缺 ``generated_answer`` / 无可用 Context 时 ValueError；
- ``_extract_texts`` 支持 str / dict / 对象三种形态；
- ``_run_ragas`` 用 monkeypatch 替换指标类后逐指标打分，None/NaN 统一兜底 0.0，
  指标异常包装成 RuntimeError。

设计原则：
- 除"真实导入"用例外，所有构造都 monkeypatch ``_import_ragas``，不加载 ragas 重依赖；
- 绝不创建真实 LLM/Embedding 客户端，也不发任何网络请求。
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.settings import EvaluationSettings
from src.observability.evaluation import ragas_evaluator
from src.observability.evaluation._ragas_compat import ragas_import_error_message
from src.observability.evaluation.ragas_evaluator import (
    SUPPORTED_METRICS,
    RagasEvaluator,
    _coerce_metric_value,
    _import_ragas,
    _load_metric_classes,
)

pytestmark = pytest.mark.unit


def _make_evaluator(
    monkeypatch: pytest.MonkeyPatch,
    metrics: list[str] | None = None,
    settings: Any = None,
) -> RagasEvaluator:
    """构造一个不触发真实 ragas 导入的评估器。

    Args:
        monkeypatch: pytest 的 monkeypatch fixture。
        metrics: 显式指标列表；None 表示从 settings 读取。
        settings: 完整 Settings / 裸 EvaluationSettings / mapping。

    Returns:
        已构造的 ``RagasEvaluator``。

    Note:
        ``_import_ragas`` 只被构造函数用来填充 ``_ragas``，其他逻辑不会访问它，
        因此返回一个占位对象即可。
    """
    monkeypatch.setattr(ragas_evaluator, "_import_ragas", lambda: object())
    return RagasEvaluator(settings=settings, metrics=metrics)


def _metric_class(
    value: Any,
    created: list[Any] | None = None,
    error: BaseException | None = None,
) -> type:
    """生成一个可被 ``_build_metric`` 实例化的假指标类。

    Args:
        value: ``score`` 返回的 ``.value``。
        created: 收集实例的列表，便于断言构造参数与调用参数。
        error: 非 None 时 ``score`` 抛该异常。

    Returns:
        假指标类。
    """

    class _FakeMetric:
        """记录构造参数与 score 调用的假指标。"""

        def __init__(self, **kwargs: Any) -> None:
            """保存构造参数（llm / embeddings）。"""
            self.kwargs = kwargs
            self.calls: list[dict[str, Any]] = []
            if created is not None:
                created.append(self)

        def score(self, **kwargs: Any) -> Any:
            """记录调用参数并返回固定 MetricResult。"""
            self.calls.append(kwargs)
            if error is not None:
                raise error
            return SimpleNamespace(value=value)

    return _FakeMetric


def test_import_ragas_real_environment() -> None:
    """真实环境下 ragas 与 collections 指标类都可导入；失败时断言诊断信息。"""
    try:
        module = _import_ragas()
    except ImportError as exc:
        message = str(exc)
        assert "Failed to import ragas" in message
        assert "Diagnose" in message
        assert "langchain-google-vertexai" in message
        pytest.skip("ragas is unavailable in this environment; diagnostic message verified")

    assert module.__name__ == "ragas"
    classes = _load_metric_classes()
    assert set(classes) == SUPPORTED_METRICS


def test_import_error_message_contains_diagnosis() -> None:
    """诊断信息必须含原始异常、已知原因、诊断命令与修复路径。"""
    message = ragas_import_error_message(ImportError("No module named 'ragas'"))

    assert "Failed to import ragas" in message
    assert "No module named 'ragas'" in message
    assert "Most likely cause" in message
    assert "Diagnose" in message
    assert "uv run python -c" in message
    assert "langchain-google-vertexai" in message


def test_constructor_rejects_unsupported_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    """显式传入 custom 指标（hit_rate）必须 ValueError 并列出支持项。"""
    monkeypatch.setattr(ragas_evaluator, "_import_ragas", lambda: object())

    with pytest.raises(ValueError) as excinfo:
        RagasEvaluator(metrics=["hit_rate"])

    message = str(excinfo.value)
    assert "Unsupported Ragas metric" in message
    assert "faithfulness" in message


def test_constructor_filters_configured_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    """从配置读取时静默过滤 custom 指标，保序去重。"""
    settings = EvaluationSettings(
        enabled=True,
        provider="ragas",
        metrics=["hit_rate", "faithfulness", "faithfulness", "mrr"],
    )
    evaluator = _make_evaluator(monkeypatch, settings=settings)

    assert evaluator.metrics == ["faithfulness"]
    assert evaluator.metric_names == ["faithfulness"]


def test_constructor_defaults_to_all_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    """配置里没有任何受支持指标时回退到全部三项。"""
    settings = EvaluationSettings(enabled=True, provider="ragas", metrics=["hit_rate", "mrr"])
    evaluator = _make_evaluator(monkeypatch, settings=settings)

    assert evaluator.metrics == ["faithfulness", "answer_relevancy", "context_precision"]


def test_constructor_deduplicates_explicit_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    """显式指标保序去重，且返回的是副本（改动不影响内部状态）。"""
    evaluator = _make_evaluator(
        monkeypatch, metrics=["faithfulness", "faithfulness", "context_precision"]
    )
    assert evaluator.metrics == ["faithfulness", "context_precision"]

    evaluator.metrics.append("answer_relevancy")
    assert evaluator.metric_names == ["faithfulness", "context_precision"]


def test_evaluate_requires_generated_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """缺少 Answer 时直接 ValueError，不用空串糊弄 LLM-as-Judge。"""
    evaluator = _make_evaluator(monkeypatch, metrics=["faithfulness"])

    with pytest.raises(ValueError) as excinfo:
        evaluator.evaluate("q", ["context"], generated_answer=None)

    assert "generated_answer" in str(excinfo.value)
    with pytest.raises(ValueError):
        evaluator.evaluate("q", ["context"], generated_answer="   ")


def test_evaluate_requires_usable_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """chunk 全部为空文本时 ValueError（没有 Context 无法算 RAGAS 指标）。"""
    evaluator = _make_evaluator(monkeypatch, metrics=["faithfulness"])

    with pytest.raises(ValueError) as excinfo:
        evaluator.evaluate("q", ["  ", {"text": ""}], generated_answer="answer")

    assert "usable text" in str(excinfo.value)


def test_extract_texts_handles_three_forms() -> None:
    """str / dict（text|content|page_content）/ 文本属性对象都能抽取，空白被丢弃。"""

    class _Doc:
        """带 text 属性的对象形态（模拟 RetrievalResult）。"""

        text = "  from-object  "

    texts = RagasEvaluator._extract_texts(
        [
            "  raw-string  ",
            {"text": " from-text "},
            {"content": "from-content"},
            {"page_content": "from-page-content"},
            {"text": "   "},
            "",
            _Doc(),
        ]
    )

    assert texts == [
        "raw-string",
        "from-text",
        "from-content",
        "from-page-content",
        "from-object",
    ]


def test_extract_texts_returns_empty_for_unusable_items() -> None:
    """无法识别的元素被跳过；全部不可用时返回空列表。"""
    assert RagasEvaluator._extract_texts([None, 123, {"foo": "bar"}, object()]) == []


def test_run_ragas_scores_metrics_and_zero_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """逐指标打分：键顺序与 metrics 一致，None/NaN 统一记 0.0。"""
    evaluator = _make_evaluator(
        monkeypatch,
        metrics=["faithfulness", "answer_relevancy", "context_precision"],
    )
    # 跳过硬编码的 LLM/Embedding 组装：直接注入包装哨兵。
    evaluator._llm = "LLM"
    evaluator._embeddings = "EMB"

    created: list[Any] = []
    metric_classes = {
        "faithfulness": _metric_class(0.8, created),
        "answer_relevancy": _metric_class(None, created),
        "context_precision": _metric_class(float("nan"), created),
    }
    monkeypatch.setattr(ragas_evaluator, "_load_metric_classes", lambda: metric_classes)

    scores = evaluator._run_ragas(
        user_input="q",
        response="answer",
        retrieved_contexts=["context-1", "context-2"],
    )

    assert list(scores) == ["faithfulness", "answer_relevancy", "context_precision"]
    assert scores == {
        "faithfulness": 0.8,
        "answer_relevancy": 0.0,
        "context_precision": 0.0,
    }
    # answer_relevancy 需要 embeddings，其余两个只需要 llm。
    assert created[0].kwargs == {"llm": "LLM"}
    assert created[1].kwargs == {"llm": "LLM", "embeddings": "EMB"}
    assert created[2].kwargs == {"llm": "LLM"}
    # answer_relevancy 不接受 retrieved_contexts 参数。
    assert "retrieved_contexts" not in created[1].calls[0]
    assert created[0].calls[0]["retrieved_contexts"] == ["context-1", "context-2"]


def test_run_ragas_wraps_metric_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """单个指标失败包装成 RuntimeError，信息含指标名与底层异常。"""
    evaluator = _make_evaluator(monkeypatch, metrics=["faithfulness"])
    evaluator._llm = "LLM"
    evaluator._embeddings = "EMB"
    monkeypatch.setattr(
        ragas_evaluator,
        "_load_metric_classes",
        lambda: {"faithfulness": _metric_class(0.0, error=ValueError("boom"))},
    )

    with pytest.raises(RuntimeError) as excinfo:
        evaluator._run_ragas("q", "answer", ["context"])

    message = str(excinfo.value)
    assert "Ragas metric 'faithfulness' failed" in message
    assert "ValueError: boom" in message


def test_evaluate_wraps_unexpected_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_run_ragas`` 抛非 ValueError/RuntimeError 时统一包装成 RuntimeError。"""
    evaluator = _make_evaluator(monkeypatch, metrics=["faithfulness"])

    def _raise(**_kwargs: Any) -> dict[str, float]:
        """模拟第三方适配层意外异常。"""
        raise KeyError("unexpected")

    monkeypatch.setattr(evaluator, "_run_ragas", _raise)

    with pytest.raises(RuntimeError) as excinfo:
        evaluator.evaluate("q", ["context"], generated_answer="answer")

    assert "Ragas evaluation failed" in str(excinfo.value)


def test_coerce_metric_value_handles_bad_values() -> None:
    """None / NaN / inf / 非数值统一 0.0；正常数值原样保留。"""
    assert _coerce_metric_value(0.75) == 0.75
    assert _coerce_metric_value("0.5") == 0.5
    assert _coerce_metric_value(None) == 0.0
    assert _coerce_metric_value(float("nan")) == 0.0
    assert _coerce_metric_value(math.inf) == 0.0
    assert _coerce_metric_value(object()) == 0.0
