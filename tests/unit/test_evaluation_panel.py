"""评估面板（``pages/evaluation_panel.py``）纯函数与服务层装配逻辑测试。

覆盖点（对应规格 11.8）：

- 页面模块可被 ``importlib`` 导入且 import 期无副作用；
- ``_save_to_history`` 追加一行 JSONL（时间戳/评估器/query 数/耗时/扁平化指标）；
- ``_load_history`` 读取最近 N 条且最新在前，坏行静默跳过；
- ``_safe_float`` 的数值兜底；
- ``_load_cases`` 对真实 golden set 与缺失路径的行为；
- ``_execute_evaluation`` 的装配逻辑：覆盖 evaluation 段、构造 evaluator / hybrid search/
  reranker、组装 EvalRunner 并调用 ``run``（全部依赖用 monkeypatch 替换）。

设计原则：
- 不启动 Streamlit、不调用 ``render()``；只测无 ``st`` 副作用的辅助函数。
- 历史文件路径通过 monkeypatch 重定向到 ``tmp_path``，绝不写真实
  ``logs/eval_history.jsonl``。
"""

from __future__ import annotations

import importlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.core.settings import Settings, load_settings
from src.libs.evaluator import evaluator_factory
from src.observability.evaluation import eval_runner

pytestmark = pytest.mark.unit

# 用 importlib 导入页面模块：验证 import 期不触发任何 Streamlit 渲染副作用。
panel = importlib.import_module("src.observability.dashboard.pages.evaluation_panel")


@pytest.fixture()
def history_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """把评估历史重定向到临时文件并返回其路径。"""
    path = tmp_path / "logs" / "eval_history.jsonl"
    monkeypatch.setattr(panel, "EVAL_HISTORY_PATH", str(path))
    return path


def _report(evaluator: str = "CustomEvaluator", hit_rate: float = 0.5) -> dict[str, Any]:
    """构造一份 ``EvalReport.to_dict()`` 形态的报告。

    Args:
        evaluator: 评估器名称。
        hit_rate: 聚合命中率。

    Returns:
        可直接传给 ``_save_to_history`` 的 dict。
    """
    return {
        "query_results": [
            {"query": "q1", "metrics": {"hit_rate": hit_rate}},
            {"query": "q2", "metrics": {"hit_rate": hit_rate}},
        ],
        "aggregate_metrics": {"hit_rate": hit_rate, "mrr": 0.25},
        "total_elapsed_ms": 12.3456,
        "evaluator_name": evaluator,
        "test_set_path": "tests/fixtures/golden_test_set.json",
    }


def test_page_module_imports_without_runtime() -> None:
    """页面模块导入成功，且对外暴露 ``render`` 与历史路径常量。"""
    assert callable(panel.render)
    assert panel.DEFAULT_GOLDEN_SET.endswith("golden_test_set.json")
    assert panel.EVAL_HISTORY_PATH


def test_save_to_history_appends_row(history_path: Path) -> None:
    """``_save_to_history`` 追加一行 JSONL，字段与扁平化指标符合契约。"""
    panel._save_to_history(_report(hit_rate=0.75))

    lines = history_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["evaluator"] == "CustomEvaluator"
    assert row["queries"] == 2
    assert row["time_ms"] == 12.35
    assert row["test_set"].endswith("golden_test_set.json")
    assert row["hit_rate"] == 0.75
    assert row["mrr"] == 0.25
    assert row["timestamp"].endswith("+00:00")


def test_save_to_history_tolerates_missing_aggregate(history_path: Path) -> None:
    """聚合指标缺失时仍写入基础字段，不抛异常。"""
    panel._save_to_history({"query_results": [], "total_elapsed_ms": "bad"})

    row = json.loads(history_path.read_text(encoding="utf-8").strip())
    assert row["queries"] == 0
    assert row["time_ms"] == 0.0
    assert row["evaluator"] == "-"


def test_load_history_newest_first_and_limit(history_path: Path) -> None:
    """``_load_history`` 取最近 limit 条并反转成最新在前。"""
    panel._save_to_history(_report(evaluator="first"))
    panel._save_to_history(_report(evaluator="second"))

    rows = panel._load_history(limit=10)
    latest = panel._load_history(limit=1)

    assert [row["evaluator"] for row in rows] == ["second", "first"]
    assert [row["evaluator"] for row in latest] == ["second"]


def test_load_history_skips_bad_lines(history_path: Path) -> None:
    """坏行静默跳过；文件不存在时返回空列表。"""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text('{"evaluator": "ok"}\nnot-json\n[1, 2]\n', encoding="utf-8")

    rows = panel._load_history()

    assert rows == [{"evaluator": "ok"}]

    history_path.unlink()
    assert panel._load_history() == []


def test_safe_float_fallbacks() -> None:
    """数字字符串可转换，None / 非法值回退 0.0。"""
    assert panel._safe_float("1.25") == 1.25
    assert panel._safe_float(3) == 3.0
    assert panel._safe_float(None) == 0.0
    assert panel._safe_float(object()) == 0.0


def test_load_cases_reads_real_fixture() -> None:
    """真实 golden set 可加载出 5 条用例（页面不触发 st 调用）。"""
    cases = panel._load_cases("tests/fixtures/golden_test_set.json")

    assert len(cases) == 5
    assert all(case.query.strip() for case in cases)


def test_load_cases_missing_path_returns_empty(tmp_path: Path) -> None:
    """路径不存在时直接返回空列表，不抛异常。"""
    assert panel._load_cases(str(tmp_path / "missing.json")) == []


class _FakeReport:
    """EvalRunner.run 的最小报告替身。"""

    def to_dict(self) -> dict[str, Any]:
        """返回固定报告 dict。"""
        return {"evaluator_name": "FakeEvaluator", "aggregate_metrics": {"hit_rate": 1.0}}


def test_execute_evaluation_wires_runner_and_applies_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_execute_evaluation`` 按后端覆盖配置并正确组装 EvalRunner。"""
    settings = load_settings()
    captured: dict[str, Any] = {}

    class _FakeFactory:
        """记录工厂收到的 Settings。"""

        @classmethod
        def create(cls, run_settings: Settings) -> Any:
            """保存 settings 并返回评估器哨兵。"""
            captured["factory_settings"] = run_settings
            return "EVALUATOR_SENTINEL"

    class _FakeRunner:
        """记录构造参数与 run 调用参数。"""

        def __init__(self, run_settings: Settings, **kwargs: Any) -> None:
            """保存构造期注入的组件。"""
            captured["runner_settings"] = run_settings
            captured["runner_kwargs"] = kwargs

        def run(
            self, test_set_path: Path, top_k: int = 10, collection: str | None = None
        ) -> _FakeReport:
            """记录 run 参数并返回假报告。"""
            captured["run_args"] = {
                "test_set_path": test_set_path,
                "top_k": top_k,
                "collection": collection,
            }
            return _FakeReport()

    monkeypatch.setattr(evaluator_factory, "EvaluatorFactory", _FakeFactory)
    monkeypatch.setattr(eval_runner, "EvalRunner", _FakeRunner)
    monkeypatch.setattr(panel, "_try_create_hybrid_search", lambda _s, _c: "HYBRID_SENTINEL")

    result = panel._execute_evaluation(
        settings=settings,
        backend="custom",
        top_k=5,
        collection="knowledge_hub",
        test_set_path="tests/fixtures/golden_test_set.json",
        answer_overrides={0: "人工回答"},
    )

    assert result == {"evaluator_name": "FakeEvaluator", "aggregate_metrics": {"hit_rate": 1.0}}
    factory_settings = captured["factory_settings"]
    assert factory_settings.evaluation.provider == "custom"
    assert factory_settings.evaluation.metrics == ["hit_rate", "mrr"]
    assert captured["runner_kwargs"]["hybrid_search"] == "HYBRID_SENTINEL"
    assert captured["runner_kwargs"]["evaluator"] == "EVALUATOR_SENTINEL"
    assert captured["runner_kwargs"]["answer_overrides"] == {0: "人工回答"}
    assert captured["runner_kwargs"]["reranker"] is None
    assert captured["run_args"]["top_k"] == 5
    assert captured["run_args"]["collection"] == "knowledge_hub"
    assert captured["run_args"]["test_set_path"].as_posix().endswith("golden_test_set.json")


def test_execute_evaluation_ragas_backend_uses_ragas_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """backend=ragas 时指标集合切换为三项 RAGAS 指标；空回答覆盖传 None。"""
    settings = load_settings()
    captured: dict[str, Any] = {}

    class _FakeFactory:
        """记录工厂收到的 Settings。"""

        @classmethod
        def create(cls, run_settings: Settings) -> Any:
            """保存 settings 并返回评估器哨兵。"""
            captured["settings"] = run_settings
            return object()

    class _FakeRunner:
        """最小 EvalRunner 替身。"""

        def __init__(self, run_settings: Settings, **kwargs: Any) -> None:
            """记录 answer_overrides。"""
            captured["answer_overrides"] = kwargs.get("answer_overrides")

        def run(self, test_set_path: Path, top_k: int = 10, collection: str | None = None) -> _FakeReport:
            """返回假报告。"""
            return _FakeReport()

    monkeypatch.setattr(evaluator_factory, "EvaluatorFactory", _FakeFactory)
    monkeypatch.setattr(eval_runner, "EvalRunner", _FakeRunner)
    monkeypatch.setattr(panel, "_try_create_hybrid_search", lambda _s, _c: None)

    panel._execute_evaluation(
        settings=settings,
        backend="ragas",
        top_k=3,
        collection="knowledge_hub",
        test_set_path="tests/fixtures/golden_test_set.json",
        answer_overrides={},
    )

    assert captured["settings"].evaluation.metrics == [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
    ]
    assert captured["answer_overrides"] is None


def test_execute_evaluation_builds_reranker_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """rerank.enabled=True 时构造 reranker 并注入 EvalRunner。"""
    settings_base = load_settings()
    settings = replace(
        settings_base,
        rerank=replace(settings_base.rerank, enabled=True),
    )
    captured: dict[str, Any] = {}

    class _FakeFactory:
        """返回评估器哨兵。"""

        @classmethod
        def create(cls, run_settings: Settings) -> Any:
            """忽略 settings，返回哨兵。"""
            return "EVALUATOR"

    class _FakeRunner:
        """记录构造参数并返回假报告。"""

        def __init__(self, run_settings: Settings, **kwargs: Any) -> None:
            """保存注入的 reranker。"""
            captured["reranker"] = kwargs.get("reranker")

        def run(self, test_set_path: Path, top_k: int = 10, collection: str | None = None) -> _FakeReport:
            """返回假报告。"""
            return _FakeReport()

    import src.core.query_engine.reranker as reranker_module

    monkeypatch.setattr(evaluator_factory, "EvaluatorFactory", _FakeFactory)
    monkeypatch.setattr(eval_runner, "EvalRunner", _FakeRunner)
    monkeypatch.setattr(panel, "_try_create_hybrid_search", lambda _s, _c: None)
    monkeypatch.setattr(
        reranker_module, "create_core_reranker", lambda _settings: "RERANKER_SENTINEL"
    )

    panel._execute_evaluation(
        settings=settings,
        backend="custom",
        top_k=3,
        collection="knowledge_hub",
        test_set_path="tests/fixtures/golden_test_set.json",
        answer_overrides={},
    )

    assert captured["reranker"] == "RERANKER_SENTINEL"
