"""CustomEvaluator 单元测试：hit_rate / mrr、空标准答案与多形态输入归一化。

为什么需要这个文件
------------------
``CustomEvaluator`` 是零依赖的检索质量基线（hit_rate / mrr），被 EvalRunner 与评估面板
反复使用。它的契约包括：空 ground truth 返回 0.0 而不是抛错；id 必须按字符串比较
（``1`` 与 ``"1"`` 等价）；检索结果支持 RetrievalResult / dict / 裸字符串三种形态；
不支持的显式指标必须报错而不是静默忽略。

设计原则：
- 纯函数式计算，不构造 LLM/Embedding，不联网。
- 每个指标用手算期望值校验：hit_rate 看集合交集，MRR 只看第一个命中的 1/rank。
- 显式覆盖全部 ground truth 形态：None / str / {"ids": [...]} / list / tuple / set。

注意事项：
- ``retrieved_chunks`` 为空列表是 **ValueError**（规格 8.7），不是返回 0 分。
- 配置路径会过滤掉不支持的指标（settings.yaml 里本来就有 faithfulness），
  而显式传参路径不会过滤——这个差异必须分别测试。
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.core.settings import EvaluationSettings, load_settings
from src.core.types import RetrievalResult
from src.libs.evaluator.custom_evaluator import CustomEvaluator

pytestmark = pytest.mark.unit


def test_hit_rate_and_mrr_with_hand_computed_values() -> None:
    """验证契约：命中时 hit_rate=1.0；MRR 为第一个命中项的 1/rank。"""
    evaluator = CustomEvaluator(metrics=["hit_rate", "mrr"])
    chunks = [{"chunk_id": "c2"}, {"chunk_id": "c1"}]

    result = evaluator.evaluate("q", chunks, ground_truth=["c1"])

    assert result == {"hit_rate": 1.0, "mrr": 0.5}


def test_hit_rate_zero_when_no_overlap() -> None:
    """验证契约：无交集时两个指标都为 0.0。"""
    evaluator = CustomEvaluator(metrics=["hit_rate", "mrr"])

    result = evaluator.evaluate("q", [{"id": "x"}], ground_truth=["y"])

    assert result == {"hit_rate": 0.0, "mrr": 0.0}


def test_first_hit_returns_full_mrr() -> None:
    """验证契约：第一条即命中时 MRR 为 1.0。"""
    evaluator = CustomEvaluator(metrics=["mrr"])

    result = evaluator.evaluate("q", ["gold", "other"], ground_truth="gold")

    assert result == {"mrr": 1.0}


def test_empty_ground_truth_returns_zero_not_error() -> None:
    """验证契约：ground_truth 为 None / 空串 / 空 ids 时指标为 0.0，不抛错。"""
    evaluator = CustomEvaluator(metrics=["hit_rate", "mrr"])
    chunks = [{"id": "a"}]

    assert evaluator.evaluate("q", chunks, ground_truth=None) == {
        "hit_rate": 0.0,
        "mrr": 0.0,
    }
    assert evaluator.evaluate("q", chunks, ground_truth="") == {
        "hit_rate": 0.0,
        "mrr": 0.0,
    }
    assert evaluator.evaluate("q", chunks, ground_truth={"ids": []}) == {
        "hit_rate": 0.0,
        "mrr": 0.0,
    }


def test_ground_truth_accepts_list_tuple_set_and_mapping() -> None:
    """验证契约：ground_truth 支持 list/tuple/set 与 ``{"ids": [...]}`` 多形态。"""
    evaluator = CustomEvaluator(metrics=["hit_rate"])
    chunks = [{"id": "a"}, {"id": "b"}]

    assert evaluator.evaluate("q", chunks, ground_truth=["b"])["hit_rate"] == 1.0
    assert evaluator.evaluate("q", chunks, ground_truth=("b",))["hit_rate"] == 1.0
    assert evaluator.evaluate("q", chunks, ground_truth={"b"})["hit_rate"] == 1.0
    assert evaluator.evaluate("q", chunks, ground_truth={"ids": ["b"]})["hit_rate"] == 1.0
    assert (
        evaluator.evaluate("q", chunks, ground_truth={"ids": "b"})["hit_rate"] == 1.0
    )


def test_ground_truth_list_of_mappings_uses_id_fields() -> None:
    """验证契约：ground truth 列表中的 dict 按其 id 字段提取。"""
    evaluator = CustomEvaluator(metrics=["hit_rate"])

    result = evaluator.evaluate(
        "q", [{"id": "c1"}], ground_truth=[{"chunk_id": "c1"}]
    )

    assert result == {"hit_rate": 1.0}


def test_retrieved_chunks_accept_retrieval_results_and_strings() -> None:
    """验证契约：检索结果支持 RetrievalResult、裸字符串与 dict 三种形态。"""
    evaluator = CustomEvaluator(metrics=["hit_rate", "mrr"])
    retrieval_results = [
        RetrievalResult(
            chunk_id="gold",
            score=0.9,
            text="x",
            metadata={"source_path": "doc.pdf"},
        ),
        RetrievalResult(
            chunk_id="other",
            score=0.5,
            text="y",
            metadata={"source_path": "doc.pdf"},
        ),
    ]

    from_objects = evaluator.evaluate("q", retrieval_results, ground_truth=["gold"])
    from_strings = evaluator.evaluate("q", ["gold", "other"], ground_truth=["gold"])

    assert from_objects == {"hit_rate": 1.0, "mrr": 1.0}
    assert from_strings == {"hit_rate": 1.0, "mrr": 1.0}


def test_numeric_and_string_ids_are_compared_as_strings() -> None:
    """验证契约：id 统一 ``str()`` 归一化，``1`` 与 ``"1"`` 视为同一 id。"""
    evaluator = CustomEvaluator(metrics=["hit_rate"])

    result = evaluator.evaluate("q", [{"id": 1}], ground_truth=["1"])

    assert result == {"hit_rate": 1.0}


def test_dict_id_field_probe_order_is_fixed() -> None:
    """验证契约：dict 按 id → chunk_id → document_id → doc_id 顺序探测，先命中先用。"""
    evaluator = CustomEvaluator(metrics=["hit_rate"])

    # id 优先于 chunk_id：即使 chunk_id 不同，也以 id 作为结果 id。
    result = evaluator.evaluate(
        "q", [{"id": "primary", "chunk_id": "secondary"}], ground_truth=["primary"]
    )

    assert result == {"hit_rate": 1.0}


def test_explicit_unsupported_metric_raises_value_error() -> None:
    """验证契约：显式 metrics 含不支持项时抛 ValueError，并列出支持项。"""
    with pytest.raises(ValueError) as excinfo:
        CustomEvaluator(metrics=["hit_rate", "faithfulness"])

    message = str(excinfo.value)
    assert "faithfulness" in message
    assert "Supported metrics" in message


def test_configured_metrics_are_filtered_to_supported_subset() -> None:
    """验证契约：配置路径过滤不支持项（faithfulness），只保留 hit_rate/mrr。"""
    base = load_settings()
    settings = replace(
        base,
        evaluation=EvaluationSettings(
            enabled=True,
            provider="custom",
            metrics=["hit_rate", "faithfulness", "mrr"],
        ),
    )

    evaluator = CustomEvaluator(settings=settings)

    assert evaluator.metrics == ["hit_rate", "mrr"]


def test_empty_config_metrics_fall_back_to_defaults() -> None:
    """验证契约：配置 metrics 为空/全被过滤时回落到默认两项指标。"""
    evaluator = CustomEvaluator(metrics=None, settings=None)

    assert evaluator.metrics == ["hit_rate", "mrr"]


def test_metrics_property_returns_copy() -> None:
    """验证契约：metrics 属性返回副本，外部修改不影响评估器行为。"""
    evaluator = CustomEvaluator(metrics=["mrr"])

    metrics = evaluator.metrics
    metrics.append("hit_rate")

    assert evaluator.metrics == ["mrr"]


@pytest.mark.parametrize(
    "ground_truth",
    [123, object(), {"wrong_key": ["a"]}],
)
def test_unsupported_ground_truth_shapes_raise(ground_truth: object) -> None:
    """验证契约：不支持的 ground truth 形态抛 ValueError，避免静默当成 0 命中。"""
    evaluator = CustomEvaluator(metrics=["hit_rate"])

    with pytest.raises(ValueError):
        evaluator.evaluate("q", [{"id": "a"}], ground_truth=ground_truth)


def test_empty_retrieved_chunks_raise_value_error() -> None:
    """验证契约：检索结果为空是检索链路异常，评估器必须报错而不是返回 0 分。"""
    evaluator = CustomEvaluator(metrics=["hit_rate"])

    with pytest.raises(ValueError):
        evaluator.evaluate("q", [])


def test_empty_query_raises_value_error() -> None:
    """验证契约：空 query 抛 ValueError。"""
    evaluator = CustomEvaluator(metrics=["hit_rate"])

    with pytest.raises(ValueError):
        evaluator.evaluate("   ", [{"id": "a"}])


def test_mapping_without_any_id_field_raises() -> None:
    """验证契约：检索结果 mapping 缺少所有 id 字段时抛 ValueError。"""
    evaluator = CustomEvaluator(metrics=["hit_rate"])

    with pytest.raises(ValueError) as excinfo:
        evaluator.evaluate("q", [{"text": "no id here"}])

    assert "without any of" in str(excinfo.value)


def test_default_evaluator_outputs_key_are_metric_names() -> None:
    """验证契约：返回字典只含启用指标，且值为 float。"""
    evaluator = CustomEvaluator(metrics=["mrr"])

    result = evaluator.evaluate("q", [{"id": "a"}], ground_truth=["a"])

    assert list(result) == ["mrr"]
    assert isinstance(result["mrr"], float)
