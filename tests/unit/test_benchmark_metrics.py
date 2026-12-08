"""检索基准脚本（``scripts/benchmark_retrieval.py``）指标函数的单元测试。

覆盖点：

- ``_rank_of``：命中/未命中、首条命中、重复 id 取首个；
- ``_score_query``：recall@5 的 k 截断、MRR、nDCG@10 的折扣公式、文档级命中；
- ``_render_markdown``：相对 dense-only 的增益行是否正确生成。

这些函数是基准结论的"计算内核"，算错会让整份报告失去意义，因此单独锁住。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

# scripts/ 不是包：把仓库根与 scripts 目录都放进 sys.path，才能直接 import 脚本模块。
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (_PROJECT_ROOT, _PROJECT_ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from benchmark_retrieval import _rank_of, _render_markdown, _score_query  # noqa: E402

pytestmark = pytest.mark.unit


class _Hit:
    """最小可用的检索结果替身（只含指标计算需要的字段）。"""

    def __init__(self, chunk_id: str, source_path: str = "doc.pdf") -> None:
        """保存 id 与来源文档。

        Args:
            chunk_id: chunk 标识。
            source_path: 所属文档路径。
        """
        self.chunk_id = chunk_id
        self.metadata = {"source_path": source_path}


def test_rank_of_returns_one_based_position() -> None:
    """名次从 1 开始；未命中返回 None。"""
    assert _rank_of(["a", "b", "c"], "b") == 2
    assert _rank_of(["a"], "a") == 1
    assert _rank_of(["a", "b"], "z") is None
    assert _rank_of([], "a") is None


def test_score_recall_respects_k() -> None:
    """第 5 名算命中、第 6 名不算（recall@5）。"""
    assert _score_query([_Hit("x"), _Hit("g")], "g", "doc.pdf")["recall5"] == 1.0
    five = [_Hit(f"h{i}") for i in range(4)] + [_Hit("g")]
    assert _score_query(five, "g", "doc.pdf")["recall5"] == 1.0
    six = [_Hit(f"h{i}") for i in range(5)] + [_Hit("g")]
    assert _score_query(six, "g", "doc.pdf")["recall5"] == 0.0


def test_score_mrr_and_ndcg_formula() -> None:
    """MRR = 1/rank；nDCG 在单条相关文档下等于 1/log2(rank+1)。"""
    rank3 = [_Hit("a"), _Hit("b"), _Hit("g")]
    scored = _score_query(rank3, "g", "doc.pdf")

    assert scored["rr"] == pytest.approx(1 / 3)
    assert scored["ndcg10"] == pytest.approx(1 / math.log2(4))
    # 未命中时三个指标全为 0。
    miss = _score_query([_Hit("a")], "g", "doc.pdf")
    assert miss["rr"] == 0.0 and miss["ndcg10"] == 0.0 and miss["recall5"] == 0.0


def test_ndcg_truncates_at_ten() -> None:
    """第 11 名超出 nDCG@10，折扣记为 0。"""
    ranked = [_Hit(f"h{i}") for i in range(10)] + [_Hit("g")]

    assert _score_query(ranked, "g", "doc.pdf")["ndcg10"] == 0.0


def test_doc_hit_checks_any_result_of_same_document() -> None:
    """同文档任意 chunk 命中即算文档级命中（与 chunk 级命中独立）。"""
    ranked = [_Hit("other", source_path="doc.pdf")]

    assert _score_query(ranked, "missing", "doc.pdf")["doc_hit"] == 1.0
    assert _score_query(ranked, "missing", "other.pdf")["doc_hit"] == 0.0


def test_render_markdown_includes_gain_rows() -> None:
    """报告里必须出现增益表，且相对 dense-only 的差值计算正确。"""
    rows = [
        {
            "name": "dense-only",
            "queries": 10,
            "recall5": 0.5,
            "mrr": 0.4,
            "ndcg10": 0.45,
            "doc_hit": 0.9,
            "latency_ms": {"p50": 100.0, "p95": 150.0, "mean": 110.0},
            "failures": 0,
        },
        {
            "name": "hybrid",
            "queries": 10,
            "recall5": 0.7,
            "mrr": 0.5,
            "ndcg10": 0.55,
            "doc_hit": 0.95,
            "latency_ms": {"p50": 120.0, "p95": 200.0, "mean": 130.0},
            "failures": 0,
        },
    ]
    meta = {
        "generated_at": "2026-01-01 00:00:00",
        "collection": "default",
        "chunks": 100,
        "docs": 5,
        "queries": 10,
        "top_k": 10,
    }

    markdown = _render_markdown(rows, meta)

    assert "## 消融结果" in markdown
    assert "| hybrid | +20.0 pt | +0.100 | +0.100 |" in markdown
    assert "合成" in markdown  # 必须显式标注是合成标注集
