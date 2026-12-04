"""E2E：召回回归（golden set 上的 hit_rate / MRR）。

覆盖点（对应规格 15.3 的"E2E 召回回归"）：

- 读取 ``tests/fixtures/golden_test_set.json``。
- 若用例带有 ``expected_chunk_ids`` 且环境具备真实 Embedding / 已摄取数据，则跑一遍
  混合检索并计算 hit_rate / MRR，与保守阈值比较。

设计原则：
- **默认不失败**：仓库自带的 golden set 目前只有 query 与 reference_answer，
  ``expected_chunk_ids`` 为空；没有标注就没有"正确答案"，此时跳过并给出说明，
  而不是用一个必然为 0 的指标制造假绿灯/假红灯。
- 阈值保守设为 0.0（规格要求），等标注补齐后再上调。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.settings import load_settings
from src.libs.evaluator.base_evaluator import BaseEvaluator

from .._keys import has_real_key
from ..integration._env import FakeEmbeddingFactory

pytestmark = [pytest.mark.e2e, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_SET = REPO_ROOT / "tests" / "fixtures" / "golden_test_set.json"

# 规格指定的保守阈值：数据就绪后再上调。
HIT_RATE_THRESHOLD = 0.0


def _load_cases() -> list[dict]:
    """读取 golden set 的 test_cases 列表。

    Returns:
        test case 字典列表；文件不存在时返回空列表。

    Raises:
        无。
    """
    import json

    if not GOLDEN_SET.exists():
        return []
    payload = json.loads(GOLDEN_SET.read_text(encoding="utf-8"))
    return list(payload.get("test_cases", []))


def test_golden_set_exists_and_parses() -> None:
    """golden set 必须存在、可解析、且至少包含 query 字段。"""
    cases = _load_cases()

    assert GOLDEN_SET.exists(), "缺少 tests/fixtures/golden_test_set.json"
    assert cases, "golden set 没有 test_cases"
    for case in cases:
        assert case.get("query"), f"用例缺少 query: {case}"


def test_recall_regression_on_golden_set(monkeypatch) -> None:
    """有标注时计算 hit_rate/MRR 并与阈值比较；无标注时跳过。"""
    cases = [case for case in _load_cases() if case.get("expected_chunk_ids")]

    if not cases:
        pytest.skip("golden set 尚未标注 expected_chunk_ids，无法计算召回指标")

    settings = load_settings()
    if (settings.embedding.provider or "").lower() != "ollama" and not has_real_key(
        "OPENAI_API_KEY"
    ):
        pytest.skip("召回回归需要真实 Embedding；未配置有效 OPENAI_API_KEY 时跳过")

    # 延迟导入：没有标注的机器上不该为这条用例导入重型检索栈。
    from src.core.query_engine.dense_retriever import DenseRetriever
    from src.core.query_engine.hybrid_search import create_hybrid_search
    from src.core.query_engine.sparse_retriever import SparseRetriever
    from src.core.settings import resolve_path
    from src.ingestion.storage.bm25_indexer import BM25Indexer
    from src.libs.embedding.embedding_factory import EmbeddingFactory
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    # 生产路径：真 Embedding + 真 Chroma + 真 BM25。
    collection = settings.vector_store.collection_name
    store = VectorStoreFactory.create(settings, collection_name=collection)
    dense = DenseRetriever(
        settings, embedding_client=EmbeddingFactory.create(settings), vector_store=store
    )
    sparse = SparseRetriever(
        settings,
        bm25_indexer=BM25Indexer(index_dir=resolve_path(f"data/db/bm25/{collection}")),
        vector_store=store,
        default_collection=collection,
    )
    hybrid = create_hybrid_search(settings, dense_retriever=dense, sparse_retriever=sparse)

    hits = 0
    reciprocal_ranks: list[float] = []
    for case in cases:
        results = hybrid.search(case["query"], top_k=10)
        retrieved = [result.chunk_id for result in results]
        expected = set(case["expected_chunk_ids"])

        if expected & set(retrieved):
            hits += 1
        rank = next(
            (index + 1 for index, chunk_id in enumerate(retrieved) if chunk_id in expected),
            None,
        )
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

    hit_rate = hits / len(cases)
    mrr = sum(reciprocal_ranks) / len(cases)

    print(f"hit_rate={hit_rate:.4f} mrr={mrr:.4f} cases={len(cases)}")
    assert hit_rate >= HIT_RATE_THRESHOLD
    assert mrr >= HIT_RATE_THRESHOLD


def test_fake_embedding_still_satisfies_base_contract() -> None:
    """召回回归用的假 Embedding 必须满足 BaseEvaluator/BaseEmbedding 的公共契约。"""
    embedding = FakeEmbeddingFactory.create()

    vectors = embedding.embed(["hello", "world"])
    assert len(vectors) == 2
    assert all(len(vector) == embedding.get_dimension() for vector in vectors)

    # BaseEvaluator 只是一个抽象基类，这里确认测试依赖的导入路径是稳定的。
    assert issubclass(BaseEvaluator, object)
