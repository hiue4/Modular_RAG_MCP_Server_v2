"""集成测试：摄取后的真实混合检索链路（Dense ∥ Sparse → RRF → Rerank）。

覆盖点（对应验收 V3 与规格 7.3–7.7）：

- 摄取后 Dense / BM25 两路都能召回真实数据（假 Embedding 保证确定性）。
- ``HybridSearch.search`` 在真实存储上跑通，并落满 ``query_processing`` /
  ``dense_retrieval`` / ``sparse_retrieval`` / ``fusion`` 四个 trace 阶段。
- ``CoreReranker`` 在 ``provider=none`` 时原序直通（禁用路径不产生额外调用）。
- ``filters`` 的后置 metadata 过滤在真实 metadata 上生效（source_path 子串匹配）。

设计原则：
- 只替换 Embedding（无法离线调用真模型），Chroma / BM25 / 切分 / PDF 全部真实。
- 用同一份摄取结果做多组查询，避免每个断言都重跑流水线。
"""

from __future__ import annotations

from pathlib import Path

import pytest

import src.ingestion.pipeline as pipeline_module
from src.core.query_engine.dense_retriever import DenseRetriever
from src.core.query_engine.hybrid_search import create_hybrid_search
from src.core.query_engine.reranker import create_core_reranker
from src.core.query_engine.sparse_retriever import SparseRetriever
from src.core.trace.trace_context import TraceContext
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.storage.bm25_indexer import BM25Indexer
from src.libs.vector_store.vector_store_factory import VectorStoreFactory

from ._env import (
    FakeEmbedding,
    FakeEmbeddingFactory,
    build_test_pdf,
    make_integration_settings,
    redirect_pipeline_paths,
)

pytestmark = pytest.mark.integration

COLLECTION = "qtest"


@pytest.fixture(scope="module")
def ingested(tmp_path_factory, request) -> dict:
    """模块级夹具：摄取一份测试 PDF，返回组装查询链路所需的全部对象。

    Args:
        tmp_path_factory: pytest 的模块级临时目录工厂。
        request: pytest 的请求对象（用于取 monkeypatch 能力）。

    Returns:
        含 ``settings / store / bm25 / embedding / pdf`` 的字典。

    Raises:
        AssertionError: 摄取失败时（后续断言全都会失去意义，故直接失败）。

    Note:
        用模块级 fixture 是为了让多个查询用例共享一次摄取（Chroma 与 BM25 都是真实写盘，
        每个用例重跑一次流水线会让集成测试变慢）。
    """
    tmp_path = tmp_path_factory.mktemp("hybrid_search")
    monkeypatch = pytest.MonkeyPatch()

    # Step 1: 替换 Embedding 工厂并重定向路径，然后真实摄取。
    monkeypatch.setattr(pipeline_module, "EmbeddingFactory", FakeEmbeddingFactory)
    redirect_pipeline_paths(monkeypatch, tmp_path)
    settings = make_integration_settings(tmp_path, COLLECTION)
    pdf_path = build_test_pdf(tmp_path / "hybrid.pdf")

    pipeline = IngestionPipeline(settings, collection=COLLECTION)
    try:
        result = pipeline.run(pdf_path)
    finally:
        pipeline.close()
    assert result.success is True, result.error

    # Step 2: 组装查询侧对象（共享同一个真实 Chroma 与 BM25 索引目录）。
    store = VectorStoreFactory.create(settings, collection_name=COLLECTION)
    bm25 = BM25Indexer(index_dir=tmp_path / "data" / "db" / "bm25" / COLLECTION)
    assert bm25.load(COLLECTION) is True

    yield {
        "settings": settings,
        "store": store,
        "bm25": bm25,
        "embedding": FakeEmbedding(),
        "pdf": pdf_path,
        "tmp": tmp_path,
    }

    # Step 3: 收尾——撤销 monkeypatch，避免污染其它模块的用例。
    monkeypatch.undo()


def _build_hybrid(env: dict):
    """按真实工厂方式组装 HybridSearch（注入两路 retriever）。

    Args:
        env: ``ingested`` fixture 返回的字典。

    Returns:
        ``HybridSearch`` 实例。

    Raises:
        无。
    """
    settings = env["settings"]
    dense = DenseRetriever(
        settings,
        embedding_client=env["embedding"],
        vector_store=env["store"],
        default_top_k=5,
    )
    sparse = SparseRetriever(
        settings,
        bm25_indexer=env["bm25"],
        vector_store=env["store"],
        default_top_k=5,
        default_collection=COLLECTION,
    )
    return create_hybrid_search(settings, dense_retriever=dense, sparse_retriever=sparse)


def test_hybrid_search_returns_results_and_traces_all_stages(ingested: dict) -> None:
    """真实两路召回 + 融合：有结果且四个阶段全部埋点。"""
    hybrid = _build_hybrid(ingested)
    trace = TraceContext(trace_type="query")

    results = hybrid.search("BM25 sparse ranking function", top_k=5, trace=trace)

    # Step 1: 有召回（Dense 至少返回最近的向量；Sparse 命中 BM25 词）。
    assert results, "混合检索在已摄取的数据上返回空结果"
    assert all(result.chunk_id for result in results)

    # Step 2: 分数降序（RRF 融合分，同分时按 chunk_id 升序）。
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)

    # Step 3: 四个阶段齐全；两路并行，因此只锁定"首尾"，中间两段允许任意先后。
    stage_names = [stage["stage"] for stage in trace.stages]
    assert len(stage_names) == 4
    assert stage_names[0] == "query_processing"
    assert stage_names[-1] == "fusion"
    assert set(stage_names[1:3]) == {"dense_retrieval", "sparse_retrieval"}

    # Step 4: 阶段负载含规格要求的关键字段。
    dense_data = trace.get_stage_data("dense_retrieval") or {}
    sparse_data = trace.get_stage_data("sparse_retrieval") or {}
    fusion_data = trace.get_stage_data("fusion") or {}
    assert dense_data.get("method") == "dense"
    assert dense_data.get("result_count") == len(dense_data.get("chunks", []))
    assert sparse_data.get("method") == "bm25"
    assert fusion_data.get("method") == "rrf"
    assert fusion_data.get("result_count") == len(results)


def test_sparse_route_finds_lexical_match(ingested: dict) -> None:
    """BM25 路必须能命中索引里真实存在的词（验证 chunk_id 对齐不变量）。"""
    settings = ingested["settings"]
    sparse = SparseRetriever(
        settings,
        bm25_indexer=BM25Indexer(
            index_dir=Path(ingested["tmp"]) / "data" / "db" / "bm25" / COLLECTION
        ),
        vector_store=ingested["store"],
        default_top_k=5,
        default_collection=COLLECTION,
    )

    results = sparse.retrieve(["bm25"], collection=COLLECTION)

    assert results, "BM25 未命中索引中的 'bm25'——chunk_id 对齐可能已破坏"
    # 回查到的正文必须非空（BM25 只存 id+分数，正文来自向量库）。
    assert any(result.text.strip() for result in results)


def test_reranker_disabled_returns_original_order(ingested: dict) -> None:
    """``provider=none`` 时 CoreReranker 原序截断，不标记 fallback。"""
    hybrid = _build_hybrid(ingested)
    results = hybrid.search("retrieval augmented generation", top_k=5)

    reranker = create_core_reranker(ingested["settings"])
    rerank_result = reranker.rerank("retrieval augmented generation", results, top_k=3)

    assert reranker.is_enabled is False
    assert rerank_result.used_fallback is False
    assert len(rerank_result.results) <= 3
    assert [item.chunk_id for item in rerank_result.results] == [
        item.chunk_id for item in results[:3]
    ]


def test_source_path_filter_applies_after_fusion(ingested: dict) -> None:
    """后置 metadata 过滤：source_path 子串匹配命中真实 PDF 路径。"""
    hybrid = _build_hybrid(ingested)
    pdf_name = Path(ingested["pdf"]).name

    # Step 1: 用一个真实存在的子串过滤，应仍有结果。
    matched = hybrid.search("BM25", top_k=5, filters={"source_path": pdf_name})
    assert matched
    assert all(pdf_name in result.metadata.get("source_path", "") for result in matched)

    # Step 2: 用一个绝不存在的子串过滤，应得到空列表。
    missing = hybrid.search("BM25", top_k=5, filters={"source_path": "no-such-file.pdf"})
    assert missing == []
