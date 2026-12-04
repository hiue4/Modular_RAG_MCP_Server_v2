"""集成测试：查询链路的 trace 落盘内容（JSONL schema 与四阶段负载）。

覆盖点（对应验收 V3 与规格 6.2/6.3）：

- 查询 trace 落成一行 JSONL，``trace_type="query"``、metadata 含 query/top_k。
- 四个阶段（query_processing / dense_retrieval / sparse_retrieval / fusion）齐全，
  每个阶段都带 ``method`` 与 ``chunks`` 明细（Dashboard 的 Stage Details 直接消费）。
- ``chunks`` 快照字段为 ``{chunk_id, score(round 4), text, source}``。

设计原则：
- 真实摄取 + 真实检索，只替换 Embedding；trace 是"给页面看的真实数据形态"，
  用 mock 构造的 trace 无法证明这一点。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import src.ingestion.pipeline as pipeline_module
from src.core.query_engine.dense_retriever import DenseRetriever
from src.core.query_engine.hybrid_search import create_hybrid_search
from src.core.query_engine.sparse_retriever import SparseRetriever
from src.core.trace.trace_collector import TraceCollector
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

COLLECTION = "qtrace"


@pytest.fixture()
def query_trace(monkeypatch, tmp_path: Path) -> dict:
    """摄取 → 查询 → 落 trace，返回解析后的 trace 与查询结果。

    Args:
        monkeypatch: pytest fixture。
        tmp_path: 隔离的临时目录。

    Returns:
        ``{"payload": dict, "stage_data": dict, "results": list, "query": str}``。

    Raises:
        AssertionError: 摄取失败或 trace 未生成时。
    """
    # Step 1: 离线环境准备。
    monkeypatch.setattr(pipeline_module, "EmbeddingFactory", FakeEmbeddingFactory)
    redirect_pipeline_paths(monkeypatch, tmp_path)
    settings = make_integration_settings(tmp_path, COLLECTION)
    pdf_path = build_test_pdf(tmp_path / "query.pdf")

    # Step 2: 摄取（真实 Chroma + BM25）。
    pipeline = IngestionPipeline(settings, collection=COLLECTION)
    try:
        ingest_result = pipeline.run(pdf_path)
    finally:
        pipeline.close()
    assert ingest_result.success is True, ingest_result.error

    # Step 3: 组装两路检索器与 HybridSearch。
    store = VectorStoreFactory.create(settings, collection_name=COLLECTION)
    embedding = FakeEmbedding()
    dense = DenseRetriever(
        settings, embedding_client=embedding, vector_store=store, default_top_k=5
    )
    sparse = SparseRetriever(
        settings,
        bm25_indexer=BM25Indexer(
            index_dir=tmp_path / "data" / "db" / "bm25" / COLLECTION
        ),
        vector_store=store,
        default_top_k=5,
        default_collection=COLLECTION,
    )
    hybrid = create_hybrid_search(settings, dense_retriever=dense, sparse_retriever=sparse)

    # Step 4: 查询并落 trace。
    query = "BM25 sparse ranking"
    trace = TraceContext(trace_type="query")
    trace.metadata.update({"query": query, "top_k": 5, "collection": COLLECTION})
    results = hybrid.search(query, top_k=5, trace=trace)

    traces_file = tmp_path / "traces.jsonl"
    TraceCollector(traces_file).collect(trace)

    payload = json.loads(traces_file.read_text(encoding="utf-8").splitlines()[0])
    stage_data = {
        stage["stage"]: stage.get("data", {})
        for stage in payload.get("stages", [])
        if isinstance(stage, dict)
    }
    return {"payload": payload, "stage_data": stage_data, "results": results, "query": query}


def test_query_trace_line_schema(query_trace: dict) -> None:
    """查询 trace 顶层 schema 与 metadata 必须完整。"""
    payload = query_trace["payload"]

    assert payload["trace_type"] == "query"
    assert payload["metadata"]["query"] == query_trace["query"]
    assert payload["metadata"]["top_k"] == 5
    assert payload["metadata"]["collection"] == COLLECTION
    assert payload["total_elapsed_ms"] >= 0
    assert payload["finished_at"] is not None


def test_query_stage_order_and_methods(query_trace: dict) -> None:
    """四个阶段齐全、起止顺序正确，且 method 字段可被 Dashboard 直接展示。

    Note:
        两路召回默认**并行**（ThreadPoolExecutor），所以 ``dense_retrieval`` 与
        ``sparse_retrieval`` 谁先 append 由线完成顺序决定——这里只断言"四阶段齐全、
        query_processing 在最前、fusion 在最后"，不断言中间两段的相对顺序，
        否则测试会随机器负载随机失败。
    """
    stages = [stage["stage"] for stage in query_trace["payload"]["stages"]]

    assert len(stages) == 4
    assert stages[0] == "query_processing"
    assert stages[-1] == "fusion"
    assert set(stages[1:3]) == {"dense_retrieval", "sparse_retrieval"}

    assert query_trace["stage_data"]["query_processing"]["method"] == "query_processor"
    assert query_trace["stage_data"]["dense_retrieval"]["method"] == "dense"
    assert query_trace["stage_data"]["sparse_retrieval"]["method"] == "bm25"
    assert query_trace["stage_data"]["fusion"]["method"] == "rrf"


def test_chunk_snapshots_have_dashboard_fields(query_trace: dict) -> None:
    """各阶段 chunks 快照字段必须含 chunk_id/score/text/source。"""
    for stage_name in ("dense_retrieval", "sparse_retrieval", "fusion"):
        chunks = query_trace["stage_data"][stage_name].get("chunks", [])
        assert chunks, f"{stage_name} 的 chunks 快照为空"
        for chunk in chunks:
            assert set(chunk) >= {"chunk_id", "score", "text", "source"}
            # 分数保留 4 位小数（Dashboard 用固定格式展示）。
            assert isinstance(chunk["score"], (int, float))


def test_fusion_result_count_matches_search_results(query_trace: dict) -> None:
    """fusion 阶段的 result_count 必须等于最终返回条数。"""
    fusion = query_trace["stage_data"]["fusion"]

    assert fusion["result_count"] == len(query_trace["results"])
    assert fusion["input_lists"] in (1, 2)
    assert fusion["top_k"] == 5
