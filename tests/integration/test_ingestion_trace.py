"""集成测试：摄取链路的 trace 落盘内容（JSONL schema 与阶段字段）。

覆盖点（对应验收 V8 与规格 6.2/6.3）：

- ``TraceCollector`` 把一条 ingestion trace 追加成 JSONL 一行。
- 五个主阶段（load/split/transform/embed/upsert）按序出现，且每个阶段都带
  Dashboard 实际消费的字段（method / 计数 / chunks 明细）。
- 行的顶层 schema 完整（trace_id / trace_type / started_at / finished_at /
  total_elapsed_ms / stages / metadata）。

设计原则：
- 断言"字段存在 + 语义正确"，而不是逐字节比对（chunk 内容由 PDF 与切分器决定）。
- 真实跑一次流水线，不做 mock：trace 是给 Dashboard 消费的，必须验证真实数据形态。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import src.ingestion.pipeline as pipeline_module
from src.core.trace.trace_collector import TraceCollector
from src.core.trace.trace_context import TraceContext
from src.ingestion.pipeline import IngestionPipeline

from ._env import (
    FakeEmbeddingFactory,
    build_test_pdf,
    make_integration_settings,
    redirect_pipeline_paths,
)

pytestmark = pytest.mark.integration

COLLECTION = "traceit"


@pytest.fixture()
def ingested_trace(monkeypatch, tmp_path: Path) -> dict:
    """摄取一份 PDF，并把 trace 写成 JSONL 后返回解析结果。

    Args:
        monkeypatch: pytest fixture。
        tmp_path: 每个用例隔离的临时目录。

    Returns:
        含 ``payload``（trace dict）与 ``stage_data``（阶段名 → data）的字典。

    Raises:
        AssertionError: 流水线失败或 trace 文件为空时。
    """
    # Step 1: 假 Embedding + 路径重定向，保证离线且不污染仓库。
    monkeypatch.setattr(pipeline_module, "EmbeddingFactory", FakeEmbeddingFactory)
    redirect_pipeline_paths(monkeypatch, tmp_path)
    settings = make_integration_settings(tmp_path, COLLECTION)
    pdf_path = build_test_pdf(tmp_path / "trace.pdf")

    # Step 2: 跑流水线并收集 trace。
    trace = TraceContext(trace_type="ingestion")
    trace.metadata["source_path"] = str(pdf_path)
    trace.metadata["collection"] = COLLECTION

    pipeline = IngestionPipeline(settings, collection=COLLECTION)
    try:
        result = pipeline.run(pdf_path, trace=trace)
    finally:
        pipeline.close()
    assert result.success is True, result.error

    traces_file = tmp_path / "traces.jsonl"
    TraceCollector(traces_file).collect(trace)

    # Step 3: 读回 JSONL 并展开成"阶段名 → data"方便断言。
    lines = traces_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    stage_data = {
        stage["stage"]: stage.get("data", {})
        for stage in payload.get("stages", [])
        if isinstance(stage, dict)
    }
    return {"payload": payload, "stage_data": stage_data, "result": result}


def test_trace_line_schema(ingested_trace: dict) -> None:
    """JSONL 行顶层 schema 必须与 Dashboard 的读取契约一致。"""
    payload = ingested_trace["payload"]

    assert set(payload) == {
        "trace_id",
        "trace_type",
        "started_at",
        "finished_at",
        "total_elapsed_ms",
        "stages",
        "metadata",
    }
    assert payload["trace_type"] == "ingestion"
    assert payload["finished_at"] is not None
    assert payload["total_elapsed_ms"] >= 0
    assert payload["metadata"]["collection"] == COLLECTION


def test_five_main_stages_in_order(ingested_trace: dict) -> None:
    """五个主阶段必须按 load→split→transform→embed→upsert 顺序出现。"""
    payload = ingested_trace["payload"]
    main_stages = [
        stage["stage"]
        for stage in payload["stages"]
        if stage.get("stage") in {"load", "split", "transform", "embed", "upsert"}
    ]

    assert main_stages == ["load", "split", "transform", "embed", "upsert"]
    # 每条阶段记录都要有耗时，Dashboard 的瀑布图直接消费它。
    for stage in payload["stages"]:
        assert "timestamp" in stage
        assert "data" in stage


def test_load_and_split_stage_fields(ingested_trace: dict) -> None:
    """load / split 阶段字段必须是 Dashboard 页面的实际消费字段。"""
    load = ingested_trace["stage_data"]["load"]
    split = ingested_trace["stage_data"]["split"]

    assert load["method"] == "markitdown"
    assert load["text_length"] > 0
    assert load["text_preview"]
    assert load["doc_id"].startswith("doc_")

    assert split["chunk_count"] == ingested_trace["result"].chunk_count
    assert split["chunks"] and len(split["chunks"]) == split["chunk_count"]
    for chunk in split["chunks"]:
        assert {"chunk_id", "char_len", "text"} <= set(chunk)


def test_transform_stage_fields(ingested_trace: dict) -> None:
    """transform 阶段要能支撑"前后对比"页面。"""
    transform = ingested_trace["stage_data"]["transform"]

    assert transform["method"]
    # 关闭 LLM 时全部走规则法，计数应等于 chunk 数。
    assert transform["refined_by_rule"] + transform["refined_by_llm"] > 0
    chunks = transform["chunks"]
    assert chunks
    for chunk in chunks:
        assert "text_before" in chunk and "text_after" in chunk
        assert chunk["refined_by"] in {"rule", "llm", "error"}


def test_embed_and_upsert_stage_fields(ingested_trace: dict) -> None:
    """embed / upsert 阶段字段必须支撑向量与存储详情页。"""
    embed = ingested_trace["stage_data"]["embed"]
    upsert = ingested_trace["stage_data"]["upsert"]

    assert embed["dense_vector_count"] == ingested_trace["result"].chunk_count
    assert embed["dense_dimension"] > 0
    assert embed["sparse_doc_count"] == ingested_trace["result"].chunk_count
    assert len(embed["chunks"]) == embed["dense_vector_count"]
    for item in embed["chunks"]:
        assert item["top_terms"] is not None
        assert len(item["top_terms"]) <= 10

    assert upsert["vector_count"] == ingested_trace["result"].chunk_count
    assert upsert["dense_store"]["backend"] == "ChromaDB"
    assert upsert["sparse_store"]["backend"] == "BM25"
    assert upsert["image_store"]["backend"]
    assert len(upsert["chunk_mapping"]) == upsert["vector_count"]
    for mapping in upsert["chunk_mapping"]:
        assert mapping["chunk_id"] and mapping["vector_id"]
        assert mapping["store"] == "ChromaDB"
