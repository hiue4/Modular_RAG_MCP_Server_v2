"""集成测试：真实六阶段摄取流水线（Chroma + BM25 + 图片库 + SQLite 全真实）。

覆盖点（对应验收 V2 与规格 9.1/9.2）：

- 一次 ``run()`` 正常完成：六阶段进度回调序列、chunk/图片/向量计数、四类产物落盘。
- 同一文件再次 ``run()`` 命中 SHA256 去重 → ``skipped=True``，只回调 integrity。
- ``force=True`` 重跑仍然幂等：Chroma 计数不变（确定性 ID + upsert）。
- 失败路径：不存在的文件 → ``success=False`` 且记录 failed（允许重试）。

设计原则：
- Embedding 用确定性假件（``FakeEmbedding``），其余全部真实：真实 PDF 解析、真实切分、
  真实 Chroma、真实 BM25 JSON、真实 SQLite。
- 所有可写路径经 ``redirect_pipeline_paths`` 重定向到 ``tmp_path``，不污染仓库。
"""

from __future__ import annotations

from pathlib import Path

import pytest

import src.ingestion.pipeline as pipeline_module
from src.core.trace.trace_context import TraceContext
from src.ingestion.pipeline import IngestionPipeline
from src.libs.vector_store.vector_store_factory import VectorStoreFactory

from ._env import (
    FakeEmbeddingFactory,
    build_test_pdf,
    make_integration_settings,
    redirect_pipeline_paths,
)

pytestmark = pytest.mark.integration

COLLECTION = "itest"


@pytest.fixture()
def pipeline_env(monkeypatch, tmp_path: Path):
    """准备一套隔离的摄取环境（假 Embedding + 临时路径 + 真实存储）。

    Args:
        monkeypatch: pytest fixture，用于替换工厂与路径解析。
        tmp_path: 每个用例独立的临时目录。

    Returns:
        ``(settings, pdf_path, tmp_path)`` 三元组。

    Raises:
        ImportError: 环境缺少 pymupdf/PIL 时。
    """
    # Step 1: 把 pipeline 模块里的 EmbeddingFactory 换成确定性假件（不联网）。
    monkeypatch.setattr(pipeline_module, "EmbeddingFactory", FakeEmbeddingFactory)
    # Step 2: 把 data/、logs/ 相对路径重定向到临时目录。
    redirect_pipeline_paths(monkeypatch, tmp_path)
    # Step 3: 构造测试配置与测试 PDF。
    settings = make_integration_settings(tmp_path, COLLECTION)
    pdf_path = build_test_pdf(tmp_path / "sample.pdf")
    return settings, pdf_path, tmp_path


def test_full_pipeline_run_creates_all_artifacts(pipeline_env) -> None:
    """一次摄取：进度六连、计数正确、四类产物齐全。"""
    settings, pdf_path, tmp_path = pipeline_env

    progress: list[tuple[str, int, int]] = []
    pipeline = IngestionPipeline(settings, collection=COLLECTION)
    try:
        result = pipeline.run(
            pdf_path,
            trace=TraceContext(trace_type="ingestion"),
            on_progress=lambda stage, current, total: progress.append((stage, current, total)),
        )
    finally:
        pipeline.close()

    # Step 1: 成功与计数。
    assert result.success is True, result.error
    assert result.chunk_count > 0
    assert result.image_count == 1
    assert len(result.vector_ids) == result.chunk_count

    # Step 2: 六阶段进度序列严格按规格（每阶段开始时触发）。
    assert progress == [
        ("integrity", 1, 6),
        ("load", 2, 6),
        ("split", 3, 6),
        ("transform", 4, 6),
        ("embed", 5, 6),
        ("upsert", 6, 6),
    ]

    # Step 3: 四类产物落盘。
    bm25_file = tmp_path / "data" / "db" / "bm25" / COLLECTION / f"{COLLECTION}_bm25.json"
    assert bm25_file.exists(), "BM25 JSON 索引未生成"
    assert (tmp_path / "data" / "db" / "image_index.db").exists(), "图片 SQLite 索引未生成"
    assert (tmp_path / "data" / "db" / "ingestion_history.db").exists(), "去重表未生成"
    assert list((tmp_path / "data" / "images").rglob("*.png")), "图片文件未落盘"

    # Step 4: Chroma 里的向量条数与 chunk 数一致。
    store = VectorStoreFactory.create(settings, collection_name=COLLECTION)
    assert store.get_collection_stats()["count"] == result.chunk_count


def test_second_run_is_skipped_by_hash(pipeline_env) -> None:
    """同文件第二次摄取：SHA256 命中 → 直接 SKIP，只回调 integrity。"""
    settings, pdf_path, _tmp = pipeline_env

    first = IngestionPipeline(settings, collection=COLLECTION)
    try:
        assert first.run(pdf_path).success is True
    finally:
        first.close()

    progress: list[tuple[str, int, int]] = []
    second = IngestionPipeline(settings, collection=COLLECTION)
    try:
        result = second.run(pdf_path, on_progress=lambda s, c, t: progress.append((s, c, t)))
    finally:
        second.close()

    assert result.success is True
    assert result.stages["integrity"]["skipped"] is True
    assert result.stages["integrity"]["reason"] == "already_processed"
    assert progress == [("integrity", 1, 6)]


def test_force_rerun_is_idempotent(pipeline_env) -> None:
    """``force=True`` 绕过去重重跑，但确定性 ID + upsert 使向量数不变。"""
    settings, pdf_path, _tmp = pipeline_env

    baseline = IngestionPipeline(settings, collection=COLLECTION)
    try:
        first = baseline.run(pdf_path)
    finally:
        baseline.close()
    assert first.success is True

    forced = IngestionPipeline(settings, collection=COLLECTION, force=True)
    try:
        second = forced.run(pdf_path)
    finally:
        forced.close()

    assert second.success is True
    assert second.stages["integrity"]["skipped"] is False
    store = VectorStoreFactory.create(settings, collection_name=COLLECTION)
    # Step 关键断言：重跑不产生重复数据（幂等）。
    assert store.get_collection_stats()["count"] == first.chunk_count


def test_missing_file_returns_failed_result(pipeline_env) -> None:
    """不存在的文件 → success=False、error 非空、去重表记为 failed（可重试）。"""
    settings, _pdf, tmp_path = pipeline_env
    pipeline = IngestionPipeline(settings, collection=COLLECTION)
    try:
        result = pipeline.run(tmp_path / "does_not_exist.pdf")
        failed_hash = result.stages.get("integrity", {}).get("file_hash")

        assert result.success is False
        assert result.error
        # failed 记录不阻止重试：should_skip 必须为 False。
        if failed_hash:
            assert pipeline.integrity_checker.should_skip(failed_hash) is False
    finally:
        pipeline.close()


def _detach_daily_handlers() -> None:
    """摘掉并关闭挂在 root 上的按日期 FileHandler。

    Returns:
        None。

    Raises:
        无。

    Note:
        root handler 是进程级状态；不清理会让后续用例的日志写进已删除的临时文件。
    """
    import logging

    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_daily_log_file", None):
            root.removeHandler(handler)
            handler.close()


def test_pipeline_writes_stage_logs(pipeline_env, tmp_path: Path) -> None:
    """一次真实摄取后，按日期日志里应能看到六个阶段与最终成功行。

    这是"用户能知道跑到哪一步"的直接验收：日志文件里必须出现
    ``START / integrity / load / split / transform / embed / upsert / succeeded``。
    """
    settings, pdf_path, _tmp = pipeline_env
    from src.observability.logger import configure_cli_logging

    log_path = configure_cli_logging("itest_pipeline", log_dir=tmp_path / "runlogs", console=False)
    try:
        pipeline = IngestionPipeline(settings, collection=COLLECTION)
        try:
            result = pipeline.run(pdf_path)
        finally:
            pipeline.close()
        assert result.success is True, result.error
    finally:
        _detach_daily_handlers()

    text = log_path.read_text(encoding="utf-8")
    for marker in (
        "START",
        "integrity ok",
        "load done",
        "split done",
        "refine done",
        "enrich done",
        "transform done",
        "embed done",
        "upsert done",
        "Ingestion succeeded",
    ):
        assert marker in text, f"日志缺少阶段行：{marker}"
