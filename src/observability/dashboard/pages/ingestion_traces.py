"""页面 4：摄取追踪——瀑布图、诊断、五个阶段详情（含 Transform 前后对比）。

为什么存在这个模块
------------------
一次摄取会经过 integrity → load → split → transform → embed → upsert 六个阶段，任何
一步异常都会让"文档进了库但搜不到"。本页把 ``trace_type="ingestion"`` 的 trace 逐条
展开：先给 5 个总览指标与横向耗时瀑布图，再用诊断提示指出缺失阶段/零产出阶段，最后
按存在的阶段动态生成标签页，深入到 chunk 级对比（Transform 的 text_before/text_after
双列对比是排查"LLM 精修把内容改坏"的关键视图，规格 11.6）。

它在流水线中的位置
------------------
    IngestionPipeline ──TraceContext.record_stage──> logs/traces.jsonl
                                                          │
                                                          └──TraceService──> pages/ingestion_traces.py

设计原则：
- **动态标签页**：只渲染 trace 里真实存在的阶段；旧 trace / 失败 trace 不会开出空页。
- **字段全防御**：trace 是 JSONL 自由字典，所有字段用 ``.get`` + 类型兜底读取。
- **诊断先行**：指标与图之后立刻给出"哪里不对、怎么排查"，而不是让用户自己比对数字。

注意事项：
- Transform / Embed 的 chunks 明细可能很大，全部用 expander 折叠，避免首屏卡顿。
- ``st.bar_chart(horizontal=True)`` 需要 DataFrame；pandas 导入失败时退化成表格。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import streamlit as st

from src.observability.dashboard.services.trace_service import TraceService
from src.observability.logger import get_logger

logger = get_logger("modular-rag.dashboard.pages.ingestion_traces")

# 五个主阶段的展示名与顺序（integrity 只做补充信息，不进瀑布图主序列）。
_MAIN_STAGES: tuple[str, ...] = ("load", "split", "transform", "embed", "upsert")
_STAGE_LABELS: dict[str, str] = {
    "load": "📄 Load",
    "split": "✂️ Split",
    "transform": "🔄 Transform",
    "embed": "🔢 Embed",
    "upsert": "💾 Upsert",
}


def render() -> None:
    """渲染摄取追踪页。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。trace 读取失败降级为 ``st.error``；空数据给 ``st.info``。

    Note:
        只取 ``trace_type="ingestion"`` 且按 started_at 倒序（TraceService 保证），
        第一条默认展开，符合"最新一次摄取最值得看"的使用习惯。
    """
    # Step 1: 页头。
    st.markdown("## 🔬 Ingestion Traces")
    st.caption("Pipeline waterfall, diagnostics and per-stage details for every ingestion run.")

    # Step 2: 读取 ingestion trace（TraceService 已做倒序 + 坏行跳过）。
    try:
        traces = TraceService().list_traces(trace_type="ingestion", limit=100)
    except Exception as exc:
        st.error(f"Failed to load ingestion traces: {exc}")
        return

    # Step 3: 空数据引导。
    if not traces:
        st.info(
            "No ingestion trace found. Go to **📥 Ingestion Manager** or run "
            "`python scripts/ingest.py --path <file>` to create one."
        )
        return

    st.caption(f"Showing {len(traces)} ingestion trace(s), newest first.")

    # Step 4: 逐条渲染；仅第一条默认展开，其余折叠保持列表可扫读。
    for index, trace in enumerate(traces):
        _render_trace(trace, expanded=(index == 0), trace_index=index)


def _render_trace(trace: dict[str, Any], expanded: bool, trace_index: int = 0) -> None:
    """渲染单条摄取 trace。

    Args:
        trace: 单条 trace dict。
        expanded: expander 是否默认展开。
        trace_index: trace 在页面列表中的序号，用于生成跨 trace 唯一的 widget key。

    Returns:
        None。

    Raises:
        无。各区块内部独立容错。

    Note:
        expander 标题形如 ``📄 **文件** · 1234.56 ms · 2026-…``。
    """
    metadata_raw = trace.get("metadata")
    metadata: dict[str, Any] = metadata_raw if isinstance(metadata_raw, dict) else {}
    source_path = str(metadata.get("source_path") or "unknown")
    file_name = Path(source_path).name or source_path
    total_ms = _safe_float(trace.get("total_elapsed_ms"))
    started_at = str(trace.get("started_at") or "-")

    title = f"📄 **{file_name}** · {_format_ms(total_ms)} · {started_at}"
    with st.expander(title, expanded=expanded):
        # Step 1: 汇总出"阶段名 → data"与"阶段名 → 耗时"两张索引，后续区块共用。
        stages = _stage_map(trace)
        timings = _timings_map(trace)

        # Step 2: 顶部 5 列总览指标。
        _render_pipeline_overview(stages, total_ms)

        # Step 3: integrity 阶段单独一行 caption（跳过/哈希/大小），不占主指标位。
        _render_integrity_summary(stages.get("integrity"))

        # Step 4: 横向瀑布图 + 精确耗时表。
        _render_stage_timings(stages, timings)

        # Step 5: 诊断提示——缺失阶段、零产出、阶段内 error。
        _render_ingestion_diagnostics(stages)

        # Step 6: 按存在的阶段动态生成详情标签页。
        key_prefix = f"ingestion_{trace.get('trace_id') or trace_index}"
        _render_stage_details(stages, key_prefix)


def _stage_map(trace: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """把 trace 的 stages 折叠成 ``{stage_name: data}``（后者覆盖前者）。

    Args:
        trace: 单条 trace dict。

    Returns:
        阶段名到 data dict 的映射；data 非 dict 的阶段被忽略。

    Raises:
        无。

    Note:
        同阶段多次记录取最后一次（last-write-wins），与 TraceContext.get_stage_data
        的语义一致；瀑布图需要每一次耗时时另行使用 :func:`_timings_map`。
    """
    result: dict[str, dict[str, Any]] = {}
    stages = trace.get("stages")
    if not isinstance(stages, list):
        return result
    # Step 1: 顺序遍历，后出现的覆盖先出现的。
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        name = str(stage.get("stage") or "")
        data = stage.get("data")
        if name and isinstance(data, dict):
            result[name] = data
    return result


def _timings_map(trace: dict[str, Any]) -> dict[str, float]:
    """提取 ``{stage_name: elapsed_ms}``（同阶段累加）。

    Args:
        trace: 单条 trace dict。

    Returns:
        阶段名到耗时（毫秒）的映射；非法耗时按 0 计。

    Raises:
        无。

    Note:
        同阶段多次记录（重试/多批次）时累加，瀑布图展示的是该阶段总开销。
    """
    timings: dict[str, float] = {}
    stages = trace.get("stages")
    if not isinstance(stages, list):
        return timings
    # Step 1: 逐条累加；阶段名缺失的记录跳过。
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        name = str(stage.get("stage") or "")
        if not name:
            continue
        timings[name] = timings.get(name, 0.0) + _safe_float(stage.get("elapsed_ms"))
    # Step 2: 统一保留两位小数，与 TraceContext 的落盘精度一致。
    return {name: round(value, 2) for name, value in timings.items()}


def _render_pipeline_overview(stages: dict[str, dict[str, Any]], total_ms: float) -> None:
    """渲染 Pipeline Overview 的 5 列 metric。

    Args:
        stages: 阶段名到 data 的映射。
        total_ms: 整条 trace 的总耗时（毫秒）。

    Returns:
        None。

    Raises:
        无。

    Note:
        指标口径按规格 11.6：Doc Length ← load.text_length、Chunks ← split.chunk_count、
        Images ← load.image_count、Vectors ← upsert.vector_count、Total Time ← trace 总耗时。
    """
    load_data = stages.get("load", {})
    split_data = stages.get("split", {})
    upsert_data = stages.get("upsert", {})

    columns = st.columns(5)
    # Step 1: 逐列渲染，缺失字段一律显示 0 / —，不抛 KeyError。
    with columns[0]:
        st.metric("Doc Length", f"{_safe_int(load_data.get('text_length')):,} chars")
    with columns[1]:
        st.metric("Chunks", f"{_safe_int(split_data.get('chunk_count')):,}")
    with columns[2]:
        st.metric("Images", f"{_safe_int(load_data.get('image_count')):,}")
    with columns[3]:
        st.metric("Vectors", f"{_safe_int(upsert_data.get('vector_count')):,}")
    with columns[4]:
        st.metric("Total Time", _format_ms(total_ms))


def _render_integrity_summary(data: dict[str, Any] | None) -> None:
    """渲染 integrity 阶段的单行摘要。

    Args:
        data: integrity 阶段 data；缺失时为 None。

    Returns:
        None。

    Raises:
        无。

    Note:
        integrity 不在五主阶段瀑布图中，但"是否命中去重（skipped）"是理解后续阶段
        为何为空的关键，因此保留一行 caption。
    """
    # Step 1: 没有 integrity 记录时不占版面。
    if not data:
        return
    # Step 2: 拼接去重状态、哈希前 16 位与文件大小。
    skipped = bool(data.get("skipped"))
    file_hash = str(data.get("file_hash") or "")[:16]
    file_size = data.get("file_size")
    st.caption(
        f"🔍 Integrity: {'⏭️ skipped (already ingested)' if skipped else '✅ passed'} · "
        f"hash=`{file_hash or '-'}` · size={file_size if file_size is not None else '-'}"
    )


def _render_stage_timings(
    stages: dict[str, dict[str, Any]], timings: dict[str, float]
) -> None:
    """渲染五主阶段横向瀑布图与精确耗时表。

    Args:
        stages: 阶段名到 data 的映射（只用于判断阶段是否存在）。
        timings: 阶段名到耗时（毫秒）的映射。

    Returns:
        None。

    Raises:
        无。DataFrame 构造失败时退化为表格。

    Note:
        ``st.bar_chart(..., horizontal=True)`` 是规格 11.6 的明确要求；横向条形图让
        "哪一步最慢"在长阶段名场景下依然一屏可读。
    """
    st.markdown("#### ⏱️ Stage Timings")

    # Step 1: 只保留真实存在的主阶段，顺序固定。
    rows = [
        {"stage": name, "elapsed_ms": round(timings.get(name, 0.0), 2)}
        for name in _MAIN_STAGES
        if name in stages
    ]
    if not rows:
        st.info("No main pipeline stage recorded in this trace.")
        return

    # Step 2: 优先画横向条形图；pandas/Streamlit 版本问题则跳过图形只留表格。
    try:
        import pandas as pd

        frame = pd.DataFrame(rows)
        st.bar_chart(frame, x="stage", y="elapsed_ms", horizontal=True, height=220)
    except Exception as exc:  # pragma: no cover - 依赖 Streamlit/pandas 版本
        logger.debug("Failed to render stage bar chart: %s", exc)

    # Step 3: 精确耗时表格（保留两位小数），供复制到 issue/报告。
    st.dataframe(rows, width="stretch", hide_index=True)


def _render_ingestion_diagnostics(stages: dict[str, dict[str, Any]]) -> None:
    """渲染摄取链路诊断提示。

    Args:
        stages: 阶段名到 data 的映射。

    Returns:
        None。

    Raises:
        无。

    Note:
        诊断顺序：缺失阶段（load 缺失是 error，其余 warning）→ 阶段内 error 字段
        → 零产出警告 → transform 全 0 的 info。全部正常时给一条 success。
    """
    st.markdown("#### 🩺 Diagnostics")
    issues_found = False

    # Step 1: load 缺失通常意味着文档损坏/解析失败，级别最高。
    if "load" not in stages:
        st.error("❌ **Load** stage is missing — the document may be corrupted or unreadable.")
        issues_found = True

    # Step 2: 其余主阶段缺失只影响该阶段能力，用 warning。
    for name in _MAIN_STAGES:
        if name == "load" or name in stages:
            continue
        st.warning(f"⚠️ **{_title(name)}** stage is missing from this trace.")
        issues_found = True

    # Step 3: 任一阶段 data 带 error 字段 → 原样展示错误信息。
    for name, data in stages.items():
        if isinstance(data, dict) and data.get("error"):
            st.error(f"❌ **{_title(name)}** reported an error: {data.get('error')}")
            issues_found = True

    load_data = stages.get("load", {})
    split_data = stages.get("split", {})
    transform_data = stages.get("transform", {})
    embed_data = stages.get("embed", {})
    upsert_data = stages.get("upsert", {})

    # Step 4: 零文本——PDF 可能是纯图片扫描件，需要 OCR/视觉链路。
    if "load" in stages and _safe_int(load_data.get("text_length")) == 0:
        st.warning(
            "⚠️ Loaded document has **0 characters** — it may be a scanned PDF without a text layer."
        )
        issues_found = True

    # Step 5: 切分 0 块意味着后续全空，通常是 loader 没拿到正文。
    if "split" in stages and _safe_int(split_data.get("chunk_count")) == 0:
        st.warning("⚠️ Split produced **0 chunks** — check the loader output and chunk_size.")
        issues_found = True

    # Step 6: 向量数为 0 说明 embedding 没产出（batch 为空或 provider 失败）。
    if "embed" in stages and _safe_int(embed_data.get("dense_vector_count")) == 0:
        st.warning("⚠️ Embed produced **0 dense vectors** — check the embedding provider/batch input.")
        issues_found = True

    # Step 7: upsert 0 向量说明写入阶段没有可写内容（或全部失败被吞）。
    if "upsert" in stages and _safe_int(upsert_data.get("vector_count")) == 0:
        st.warning("⚠️ Upsert wrote **0 vectors** — Chroma/BM25 may be out of sync with the pipeline.")
        issues_found = True

    # Step 8: transform 四个计数全 0 只是"没开 LLM 增强"的正常配置，给 info。
    transform_total = sum(
        _safe_int(transform_data.get(key))
        for key in (
            "refined_by_llm",
            "refined_by_rule",
            "enriched_by_llm",
            "enriched_by_rule",
            "captioned_chunks",
        )
    )
    if "transform" in stages and transform_total == 0:
        st.info("ℹ️ Transform made no changes — chunk_refiner / metadata_enricher may be disabled.")
        issues_found = True

    # Step 9: 全部正常时给一条明确结论，避免用户猜"没提示是不是没检查"。
    if not issues_found:
        st.success("✅ No anomaly detected in this ingestion trace.")


def _render_stage_details(stages: dict[str, dict[str, Any]], key_prefix: str) -> None:
    """按存在的阶段动态生成 Stage Details 标签页。

    Args:
        stages: 阶段名到 data 的映射。
        key_prefix: 跨 trace 唯一的 widget key 前缀（避免重复控件 ID）。

    Returns:
        None。

    Raises:
        无。

    Note:
        标签页顺序固定为 Load → Split → Transform → Embed → Upsert；只出现存在的阶段。
    """
    st.markdown("#### 🔍 Stage Details")

    # Step 1: 收集 (label, renderer, data) 三元组；renderer 统一接收 (data, key_prefix)。
    renderers: dict[str, Callable[[dict[str, Any], str], None]] = {
        "load": _render_load_tab,
        "split": _render_split_tab,
        "transform": _render_transform_tab,
        "embed": _render_embed_tab,
        "upsert": _render_upsert_tab,
    }
    available = [
        (name, renderers[name], stages[name]) for name in _MAIN_STAGES if name in stages
    ]

    # Step 2: 一个阶段都没有时给提示，不开空标签页。
    if not available:
        st.info("No stage details recorded for this trace.")
        return

    # Step 3: 动态生成标签页并逐个渲染。
    tabs = st.tabs([_STAGE_LABELS.get(name, _title(name)) for name, _, _ in available])
    for tab, (name, renderer, data) in zip(tabs, available):
        with tab:
            try:
                renderer(data, key_prefix)
            except Exception as exc:  # 单个阶段渲染失败不能拖垮整条 trace
                st.error(f"Failed to render **{_title(name)}** details: {exc}")


def _render_load_tab(data: dict[str, Any], key_prefix: str) -> None:
    """渲染 Load 阶段详情。

    Args:
        data: load 阶段 data dict。
        key_prefix: 跨 trace 唯一的 widget key 前缀。

    Returns:
        None。

    Raises:
        无。

    Note:
        显示 doc_id 前 16 位、文本长度、图片数，以及原文预览的只读滚动区。
    """
    columns = st.columns(3)
    with columns[0]:
        st.metric("Doc ID", str(data.get("doc_id") or "-")[:16])
    with columns[1]:
        st.metric("Text Length", f"{_safe_int(data.get('text_length')):,} chars")
    with columns[2]:
        st.metric("Images", f"{_safe_int(data.get('image_count')):,}")

    # Step 1: 预览文本缺失时用提示代替空文本区。
    preview = str(data.get("text_preview") or "")
    if preview:
        st.text_area(
            "Text preview",
            value=preview,
            height=_adaptive_height(preview, minimum=150, maximum=400),
            disabled=True,
            key=f"{key_prefix}_load_preview",
        )
    else:
        st.info("No text preview recorded in the load stage.")

    # Step 2: 如果有图片明细，顺手给一张小表。
    images = data.get("images")
    if isinstance(images, list) and images:
        st.caption("Images extracted")
        st.dataframe(
            [item for item in images if isinstance(item, dict)],
            width="stretch",
            hide_index=True,
        )


def _render_split_tab(data: dict[str, Any], key_prefix: str) -> None:
    """渲染 Split 阶段详情。

    Args:
        data: split 阶段 data dict。
        key_prefix: 跨 trace 唯一的 widget key 前缀。

    Returns:
        None。

    Raises:
        无。

    Note:
        先给块数与平均块长，再逐 chunk expander 展示全文，便于确认切分边界是否合理。
    """
    columns = st.columns(2)
    with columns[0]:
        st.metric("Chunk Count", f"{_safe_int(data.get('chunk_count')):,}")
    with columns[1]:
        st.metric("Avg Chunk Size", f"{_safe_float(data.get('avg_chunk_size')):.1f} chars")

    chunks = data.get("chunks")
    # Step 1: 无明细时说明 trace 可能是旧格式或切分失败。
    if not isinstance(chunks, list) or not chunks:
        st.info("No chunk details recorded in the split stage.")
        return

    # Step 2: 逐 chunk 折叠展示；标题给 id 前 20 位与字符数。
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            continue
        chunk_id = str(chunk.get("chunk_id") or f"chunk-{index}")
        text = str(chunk.get("text") or "")
        char_len = _safe_int(chunk.get("char_len")) or len(text)
        with st.expander(f"`{chunk_id[:20]}` · {char_len:,} chars", expanded=False):
            st.text_area(
                label=f"split-text-{index}",
                value=text,
                height=_adaptive_height(text, minimum=120, maximum=400),
                disabled=True,
                label_visibility="collapsed",
                key=f"{key_prefix}_split_text_{index}",
            )


def _render_transform_tab(data: dict[str, Any], key_prefix: str) -> None:
    """渲染 Transform 阶段详情（含 text_before/text_after 双列对比）。

    Args:
        data: transform 阶段 data dict。
        key_prefix: 跨 trace 唯一的 widget key 前缀。

    Returns:
        None。

    Raises:
        无。

    Note:
        双列 text_area 是规格 11.6 的核心视图：等宽等高的左右对比让"LLM 精修是否
        丢信息"一目了然；Enriched Metadata 三列展示 title/tags/summary。
    """
    columns = st.columns(3)
    with columns[0]:
        st.metric(
            "Refined (LLM/Rule)",
            f"{_safe_int(data.get('refined_by_llm'))}/{_safe_int(data.get('refined_by_rule'))}",
        )
    with columns[1]:
        st.metric(
            "Enriched (LLM/Rule)",
            f"{_safe_int(data.get('enriched_by_llm'))}/{_safe_int(data.get('enriched_by_rule'))}",
        )
    with columns[2]:
        st.metric("Captioned", f"{_safe_int(data.get('captioned_chunks')):,}")

    chunks = data.get("chunks")
    # Step 1: 无明细时直接提示。
    if not isinstance(chunks, list) or not chunks:
        st.info("No transform details recorded in this trace.")
        return

    # Step 2: 逐 chunk 展开前后对比。
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            continue
        chunk_id = str(chunk.get("chunk_id") or f"chunk-{index}")
        before = str(chunk.get("text_before") or "")
        after = str(chunk.get("text_after") or "")
        with st.expander(f"`{chunk_id[:16]}` · {len(after):,} chars after", expanded=False):
            # Step 3: refined_by / enriched_by 徽章（值缺失显示 none）。
            badge_cols = st.columns(2)
            with badge_cols[0]:
                st.markdown(f":blue-badge[refined_by: {chunk.get('refined_by') or 'none'}]")
            with badge_cols[1]:
                st.markdown(f":green-badge[enriched_by: {chunk.get('enriched_by') or 'none'}]")

            # Step 4: 双列等高对比——高度取两段文本的较大估算值，视觉上严格对齐。
            height = _adaptive_height(
                before if len(before) >= len(after) else after,
                minimum=120,
                maximum=400,
            )
            before_col, after_col = st.columns(2)
            with before_col:
                st.caption("**Before**")
                st.text_area(
                    label=f"before-{index}",
                    value=before,
                    height=height,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"{key_prefix}_transform_before_{index}",
                )
            with after_col:
                st.caption("**After**")
                st.text_area(
                    label=f"after-{index}",
                    value=after,
                    height=height,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"{key_prefix}_transform_after_{index}",
                )

            # Step 5: Enriched Metadata 三列（title / tags / summary）。
            st.caption("**Enriched Metadata**")
            meta_columns = st.columns(3)
            with meta_columns[0]:
                st.text(f"title: {chunk.get('title') or '-'}")
            with meta_columns[1]:
                tags = chunk.get("tags")
                st.text(f"tags: {tags if tags else '-'}")
            with meta_columns[2]:
                st.text(f"summary: {chunk.get('summary') or '-'}")


def _render_embed_tab(data: dict[str, Any], key_prefix: str) -> None:
    """渲染 Embed 阶段详情（Dense / Sparse 双标签）。

    Args:
        data: embed 阶段 data dict。
        key_prefix: 跨 trace 唯一的 widget key 前缀（本标签页暂无带 key 控件，保留接口一致）。

    Returns:
        None。

    Raises:
        无。

    Note:
        Dense 表用 ``char_len // 3`` 估算 token 数（规格 11.6 的既定口径）；
        Sparse 表给 doc_length / unique_terms，并可展开查看 Top Terms。
    """
    columns = st.columns(4)
    with columns[0]:
        st.metric("Dense Vectors", f"{_safe_int(data.get('dense_vector_count')):,}")
    with columns[1]:
        st.metric("Dimension", f"{_safe_int(data.get('dense_dimension')):,}")
    with columns[2]:
        st.metric("Sparse Docs", f"{_safe_int(data.get('sparse_doc_count')):,}")
    with columns[3]:
        st.metric("Method", str(data.get("method") or "-"))

    chunks = data.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        st.info("No embedding details recorded in this trace.")
        return

    dense_tab, sparse_tab = st.tabs(["🟦 Dense", "🟨 Sparse"])

    with dense_tab:
        # Step 1: Dense 表：字符数 / 估算 tokens / 维度。
        dense_rows = [
            {
                "chunk_id": str(chunk.get("chunk_id") or ""),
                "char_len": _safe_int(chunk.get("char_len")),
                "estimated_tokens": _safe_int(chunk.get("char_len")) // 3,
                "dense_dim": _safe_int(chunk.get("dense_dim")),
            }
            for chunk in chunks
            if isinstance(chunk, dict)
        ]
        st.dataframe(dense_rows, width="stretch", hide_index=True)

    with sparse_tab:
        # Step 2: Sparse 表：文档长度 / 唯一词数。
        sparse_rows = [
            {
                "chunk_id": str(chunk.get("chunk_id") or ""),
                "doc_length": _safe_int(chunk.get("doc_length")),
                "unique_terms": _safe_int(chunk.get("unique_terms")),
            }
            for chunk in chunks
            if isinstance(chunk, dict)
        ]
        st.dataframe(sparse_rows, width="stretch", hide_index=True)

        # Step 3: 逐 chunk 展开 Top Terms 明细（term/freq 两列）。
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                continue
            top_terms = chunk.get("top_terms")
            if not isinstance(top_terms, list) or not top_terms:
                continue
            chunk_id = str(chunk.get("chunk_id") or f"chunk-{index}")
            with st.expander(f"Top Terms · `{chunk_id[:20]}`", expanded=False):
                st.dataframe(
                    [term for term in top_terms if isinstance(term, dict)],
                    width="stretch",
                    hide_index=True,
                )


def _render_upsert_tab(data: dict[str, Any], key_prefix: str) -> None:
    """渲染 Upsert 阶段详情（三存储明细 + chunk→vector 映射）。

    Args:
        data: upsert 阶段 data dict。
        key_prefix: 跨 trace 唯一的 widget key 前缀（本标签页暂无带 key 控件，保留接口一致）。

    Returns:
        None。

    Raises:
        无。

    Note:
        三个存储详情用 expander 折叠；``chunk_mapping`` 是四存储一致性的关键证据，
        映射表直接铺开；旧格式只有 ``vector_ids`` 时兜底显示列表。
    """
    dense_raw = data.get("dense_store")
    sparse_raw = data.get("sparse_store")
    image_raw = data.get("image_store")
    dense_store: dict[str, Any] = dense_raw if isinstance(dense_raw, dict) else {}
    sparse_store: dict[str, Any] = sparse_raw if isinstance(sparse_raw, dict) else {}
    image_store: dict[str, Any] = image_raw if isinstance(image_raw, dict) else {}

    columns = st.columns(3)
    with columns[0]:
        st.metric("Vectors", f"{_safe_int(data.get('vector_count')):,}")
    with columns[1]:
        st.metric("Dense Store", f"{_safe_int(dense_store.get('count')):,}")
    with columns[2]:
        st.metric("Sparse Store", f"{_safe_int(sparse_store.get('count')):,}")

    # Step 1: Dense Store 详情。
    with st.expander("🟦 Dense Store", expanded=False):
        st.text(
            f"backend: {dense_store.get('backend') or '-'}\n"
            f"collection: {dense_store.get('collection') or '-'}\n"
            f"path: {dense_store.get('path') or '-'}\n"
            f"count: {dense_store.get('count') or 0}"
        )

    # Step 2: Sparse Store 详情。
    with st.expander("🟨 Sparse Store", expanded=False):
        st.text(
            f"backend: {sparse_store.get('backend') or '-'}\n"
            f"collection: {sparse_store.get('collection') or '-'}\n"
            f"path: {sparse_store.get('path') or '-'}\n"
            f"count: {sparse_store.get('count') or 0}"
        )

    # Step 3: Image Storage 详情 + 图片明细表。
    with st.expander("🖼️ Image Storage", expanded=False):
        st.text(
            f"backend: {image_store.get('backend') or '-'}\n"
            f"count: {image_store.get('count') or 0}"
        )
        images = image_store.get("images")
        if isinstance(images, list) and images:
            image_rows = [
                {
                    "image_id": str(image.get("image_id") or ""),
                    "page": image.get("page") or image.get("page_num") or "-",
                    "file": str(image.get("file") or image.get("file_path") or ""),
                    "doc_hash": str(image.get("doc_hash") or "")[:16],
                }
                for image in images
                if isinstance(image, dict)
            ]
            st.dataframe(image_rows, width="stretch", hide_index=True)

    # Step 4: Chunk → Vector 映射（四存储一致性的关键证据）。
    st.markdown("**Chunk → Vector Mapping**")
    mapping = data.get("chunk_mapping")
    if isinstance(mapping, list) and mapping:
        mapping_rows = [
            {
                "chunk_id": str(item.get("chunk_id") or ""),
                "vector_id": str(item.get("vector_id") or ""),
                "store": str(item.get("store") or ""),
                "collection": str(item.get("collection") or ""),
            }
            for item in mapping
            if isinstance(item, dict)
        ]
        st.dataframe(mapping_rows, width="stretch", hide_index=True)
    else:
        # Step 5: 旧格式兜底：只记录了 vector_ids 列表。
        vector_ids = data.get("vector_ids")
        if isinstance(vector_ids, list) and vector_ids:
            st.caption("Legacy trace format: `vector_ids` only")
            st.write(vector_ids)
        else:
            st.info("No chunk→vector mapping recorded.")


def _title(stage_name: str) -> str:
    """把阶段名转成首字母大写的人类可读标题。

    Args:
        stage_name: 下划线分隔的阶段名（如 ``dense_retrieval``）。

    Returns:
        空格分隔、单词首字母大写的标题（如 ``Dense Retrieval``）。

    Raises:
        无。

    Note:
        用于诊断与错误信息；空串返回 ``"Unknown"``。
    """
    # Step 1: 空值兜底，避免出现 " stage" 这种畸形文案。
    if not stage_name:
        return "Unknown"
    # Step 2: 下划线/连字符统一成空格后逐词首字母大写。
    return stage_name.replace("_", " ").replace("-", " ").title()


def _safe_int(value: Any) -> int:
    """把任意值安全转成 int。

    Args:
        value: 数字、数字字符串、None 或其它对象。

    Returns:
        整数值；无法转换时返回 0。

    Raises:
        无。

    Note:
        bool 是 int 子类，按 0/1 处理即可，无需特殊排除。
    """
    # Step 1: 先转 float 再转 int，兼容 "12.0" 这类字符串。
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _safe_float(value: Any) -> float:
    """把任意值安全转成 float。

    Args:
        value: 数字、数字字符串、None 或其它对象。

    Returns:
        浮点值；无法转换时返回 0.0。

    Raises:
        无。
    """
    # Step 1: 失败统一回退 0.0，保证指标与排序不会因坏字段中断。
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _format_ms(value: float) -> str:
    """把毫秒数格式化成便于阅读的字符串。

    Args:
        value: 毫秒数。

    Returns:
        ``"1234.56 ms"`` 形式；超过 1000ms 时同时给出秒数。

    Raises:
        无。

    Note:
        不做单位自动降级（如 "1.2 s" 单独显示），保留 ms 便于和其它 trace 对比。
    """
    # Step 1: 保留两位小数；非正数也照常显示，避免把 0 误标成 "—"。
    milliseconds = max(0.0, _safe_float(value))
    return f"{milliseconds:,.2f} ms"


def _adaptive_height(text: str, minimum: int, maximum: int) -> int:
    """按文本行数估算只读文本区高度。

    Args:
        text: 待展示正文。
        minimum: 最小高度（px）。
        maximum: 最大高度（px）。

    Returns:
        夹在 ``[minimum, maximum]`` 之间的整数高度。

    Raises:
        无。

    Note:
        与 Data Browser 的估算规则保持一致，避免同一份正文在两个页面高度跳变。
    """
    # Step 1: 空文本按 1 行处理，防止负高度。
    lines = max(1, len(text.splitlines())) if text else 1
    # Step 2: 每行约 22px + 40px 内边距，再夹紧上下限。
    return max(minimum, min(maximum, lines * 22 + 40))
