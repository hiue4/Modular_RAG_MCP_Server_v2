"""页面 5：查询追踪——两路检索对比、融合/重排瀑布、诊断与单条 Ragas 评估。

为什么存在这个模块
------------------
查询链路是 RAG 最需要被"看见"的部分：Dense 与 Sparse 各自召回了什么、RRF 融合是否正确、
Rerank 前后顺序如何变化、哪一步耗时异常。这些信息全部由 ``trace_type="query"`` 的 trace
记录（规格 6.3 的阶段契约）。本页把一条 trace 拆成五层视图：查询原文 → 五列指标 →
诊断 → 瀑布图 → 动态阶段标签页（Dense/Sparse/Fusion/Rerank 的 chunk 列表），最后提供
单条 trace 的 Ragas 评估入口（RAGAS 需要 Query + Context + Answer，日志只有前两者，
所以必须让用户手填 Answer，规格 11.7）。

它在流水线中的位置
------------------
    HybridSearch / CoreReranker ──TraceContext──> logs/traces.jsonl
                                                       │
                                                       └──TraceService──> pages/query_traces.py

设计原则：
- **动态渲染**：阶段标签页按 trace 实际存在的阶段生成；method/provider 直接读 trace，
  换组件无需改码（规格 11 总则）。
- **分数可视化**：chunk 列表按 score 分档（🟢 ≥0.8 / 🟡 ≥0.5 / 🔴 其余），一眼看出相关度。
- **评估可选**：Ragas 依赖外部 LLM/Embedding，失败只影响评估区，不影响 trace 浏览。

注意事项：
- 同一页面可能渲染多条 trace，所有 ``st.text_area`` / ``st.button`` 的 key 必须带 trace
  唯一前缀，否则 Streamlit 会抛 ``DuplicateWidgetID``。
- Ragas 评估会重新检索（而不是复用日志里的 final_results），因为评估的是"当前配置"
  的检索质量；检索失败时回退到 trace 里的 final_results。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import streamlit as st

from src.core.settings import Settings, load_settings
from src.observability.dashboard.services.trace_service import TraceService
from src.observability.logger import get_logger

logger = get_logger("modular-rag.dashboard.pages.query_traces")

# 五个主阶段与展示顺序（与规格 6.3 的 query 链路埋点表一致）。
_MAIN_STAGES: tuple[str, ...] = (
    "query_processing",
    "dense_retrieval",
    "sparse_retrieval",
    "fusion",
    "rerank",
)
_STAGE_LABELS: dict[str, str] = {
    "query_processing": "🔤 Query Processing",
    "dense_retrieval": "🟦 Dense Retrieval",
    "sparse_retrieval": "🟨 Sparse Retrieval",
    "fusion": "🟩 Fusion",
    "rerank": "🟪 Rerank",
}

# Ragas 页面固定评估三个指标（规格 11.7 的强制列表）。
_RAGAS_METRICS: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
)


def render() -> None:
    """渲染查询追踪页。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。trace 读取失败降级为 ``st.error``；空数据给 ``st.info``。

    Note:
        顶部关键词框同时过滤 metadata 与 stages 的任意字符串值（大小写不敏感）。
    """
    # Step 1: 页头。
    st.markdown("## 🔎 Query Traces")
    st.caption("Retrieval waterfall, dense/sparse comparison, rerank diff and per-trace Ragas evaluation.")

    # Step 2: 关键词过滤输入。
    keyword = st.text_input(
        "🔍 Filter by keyword",
        value="",
        key="query_trace_keyword",
        placeholder="Match query text, collection, chunk text or any stage field…",
    ).strip()

    # Step 3: 读取 query trace（TraceService 已倒序 + 坏行跳过）。
    try:
        traces = TraceService().list_traces(trace_type="query", limit=100)
    except Exception as exc:
        st.error(f"Failed to load query traces: {exc}")
        return

    # Step 4: 空数据引导用户先跑一次查询。
    if not traces:
        st.info(
            "No query trace found. Run `python scripts/query.py --query \"...\"` or call the "
            "`query_knowledge_hub` MCP tool to create one."
        )
        return

    # Step 5: 应用关键词过滤；空关键词表示不过滤。
    filtered = [trace for trace in traces if _matches_keyword(trace, keyword)]

    # Step 6: 渲染历史标题与计数。
    st.markdown("### 📋 Query History")
    st.caption(
        f"{len(filtered)} of {len(traces)} trace(s) match"
        + (f" keyword `{keyword}`" if keyword else " (newest first)")
        + "."
    )

    # Step 7: 过滤后为空给出明确提示，避免误以为文件没数据。
    if not filtered:
        st.warning("No query trace matches the current keyword. Try a shorter / different keyword.")
        return

    # Step 8: 逐条渲染；每一次 rerun 都会重建 expander，key 前缀保证控件唯一。
    for index, trace in enumerate(filtered):
        _render_trace(trace, trace_index=index)


def _matches_keyword(trace: dict[str, Any], keyword: str) -> bool:
    """判断 trace 是否包含关键词（大小写不敏感）。

    Args:
        trace: 单条 trace dict。
        keyword: 用户输入的关键词；空串表示匹配全部。

    Returns:
        True 表示命中或关键词为空。

    Raises:
        无。

    Note:
        直接把整条 trace 序列化成 JSON 再做子串匹配，覆盖 metadata 与 stages 的所有
        字段（包括嵌套的 chunk 文本），与规格 11.7 "字符串包含"的语义一致。
    """
    # Step 1: 空关键词不做过滤。
    if not keyword:
        return True
    # Step 2: default=str 兜底非 JSON 类型，避免序列化异常导致过滤崩溃。
    try:
        haystack = json.dumps(trace, ensure_ascii=False, default=str).lower()
    except (TypeError, ValueError):
        haystack = str(trace).lower()
    return keyword.lower() in haystack


def _render_trace(trace: dict[str, Any], trace_index: int) -> None:
    """渲染单条查询 trace。

    Args:
        trace: 单条 trace dict。
        trace_index: 页面内序号，用于生成跨 trace 唯一的 widget key。

    Returns:
        None。

    Raises:
        无。每个区块内部独立容错。

    Note:
        expander 标题形如 ``🔍 "查询前40字…" · 12.34 ms · 2026-…``。
    """
    metadata_raw = trace.get("metadata")
    metadata: dict[str, Any] = metadata_raw if isinstance(metadata_raw, dict) else {}
    query = str(metadata.get("query") or "(empty query)")
    total_ms = _safe_float(trace.get("total_elapsed_ms"))
    started_at = str(trace.get("started_at") or "-")
    title = f"🔍 \"{_truncate(query, 40)}\" · {_format_ms(total_ms)} · {started_at}"

    with st.expander(title, expanded=(trace_index == 0)):
        # Step 1: 查询原文与来源/参数。
        _render_query_summary(query, metadata)

        # Step 2: 建立阶段索引，后续所有区块复用。
        stages = _stage_map(trace)
        timings = _timings_map(trace)

        # Step 3: 五列核心指标。
        _render_metrics(stages, total_ms)

        # Step 4: 诊断提示。
        _render_diagnostics(stages)

        # Step 5: 横向耗时瀑布图 + 表格。
        _render_stage_timings(stages, timings)

        # Step 6: 动态阶段详情标签页（含 chunk 列表）。
        key_prefix = f"query_{trace.get('trace_id') or trace_index}"
        _render_stage_details(stages, key_prefix)

        # Step 7: 单条 trace 的 Ragas 评估区。
        _render_ragas_section(trace, query, metadata, trace_index)


def _render_query_summary(query: str, metadata: dict[str, Any]) -> None:
    """渲染查询原文与来源参数。

    Args:
        query: 查询文本。
        metadata: trace metadata。

    Returns:
        None。

    Raises:
        无。

    Note:
        来源 ``mcp`` 用 🤖 图标，其余（CLI / dashboard）用 📡（规格 11.7）。
    """
    query_col, meta_col = st.columns([3, 1])
    with query_col:
        st.markdown("#### 💬 Query")
        st.markdown(f"> {query}")
    with meta_col:
        source = str(metadata.get("source") or "unknown")
        source_icon = "🤖" if source == "mcp" else "📡"
        st.caption(
            f"**Source:** {source_icon} `{source}`  \n"
            f"**Top-K:** `{metadata.get('top_k', '-')}`  \n"
            f"**Collection:** `{metadata.get('collection') or '-'}`"
        )


def _render_metrics(stages: dict[str, dict[str, Any]], total_ms: float) -> None:
    """渲染五列核心指标。

    Args:
        stages: 阶段名到 data 的映射。
        total_ms: 整条 trace 总耗时（毫秒）。

    Returns:
        None。

    Raises:
        无。

    Note:
        Fusion 缺失时显示 dense + sparse 之和（规格 11.7 的回退口径）；
        Rerank 缺失时显示 ``"—"``（区分"没开"与"开了但 0 条"）。
    """
    dense_data = stages.get("dense_retrieval", {})
    sparse_data = stages.get("sparse_retrieval", {})
    fusion_data = stages.get("fusion", {})
    rerank_data = stages.get("rerank", {})

    dense_hits = _safe_int(dense_data.get("result_count"))
    sparse_hits = _safe_int(sparse_data.get("result_count"))

    columns = st.columns(5)
    with columns[0]:
        st.metric("Dense Hits", f"{dense_hits:,}")
    with columns[1]:
        st.metric("Sparse Hits", f"{sparse_hits:,}")
    with columns[2]:
        # Step 1: fusion 阶段不存在时用两路之和近似融合规模。
        fused_value = (
            _safe_int(fusion_data.get("result_count"))
            if "fusion" in stages
            else dense_hits + sparse_hits
        )
        st.metric("Fused", f"{fused_value:,}")
    with columns[3]:
        # Step 2: 无 rerank 阶段显示破折号，避免误读成 0。
        reranked_value = (
            f"{_safe_int(rerank_data.get('output_count')):,}"
            if "rerank" in stages
            else "—"
        )
        st.metric("After Rerank", reranked_value)
    with columns[4]:
        st.metric("Total Time", _format_ms(total_ms))


def _render_diagnostics(stages: dict[str, dict[str, Any]]) -> None:
    """渲染查询链路诊断提示。

    Args:
        stages: 阶段名到 data 的映射。

    Returns:
        None。

    Raises:
        无。

    Note:
        诊断优先级：阶段 error → 0 结果（附排查指引）→ fusion/rerank 缺失说明 →
        全 0 引导先摄取。全部正常时给 success。
    """
    st.markdown("#### 🩺 Diagnostics")
    issues_found = False

    # Step 1: 任一路检索报错——展示原始错误（HybridSearch 会记录 error + result_count=0）。
    for stage_name in ("dense_retrieval", "sparse_retrieval"):
        data = stages.get(stage_name, {})
        if data.get("error"):
            st.error(f"❌ **{_title(stage_name)}** failed: {data.get('error')}")
            issues_found = True

    dense_hits = _safe_int(stages.get("dense_retrieval", {}).get("result_count"))
    sparse_hits = _safe_int(stages.get("sparse_retrieval", {}).get("result_count"))
    fusion_hits = _safe_int(stages.get("fusion", {}).get("result_count"))
    rerank_hits = _safe_int(stages.get("rerank", {}).get("output_count"))

    # Step 2: 单路 0 结果——给出可操作的排查方向。
    if "dense_retrieval" in stages and dense_hits == 0:
        st.warning(
            "⚠️ Dense retrieval returned **0 results** — check that the collection has data "
            "and the embedding provider is reachable."
        )
        issues_found = True
    if "sparse_retrieval" in stages and sparse_hits == 0:
        st.warning(
            "⚠️ Sparse retrieval returned **0 results** — check that the BM25 index was built "
            "for this collection (`data/db/bm25/<collection>/`)."
        )
        issues_found = True

    # Step 3: fusion 缺失不是错误——只有两路都有结果时 HybridSearch 才会融合。
    if "fusion" not in stages:
        st.info(
            "ℹ️ No **fusion** stage recorded — RRF runs only when both dense and sparse "
            "retrieval return results."
        )

    # Step 4: rerank 缺失说明配置未启用，指出开关位置。
    if "rerank" not in stages:
        st.info(
            "ℹ️ No **rerank** stage recorded — enable `rerank.enabled: true` in "
            "`config/settings.yaml` to post-rank the fused list."
        )

    # Step 5: 全链路 0 命中——优先引导摄取数据。
    if dense_hits + sparse_hits + fusion_hits + rerank_hits == 0:
        st.warning(
            "⚠️ No result at any stage. Ingest documents first via **📥 Ingestion Manager** "
            "and verify the collection name."
        )
        issues_found = True

    # Step 6: 全部正常时明确告知，避免"没提示"被误解为没检查。
    if not issues_found:
        st.success("✅ No anomaly detected in this query trace.")


def _render_stage_timings(
    stages: dict[str, dict[str, Any]], timings: dict[str, float]
) -> None:
    """渲染五主阶段横向瀑布图与精确耗时表。

    Args:
        stages: 阶段名到 data 的映射（判断阶段是否存在）。
        timings: 阶段名到耗时（毫秒）的映射。

    Returns:
        None。

    Raises:
        无。图表构造失败时退化为表格。

    Note:
        横向 ``st.bar_chart(horizontal=True)`` 是规格 11.7 的明确要求。
    """
    st.markdown("#### ⏱️ Stage Timings")

    # Step 1: 按固定顺序收集存在的阶段。
    rows = [
        {"stage": name, "elapsed_ms": round(timings.get(name, 0.0), 2)}
        for name in _MAIN_STAGES
        if name in stages
    ]
    if not rows:
        st.info("No main query stage recorded in this trace.")
        return

    # Step 2: 横向条形图——Dense/Sparse 并发阶段并排展示更直观。
    try:
        import pandas as pd

        frame = pd.DataFrame(rows)
        st.bar_chart(frame, x="stage", y="elapsed_ms", horizontal=True, height=220)
    except Exception as exc:  # pragma: no cover - 依赖 Streamlit/pandas 版本
        logger.debug("Failed to render query stage bar chart: %s", exc)

    # Step 3: 精确耗时表。
    st.dataframe(rows, width="stretch", hide_index=True)


def _render_stage_details(stages: dict[str, dict[str, Any]], key_prefix: str) -> None:
    """按存在的阶段动态生成 Stage Details 标签页。

    Args:
        stages: 阶段名到 data 的映射。
        key_prefix: 跨 trace 唯一的 widget key 前缀。

    Returns:
        None。

    Raises:
        无。

    Note:
        标签顺序固定为 Query Processing → Dense → Sparse → Fusion → Rerank。
    """
    st.markdown("#### 🔍 Stage Details")

    # Step 1: 渲染器表；统一签名 (data, key_prefix, stage_key)。
    renderers: dict[str, Callable[[dict[str, Any], str, str], None]] = {
        "query_processing": _render_query_processing_tab,
        "dense_retrieval": _render_retrieval_tab,
        "sparse_retrieval": _render_retrieval_tab,
        "fusion": _render_fusion_tab,
        "rerank": _render_rerank_tab,
    }
    available = [
        (name, renderers[name], stages[name]) for name in _MAIN_STAGES if name in stages
    ]

    # Step 2: 无阶段时不开空标签页。
    if not available:
        st.info("No stage details recorded for this trace.")
        return

    # Step 3: 动态 tabs；单阶段渲染失败只报该 tab 的错。
    tabs = st.tabs([_STAGE_LABELS.get(name, _title(name)) for name, _, _ in available])
    for tab, (name, renderer, data) in zip(tabs, available):
        with tab:
            try:
                renderer(data, key_prefix, name)
            except Exception as exc:
                st.error(f"Failed to render **{_title(name)}** details: {exc}")


def _render_query_processing_tab(
    data: dict[str, Any], key_prefix: str, stage_name: str
) -> None:
    """渲染 Query Processing 阶段详情。

    Args:
        data: query_processing 阶段 data。
        key_prefix: widget key 前缀（本页暂无带 key 控件）。
        stage_name: 阶段名（保持渲染器签名一致）。

    Returns:
        None。

    Raises:
        无。

    Note:
        展示原查询、处理方法、关键词（``·`` 拼接，规格 11.7）。
    """
    columns = st.columns(3)
    with columns[0]:
        st.text_input(
            "Original query",
            value=str(data.get("original_query") or ""),
            disabled=True,
            key=f"{key_prefix}_original_query",
        )
    with columns[1]:
        st.metric("Method", str(data.get("method") or "-"))
    with columns[2]:
        keywords = data.get("keywords")
        keyword_text = " · ".join(str(item) for item in keywords) if isinstance(keywords, list) else str(keywords or "-")
        st.text_area(
            "Keywords",
            value=keyword_text,
            height=100,
            disabled=True,
            key=f"{key_prefix}_keywords",
        )


def _render_retrieval_tab(data: dict[str, Any], key_prefix: str, stage_name: str) -> None:
    """渲染 Dense / Sparse 检索阶段详情。

    Args:
        data: 检索阶段 data。
        key_prefix: widget key 前缀。
        stage_name: ``dense_retrieval`` 或 ``sparse_retrieval``，决定标题与 provider 口径。

    Returns:
        None。

    Raises:
        无。

    Note:
        Dense 显示 provider；Sparse 显示 keyword_count（规格 6.3 的字段差异）。
    """
    columns = st.columns(4)
    with columns[0]:
        st.metric("Method", str(data.get("method") or "-"))
    with columns[1]:
        if stage_name == "dense_retrieval":
            st.metric("Provider", str(data.get("provider") or "unknown"))
        else:
            st.metric("Keywords", f"{_safe_int(data.get('keyword_count')):,}")
    with columns[2]:
        st.metric("Top-K", f"{_safe_int(data.get('top_k')):,}")
    with columns[3]:
        st.metric("Results", f"{_safe_int(data.get('result_count')):,}")

    # Step 1: 错误优先展示。
    if data.get("error"):
        st.error(f"Stage error: {data.get('error')}")

    # Step 2: chunk 列表（分档着色）。
    chunks = data.get("chunks")
    _render_chunk_list(chunks if isinstance(chunks, list) else [], f"{key_prefix}_{stage_name}")


def _render_fusion_tab(data: dict[str, Any], key_prefix: str, stage_name: str) -> None:
    """渲染 Fusion 阶段详情。

    Args:
        data: fusion 阶段 data。
        key_prefix: widget key 前缀。
        stage_name: 阶段名（保持渲染器签名一致）。

    Returns:
        None。

    Raises:
        无。

    Note:
        规格要求 method / input_lists / result_count；若 trace 带 chunks 也一并展示，
        方便对照融合后的顺序。
    """
    columns = st.columns(3)
    with columns[0]:
        st.metric("Method", str(data.get("method") or "-"))
    with columns[1]:
        st.metric("Input Lists", f"{_safe_int(data.get('input_lists')):,}")
    with columns[2]:
        st.metric("Results", f"{_safe_int(data.get('result_count')):,}")

    chunks = data.get("chunks")
    if isinstance(chunks, list) and chunks:
        _render_chunk_list(chunks, f"{key_prefix}_fusion")


def _render_rerank_tab(data: dict[str, Any], key_prefix: str, stage_name: str) -> None:
    """渲染 Rerank 阶段详情。

    Args:
        data: rerank 阶段 data。
        key_prefix: widget key 前缀。
        stage_name: 阶段名（保持渲染器签名一致）。

    Returns:
        None。

    Raises:
        无。

    Note:
        展示 method/provider/input/output 与重排后的 chunk 列表；重排后的 metadata
        可能带 ``original_score`` / ``rerank_score``，chunk 卡片里用 caption 透出。
    """
    columns = st.columns(4)
    with columns[0]:
        st.metric("Method", str(data.get("method") or "-"))
    with columns[1]:
        st.metric("Provider", str(data.get("provider") or "-"))
    with columns[2]:
        st.metric("Input", f"{_safe_int(data.get('input_count')):,}")
    with columns[3]:
        st.metric("Output", f"{_safe_int(data.get('output_count')):,}")

    chunks = data.get("chunks")
    _render_chunk_list(chunks if isinstance(chunks, list) else [], f"{key_prefix}_rerank")


def _render_chunk_list(chunks: list[Any], key_prefix: str) -> None:
    """渲染一组检索结果（核心组件，规格 11.7）。

    Args:
        chunks: chunk dict 列表，元素形如 ``{"chunk_id","score","text","source","title"}``。
        key_prefix: widget key 前缀（同页多条 trace / 多个阶段不能重复）。

    Returns:
        None。

    Raises:
        无。非 dict 元素被跳过。

    Note:
        头部按 score 分档：``≥0.8`` 🟢、``≥0.5`` 🟡、其余 🔴；正文用只读 text_area，
        高度按文本行数在 80–400px 之间自适应。
    """
    # Step 1: 空列表直接提示，不渲染空容器。
    if not chunks:
        st.info("No chunk recorded for this stage.")
        return

    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            continue
        score = _safe_float(chunk.get("score"))
        icon = "🟢" if score >= 0.8 else ("🟡" if score >= 0.5 else "🔴")
        text = str(chunk.get("text") or "")
        chunk_id = str(chunk.get("chunk_id") or f"chunk-{index}")
        source = str(chunk.get("source") or "-")
        title = str(chunk.get("title") or "").strip() or text[:60].strip() or "(untitled)"

        # Step 2: 头部同时给名次、分数与标题；分数保留四位小数便于横向对比。
        label = f"{icon} #{index + 1} — Score: {score:.4f} · {_truncate(title, 60)}"
        with st.expander(label, expanded=(index == 0)):
            st.caption(f"`{chunk_id}` · source: `{source}`")

            # Step 3: 重排阶段可能带 original_score / rerank_score，用 caption 透出。
            rerank_details = _rerank_details(chunk)
            if rerank_details:
                st.caption(rerank_details)

            # Step 4: 只读正文区（80–400px）。
            st.text_area(
                label=f"chunk-{key_prefix}-{index}",
                value=text,
                height=_adaptive_height(text, minimum=80, maximum=400),
                disabled=True,
                label_visibility="collapsed",
                key=f"{key_prefix}_chunk_text_{index}",
            )


def _rerank_details(chunk: dict[str, Any]) -> str:
    """提取重排阶段附加的分数信息。

    Args:
        chunk: 单个 chunk dict；Rerank 阶段可能在 metadata 中带 original_score 等字段。

    Returns:
        形如 ``"original=0.1234 · rerank=0.9876"`` 的字符串；没有相关信息时返回空串。

    Raises:
        无。

    Note:
        字段可能在顶层或 ``metadata`` 内（上游 Rerank 把新分数追加进 metadata），
        两种位置都查一遍。
    """
    metadata_raw = chunk.get("metadata")
    metadata: dict[str, Any] = metadata_raw if isinstance(metadata_raw, dict) else {}
    # Step 1: 先在顶层找，再在 metadata 里找。
    original = chunk.get("original_score", metadata.get("original_score"))
    reranked = chunk.get("rerank_score", metadata.get("rerank_score"))
    parts: list[str] = []
    if original is not None:
        parts.append(f"original: {_safe_float(original):.4f}")
    if reranked is not None:
        parts.append(f"rerank: {_safe_float(reranked):.4f}")
    # Step 2: 用 " · " 拼接；都没有则返回空串由调用方跳过。
    return " · ".join(parts)


def _render_ragas_section(
    trace: dict[str, Any], query: str, metadata: dict[str, Any], trace_index: int
) -> None:
    """渲染单条 trace 的 Ragas 评估区。

    Args:
        trace: 单条 trace dict。
        query: 查询文本。
        metadata: trace metadata（取 collection / top_k / final_results）。
        trace_index: 页面内序号，用于唯一 key。

    Returns:
        None。

    Raises:
        无。评估失败展示 ``st.error``，缓存的错误也会回显。

    Note:
        RAGAS 需要 Query + Context + **Answer** 三要素，而 trace 只有前两者，所以必须
        让用户手填 Answer（规格 11.7 的说明文字）。
    """
    trace_key = str(trace.get("trace_id") or trace_index)
    cache_key = f"ragas_eval_result_{trace_key}"
    answer_key = f"ragas_eval_answer_{trace_key}"

    st.markdown("#### 📏 Ragas Evaluation")
    st.caption(
        "RAGAS needs **Query + Context + Answer**. The trace stores the first two, so fill in "
        "the answer below before evaluating (judge metrics like faithfulness need it)."
    )

    # Step 1: 回答输入（不填时按钮禁用 + warning）。
    answer = st.text_area(
        "Answer for RAGAS",
        value="",
        height=140,
        key=answer_key,
        placeholder="Type the answer that should be scored against the retrieved context…",
    ).strip()
    if not answer:
        st.warning("Fill in an answer to enable RAGAS evaluation.")

    # Step 2: 点击评估——同步执行，结果写入 session_state 以便 rerun 后仍可见。
    clicked = st.button(
        "📏 Ragas Evaluate",
        type="primary",
        disabled=not bool(answer),
        key=f"ragas_eval_button_{trace_key}",
    )
    if clicked:
        try:
            with st.spinner("Running RAGAS (this may call the LLM several times)…"):
                metrics = _evaluate_single_trace(trace, query, metadata, answer)
            st.session_state[cache_key] = {"metrics": metrics, "error": None}
        except Exception as exc:
            logger.exception("RAGAS evaluation failed")
            st.session_state[cache_key] = {"metrics": {}, "error": str(exc)}

    # Step 3: 回显缓存结果（成功或错误）。
    cached = st.session_state.get(cache_key)
    if isinstance(cached, dict):
        if cached.get("error"):
            st.error(f"RAGAS evaluation failed: {cached['error']}")
        elif cached.get("metrics"):
            _display_eval_metrics(cached["metrics"])


def _evaluate_single_trace(
    trace: dict[str, Any],
    query: str,
    metadata: dict[str, Any],
    answer: str,
) -> dict[str, float]:
    """对单条 trace 执行 Ragas 评估。

    Args:
        trace: 单条 trace dict（取 trace_id 与阶段结果）。
        query: 查询文本。
        metadata: trace metadata（collection / top_k / final_results）。
        answer: 用户填写的回答。

    Returns:
        ``{metric_name: score}`` 指标字典。

    Raises:
        ValueError: 查询为空、检索/日志都没有上下文，或评估器返回空结果时。
        Exception: EvaluatorFactory / 评估器 / 检索链路的异常向上抛出，由页面展示。

    Note:
        按规格用 ``dataclasses.replace`` 强制 evaluation 段为
        ``provider="ragas"`` + 三个固定指标，再交给 EvaluatorFactory 构造。
    """
    # Step 1: 延迟导入——评估依赖可能是可选安装，页面 import 阶段不加载。
    from dataclasses import replace

    from src.core.settings import EvaluationSettings
    from src.libs.evaluator.evaluator_factory import EvaluatorFactory

    if not query:
        raise ValueError("Trace has no query text to evaluate.")

    # Step 2: 读配置并强制覆盖评估段（冻结 dataclass 用 replace）。
    settings = load_settings()
    evaluation = EvaluationSettings(enabled=True, provider="ragas", metrics=list(_RAGAS_METRICS))
    settings = replace(settings, evaluation=evaluation)

    # Step 3: 构造 Ragas 评估器（缺依赖/缺 Key 会在这里抛出可操作错误）。
    evaluator = EvaluatorFactory.create(settings)

    # Step 4: 重建 HybridSearch + Rerank 重跑检索；失败则回退 trace 的 final_results。
    collection = str(metadata.get("collection") or settings.vector_store.collection_name)
    top_k = _safe_int(metadata.get("top_k")) or settings.retrieval.fusion_top_k
    chunks: list[Any] = []
    try:
        chunks = _retrieve_chunks(settings, query, collection, top_k)
    except Exception as exc:
        logger.warning("Re-retrieval for RAGAS failed, falling back to trace results: %s", exc)

    if not chunks:
        chunks = _fallback_chunks(metadata)
    if not chunks:
        raise ValueError(
            "No context available: retrieval returned nothing and the trace has no final_results."
        )

    # Step 5: 调用评估器；Ragas 契约是 (query, chunks, generated_answer)。
    metrics = evaluator.evaluate(query, chunks, answer)
    if not metrics:
        raise ValueError("Evaluator returned no metric.")
    return {str(name): float(value) for name, value in dict(metrics).items()}


def _retrieve_chunks(
    settings: Settings, query: str, collection: str, top_k: int
) -> list[Any]:
    """重建检索链并返回当前配置下的 top-k chunk。

    Args:
        settings: 已覆盖 evaluation 段的 Settings（向量库 collection 也会被覆盖）。
        query: 查询文本。
        collection: 目标 collection。
        top_k: 目标返回条数。

    Returns:
        RetrievalResult 对象列表或 rerank 后的 dict 列表；无结果时返回 ``[]``。

    Raises:
        Exception: HybridSearch / Reranker 构造或检索失败时向上抛出，由调用方回退。

    Note:
        collection 通过替换 ``settings.vector_store.collection_name`` 传入（工厂只读
        settings）；开启 rerank 时先取 ``top_k * 2`` 候选再精排到 ``top_k``。
    """
    from dataclasses import replace

    from src.core.query_engine.hybrid_search import create_hybrid_search
    from src.core.query_engine.reranker import create_core_reranker

    # Step 1: 覆盖 collection，保证评估的是用户当前查看的集合。
    settings = replace(
        settings,
        vector_store=replace(settings.vector_store, collection_name=collection),
    )

    # Step 2: 构造混合检索并执行；rerank 开启时多取候选供精排。
    hybrid_search = create_hybrid_search(settings)
    reranker = create_core_reranker(settings)
    rerank_enabled = bool(reranker is not None and getattr(reranker, "is_enabled", False))
    fetch_k = top_k * 2 if rerank_enabled else top_k
    # search 默认返回裸 list；某些实现返回 HybridSearchResult，这里统一成 list。
    search_output = hybrid_search.search(query, top_k=fetch_k)
    if isinstance(search_output, list):
        results = list(search_output)
    else:
        results = list(getattr(search_output, "results", []) or [])

    # Step 3: 可选精排；CoreReranker 的契约是 ``rerank(query, results, top_k)``，
    #         返回 ``RerankResult``（results 字段才是新顺序）。失败时保留融合结果。
    if rerank_enabled and results:
        try:
            rerank_result = reranker.rerank(query=query, results=results, top_k=top_k)
            reranked = getattr(rerank_result, "results", None)
            if reranked:
                results = list(reranked)[:top_k]
        except Exception as exc:
            logger.warning("Rerank during RAGAS re-retrieval failed: %s", exc)

    # Step 4: 无论是否精排都截断到 top_k。
    return results[:top_k]


def _fallback_chunks(metadata: dict[str, Any]) -> list[Any]:
    """把 trace metadata 中的 ``final_results`` 转成评估可用的 chunk 列表。

    Args:
        metadata: trace metadata。

    Returns:
        chunk dict 列表；字段缺失或形态不对时返回 ``[]``。

    Raises:
        无。

    Note:
        RagasEvaluator 的 ``_extract_texts`` 支持 dict(text=...) 形态，因此这里保持
        ``final_results`` 原始结构即可。
    """
    final_results = metadata.get("final_results")
    # Step 1: 只接受列表；其它形态视为没有兜底数据。
    if not isinstance(final_results, list):
        return []
    # Step 2: 过滤掉非 dict 元素，避免评估器内部崩溃。
    return [item for item in final_results if isinstance(item, dict)]


def _display_eval_metrics(metrics: dict[str, float]) -> None:
    """用 4 列 metric 展示评估结果。

    Args:
        metrics: ``{metric_name: score}`` 指标字典。

    Returns:
        None。

    Raises:
        无。非数值指标显示 ``"—"``。

    Note:
        前三列固定为 RAGAS 三指标，第四列显示检索上下文条数（trace 侧无 chunk 计数，
        这里用指标字典里的 ``context_count``，缺省显示 ``—``）。
    """
    columns = st.columns(4)
    labels = {
        "faithfulness": "Faithfulness",
        "answer_relevancy": "Answer Relevancy",
        "context_precision": "Context Precision",
    }
    # Step 1: 前三个固定指标逐列展示（值 .4f）。
    for column, name in zip(columns[:3], labels):
        value = metrics.get(name)
        with column:
            st.metric(labels[name], f"{value:.4f}" if isinstance(value, (int, float)) else "—")
    # Step 2: 第四列展示上下文条数或其它自定义指标。
    with columns[3]:
        context_count = metrics.get("context_count")
        if isinstance(context_count, (int, float)):
            st.metric("Contexts", f"{int(context_count)}")
        else:
            st.metric("Contexts", "—")


def _stage_map(trace: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """把 trace 的 stages 折叠成 ``{stage_name: data}``（后者覆盖前者）。

    Args:
        trace: 单条 trace dict。

    Returns:
        阶段名到 data dict 的映射；data 非 dict 的阶段被忽略。

    Raises:
        无。
    """
    result: dict[str, dict[str, Any]] = {}
    stages = trace.get("stages")
    if not isinstance(stages, list):
        return result
    # Step 1: 顺序遍历，后出现的覆盖先出现的（last-write-wins）。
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
    """
    timings: dict[str, float] = {}
    stages = trace.get("stages")
    if not isinstance(stages, list):
        return timings
    # Step 1: 多批次/重试的同阶段累加，瀑布图展示总开销。
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        name = str(stage.get("stage") or "")
        if not name:
            continue
        timings[name] = timings.get(name, 0.0) + _safe_float(stage.get("elapsed_ms"))
    return {name: round(value, 2) for name, value in timings.items()}


def _truncate(text: str, limit: int) -> str:
    """截断字符串并追加省略号。

    Args:
        text: 原始字符串。
        limit: 最大保留字符数。

    Returns:
        长度不超过 ``limit + 1`` 的字符串；超长时以 ``…`` 结尾。

    Raises:
        无。
    """
    # Step 1: 未超长原样返回；超长保留前 limit 个字符。
    clean = " ".join(str(text).split())
    return clean if len(clean) <= limit else f"{clean[:limit]}…"


def _title(stage_name: str) -> str:
    """把阶段名转成人类可读标题。

    Args:
        stage_name: 下划线分隔的阶段名。

    Returns:
        首字母大写的标题；空串返回 ``"Unknown"``。

    Raises:
        无。
    """
    # Step 1: 空值兜底。
    if not stage_name:
        return "Unknown"
    # Step 2: 下划线/连字符转空格后逐词大写。
    return stage_name.replace("_", " ").replace("-", " ").title()


def _safe_int(value: Any) -> int:
    """把任意值安全转成 int。

    Args:
        value: 数字、数字字符串、None 或其它对象。

    Returns:
        整数值；无法转换时返回 0。

    Raises:
        无。
    """
    # Step 1: 先转 float 再转 int，兼容 "12.0"。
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
    # Step 1: 失败统一回退 0.0。
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _format_ms(value: float) -> str:
    """把毫秒数格式化成可读字符串。

    Args:
        value: 毫秒数。

    Returns:
        ``"12.34 ms"`` 形式。

    Raises:
        无。
    """
    # Step 1: 保留两位小数并加千分位。
    return f"{max(0.0, _safe_float(value)):,.2f} ms"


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
    """
    # Step 1: 空文本按 1 行处理。
    lines = max(1, len(text.splitlines())) if text else 1
    # Step 2: 每行约 22px + 内边距，再夹紧上下限。
    return max(minimum, min(maximum, lines * 22 + 40))
