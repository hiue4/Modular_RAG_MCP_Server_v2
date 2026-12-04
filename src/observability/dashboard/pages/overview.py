"""页面 1：系统总览——组件卡片、集合统计、trace 统计。

为什么存在这个模块
------------------
Dashboard 打开后的第一屏应该在三秒内回答三个问题：**配置了什么**（LLM/Embedding/
VectorStore/…谁在干活）、**库里有什么**（每个 collection 多少 chunk）、**系统跑过吗**
（trace 总数）。本页只读配置、Chroma 计数与 traces.jsonl 行数，不触发任何写操作。

它在流水线中的位置
------------------
    ConfigService ──┐
    ChromaDB ───────┼──> pages/overview.py ──> Streamlit
    TraceService ───┘

设计原则：
- **首屏容错**：任何一段取数失败只影响该区块，其余区块继续渲染。
- **空数据可引导**：集合为空时提示去 Ingestion Manager 摄取，而不是展示一片空白。
- **配置失败即止**：组件卡片是"系统是什么"的根本信息，配置读不出来时终止本页并报错。

注意事项：
- 本页不复用 DataService：集合统计只需要 Chroma 的 ``count()``，不必为看一行数字
  组装 BM25 / ImageStorage / SQLite 四件套。
- trace 统计用 TraceService 解析后的条数（坏行已跳过），比裸数行数更能反映真实数据量。
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.observability.dashboard.services.config_service import (
    ComponentInfo,
    ConfigService,
)
from src.observability.dashboard.services.trace_service import TraceService
from src.observability.logger import get_logger

logger = get_logger("modular-rag.dashboard.pages.overview")

# 组件名 → 图标：只在展示层维护，服务层保持纯数据。
_COMPONENT_ICONS: dict[str, str] = {
    "LLM": "🤖",
    "Embedding": "🧬",
    "Vector Store": "🗄️",
    "Retrieval": "🔍",
    "Reranker": "🎯",
    "Vision LLM": "🖼️",
    "Ingestion": "📥",
}


def render() -> None:
    """渲染系统总览页。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。配置加载失败时 ``st.error`` + ``st.stop()``，其余区块内部降级。

    Note:
        三段式布局：组件卡片（3 列网格）→ 集合统计（4 列 metric）→ trace 统计。
    """
    # Step 1: 页面标题——与 app.py 的导航标题保持一致的口吻。
    st.markdown("## 📊 System Overview")
    st.caption("Read-only view of the current configuration, vector store and trace log.")

    # Step 2: 组件卡片是首屏核心；配置失败无法继续，直接终止本页。
    try:
        cards = ConfigService().get_component_cards()
    except Exception as exc:  # 配置缺失/字段非法都收敛到这里
        st.error(f"Failed to load configuration: {exc}")
        st.stop()
        return

    # Step 3: 按 3 列网格渲染卡片（规格 11.3 的列数要求）。
    _render_component_cards(cards)

    # Step 4: 集合统计与 trace 统计互不依赖，分别容错。
    st.divider()
    _render_collection_statistics()
    st.divider()
    _render_trace_statistics()


def _render_component_cards(cards: list[ComponentInfo]) -> None:
    """按 3 列网格渲染组件卡片。

    Args:
        cards: :class:`ConfigService` 生成的卡片列表；可为空。

    Returns:
        None。

    Raises:
        无。

    Note:
        每行固定 3 列；最后一行不足 3 张时留空，保持网格对齐。
    """
    st.markdown("### 🧩 Components")
    # Step 1: 空列表给提示，避免用户以为页面坏了。
    if not cards:
        st.info("No component configuration found.")
        return

    # Step 2: 每 3 张卡片一组，逐组开一行 columns。
    for start in range(0, len(cards), 3):
        columns = st.columns(3)
        for offset, card in enumerate(cards[start : start + 3]):
            with columns[offset]:
                _render_single_card(card)


def _render_single_card(card: ComponentInfo) -> None:
    """渲染单张组件卡片。

    Args:
        card: 组件信息（name/provider/model/extra）。

    Returns:
        None。

    Raises:
        无。

    Note:
        Provider/Model 用 caption 展示；extra 逐键 ``st.text`` 放进 Details 折叠区，
        满足规格 11.3 "expander Details 逐键 text"。
    """
    # Step 1: 用带边框容器把图标、标题、caption 圈成一张卡片。
    with st.container(border=True):
        icon = _COMPONENT_ICONS.get(card.name, "🔧")
        st.markdown(f"### {icon} {card.name}")
        st.caption(f"Provider: `{card.provider}` · Model: `{card.model}`")

        # Step 2: 附加参数放进折叠区；没有 extra 时给一行占位说明。
        with st.expander("Details", expanded=False):
            if not card.extra:
                st.caption("No additional details.")
            for key, value in card.extra.items():
                # Step 3: 统一转字符串，避免 str/list 在 st.text 里类型不一致。
                st.text(f"{key}: {value}")


def _safe_collection_stats() -> dict[str, int]:
    """枚举 Chroma 中的 collection 并统计各自 chunk 数。

    Args:
        无。

    Returns:
        ``{collection_name: count}``；任何异常（目录不可读、Chroma 未安装等）
        返回空 dict，由调用方降级为 warning。

    Raises:
        无。异常全部在内部记录 debug 日志并吞掉。

    Note:
        直接用 ``PersistentClient`` 而不是 DataService，避免为了计数打开四存储。
    """
    try:
        # Step 1: 委托 DataService——它使用与 ChromaStore 完全一致的客户端 settings，
        #         避免同进程多个 Chroma client 因配置不同而互斥报错。
        from src.observability.dashboard.services.data_service import DataService

        return DataService().get_collection_chunk_counts()
    except Exception as exc:
        logger.debug("Failed to enumerate collection statistics: %s", exc)
        return {}


def _render_collection_statistics() -> None:
    """渲染 Collection Statistics 区块（4 列 metric）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。取数失败降级为 warning。

    Note:
        每行最多 4 个 collection；``count == 0`` 时在 metric 上标 ``"⚠️ Empty"``。
    """
    st.markdown("### 📁 Collection Statistics")

    # Step 1: 取数失败或没有任何集合 → 引导用户去摄取页。
    stats = _safe_collection_stats()
    if not stats:
        st.warning("No collection statistics available. Go to **📥 Ingestion Manager** to ingest a document first.")
        return

    # Step 2: 名称列表按 4 个一组切行，逐行渲染 metric。
    names = list(stats.keys())
    for start in range(0, len(names), 4):
        columns = st.columns(4)
        for offset, name in enumerate(names[start : start + 4]):
            count = stats.get(name, 0)
            with columns[offset]:
                # Step 3: 空集合给出显式标记，避免 0 被误读成"没加载"。
                st.metric(
                    label=name,
                    value=f"{count:,}",
                    delta="⚠️ Empty" if count == 0 else None,
                    delta_color="inverse",
                )

    # Step 4: 底部汇总一行，方便快速判断总体规模。
    total_chunks = sum(stats.values())
    empty_count = sum(1 for value in stats.values() if value == 0)
    st.caption(
        f"{len(stats)} collection(s) · {total_chunks:,} chunks total · {empty_count} empty"
    )


def _render_trace_statistics() -> None:
    """渲染 Trace Statistics 区块（trace 总数与类型分布）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。读取失败降级为 warning。

    Note:
        规格要求无文件/空文件时 info 引导"先跑一次 query 或 ingestion"。
    """
    st.markdown("### 📈 Trace Statistics")

    # Step 1: 读全量 trace（坏行由 TraceService 跳过），失败按空处理。
    try:
        traces: list[dict[str, Any]] = TraceService().list_traces(limit=None)
    except Exception as exc:
        logger.debug("Failed to load traces for overview: %s", exc)
        traces = []

    total = len(traces)
    # Step 2: 空 trace 文件是首次运行时的正常状态，给引导而不是错误。
    if total == 0:
        st.info(
            "No traces recorded yet. Run a query (`scripts/query.py`) or an ingestion "
            "to populate `logs/traces.jsonl`."
        )
        return

    # Step 3: 总数 + 按类型拆分，三列展示。
    query_count = sum(1 for item in traces if item.get("trace_type") == "query")
    ingestion_count = sum(1 for item in traces if item.get("trace_type") == "ingestion")
    columns = st.columns(3)
    with columns[0]:
        st.metric("Total traces", f"{total:,}")
    with columns[1]:
        st.metric("Query traces", f"{query_count:,}")
    with columns[2]:
        st.metric("Ingestion traces", f"{ingestion_count:,}")
