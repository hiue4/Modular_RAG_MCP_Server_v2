"""页面 2：数据浏览器——集合切换、文档展开、chunk 正文与图片预览、危险区清零。

为什么存在这个模块
------------------
摄取之后最常被问的两个问题是"库里到底有什么"和"这条 chunk 的原文长什么样"。
本页把 Chroma、ImageStorage、FileIntegrity 的数据以文档为粒度拼在一起：每个文档一个
expander，内含 chunk 卡片（只读、可滚动）与图片缩略图。页面最后提供 Danger Zone，
用于演示/测试前一键清空全部派生数据（带二次确认，规格 11.4）。

它在流水线中的位置
------------------
    DataService ──> DocumentManager ──> Chroma / BM25 / ImageStorage / Integrity
                └──> pages/data_browser.py ──> Streamlit

设计原则：
- **只读浏览**：除 Danger Zone 与删除文档外不做任何写操作。
- **异常安全**：每个区块独立 try/except；一个坏 collection 不能让整页白屏。
- **空数据引导**：无文档时提示去 Ingestion Manager，而不是展示空表格。

注意事项：
- 图片文件可能已被手工删除，``st.image`` 前必须 ``Path.exists()`` 判断，否则页面报错。
- chunk 数量可能很大，页面全量渲染；这是演示型 Dashboard 的既定点（不做虚拟滚动）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from src.core.settings import resolve_path
from src.observability.dashboard.services.data_service import DataService
from src.observability.logger import get_logger

logger = get_logger("modular-rag.dashboard.pages.data_browser")

# 危险区二次确认与结果回显的 session_state 键（避免多页面互相覆盖）。
_CONFIRM_KEY = "data_browser_confirm_reset"
_SUMMARY_KEY = "data_browser_reset_summary"


def render() -> None:
    """渲染数据浏览器页。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。集合枚举、文档读取等失败均降级为 ``st.error`` / ``st.warning``。

    Note:
        页面结构：集合下拉 → Danger Zone（折叠）→ 文档列表。
    """
    # Step 1: 页头与说明。
    st.markdown("## 🔍 Data Browser")
    st.caption("Inspect collections, documents, chunks and images stored by the ingestion pipeline.")

    # Step 2: 创建数据门面（构造函数不连接任何存储，真正取数时才惰性组装）。
    service = DataService()

    # Step 3: 集合下拉——"default" 恒在首位，满足规格 11.4。
    collections = _load_collections(service)
    selected = (
        st.selectbox("Collection", options=collections, index=0, key="data_browser_collection")
        or "default"
    )

    # Step 4: Danger Zone 放在列表上方但默认折叠，防止误触。
    _render_danger_zone(service)

    # Step 5: 文档列表（异常在内部兜底）。
    _render_documents(service, selected)


def _load_collections(service: DataService) -> list[str]:
    """枚举 collection 并保证 ``"default"`` 排在首位。

    Args:
        service: 数据门面实例。

    Returns:
        去重后的 collection 名列表；枚举失败时至少包含 ``"default"``。

    Raises:
        无。所有异常降级为默认值。

    Note:
        DataService.list_collections 本身有失败回退，这里额外保证顺序与去重，
        因为下拉框的默认选中项就是第一个元素。
    """
    try:
        # Step 1: 取服务层枚举结果。
        names = service.list_collections()
    except Exception as exc:
        logger.debug("Failed to list collections: %s", exc)
        names = []

    # Step 2: 去重、排序，然后把 default 摘出来放最前。
    ordered = sorted({str(name) for name in names if str(name).strip()})
    others = [name for name in ordered if name != "default"]
    return ["default", *others]


def _render_danger_zone(service: DataService) -> None:
    """渲染 Danger Zone：二次确认后清空全部数据。

    Args:
        service: 数据门面实例（调用其 ``reset_all``）。

    Returns:
        None。

    Raises:
        无。重置失败会以 ``st.error`` + errors 明细展示。

    Note:
        交互采用 "按钮 → 确认按钮 → rerun" 三步；确认状态存 session_state，
        这样中途取消不会误删。
    """
    with st.expander("⚠️ Danger Zone", expanded=False):
        st.warning(
            "This will delete **all** Chroma collections, BM25 indexes, images, ingestion "
            "history and trace logs. It cannot be undone."
        )

        # Step 1: 回显上一次重置结果（rerun 后从 session_state 取出并清除）。
        summary = st.session_state.pop(_SUMMARY_KEY, None)
        if summary:
            errors = summary.get("errors") or []
            if errors:
                st.error("Reset finished with errors:\n\n" + "\n".join(f"- {item}" for item in errors))
            else:
                st.success(
                    "Reset complete · "
                    f"collections deleted: {summary.get('collections_deleted', 0)} · "
                    f"BM25: {'✅' if summary.get('bm25_cleared') else '❌'} · "
                    f"images: {'✅' if summary.get('images_cleared') else '❌'} · "
                    f"history: {'✅' if summary.get('ingestion_history_cleared') else '❌'} · "
                    f"traces: {'✅' if summary.get('traces_cleared') else '❌'}"
                )

        # Step 2: 第一下点击只进入"待确认"状态，不执行删除。
        if st.button("🗑️ Clear All Data", type="secondary", key="data_browser_clear_button"):
            st.session_state[_CONFIRM_KEY] = True

        # Step 3: 待确认状态才显示最终确认/取消按钮。
        if st.session_state.get(_CONFIRM_KEY):
            st.error("Are you sure? All ingested data and traces will be permanently removed.")
            confirm_col, cancel_col = st.columns(2)

            with confirm_col:
                if st.button("✅ Yes, delete everything", type="primary", key="data_browser_confirm_yes"):
                    try:
                        # Step 4: 真正执行重置；结果暂存后 rerun，让列表立即刷新。
                        with st.spinner("Deleting all data..."):
                            result = service.reset_all()
                        st.session_state[_SUMMARY_KEY] = result
                    except Exception as exc:
                        st.session_state[_SUMMARY_KEY] = {"errors": [str(exc)]}
                    st.session_state[_CONFIRM_KEY] = False
                    st.rerun()

            with cancel_col:
                if st.button("❌ Cancel", key="data_browser_confirm_no"):
                    st.session_state[_CONFIRM_KEY] = False
                    st.rerun()


def _render_documents(service: DataService, collection: str) -> None:
    """渲染指定 collection 的文档列表。

    Args:
        service: 数据门面实例。
        collection: 当前选中的 collection。

    Returns:
        None。

    Raises:
        无。取数失败展示 ``st.error``。

    Note:
        只有一个文档时默认展开，减少一次点击；多个文档时全部折叠，避免首屏过长。
    """
    st.markdown(f"### 📄 Documents in `{collection}`")

    # Step 1: 拉取文档列表；四存储未就绪/Chroma 异常都收敛成错误提示。
    try:
        documents = service.list_documents(collection)
    except Exception as exc:
        st.error(f"Failed to load documents: {exc}")
        return

    # Step 2: 空列表引导去摄取页。
    if not documents:
        st.info(
            "No documents in this collection. Go to **📥 Ingestion Manager** to upload a PDF/TXT/MD/DOCX."
        )
        return

    # Step 3: 每个文档一个 expander；唯一文档默认展开。
    expand_all = len(documents) == 1
    for index, document in enumerate(documents):
        source_path = str(document.get("source_path") or "unknown")
        file_name = Path(source_path).name or source_path
        title = (
            f"📑 {file_name} — {int(document.get('chunk_count') or 0)} chunks · "
            f"{int(document.get('image_count') or 0)} images"
        )
        with st.expander(title, expanded=expand_all):
            _render_document(service, document, collection, index)


def _render_document(
    service: DataService, document: dict[str, Any], collection: str, index: int
) -> None:
    """渲染单个文档的指标、chunk 卡片与图片预览。

    Args:
        service: 数据门面实例。
        document: ``list_documents`` 返回的单条文档 dict。
        collection: 当前 collection。
        index: 文档在列表中的序号（用于生成唯一 widget key）。

    Returns:
        None。

    Raises:
        无。chunk / 图片读取失败分别降级为 ``st.warning``。

    Note:
        Chunk 与图片分区独立 try，图片读取失败不影响已加载的 chunk 展示。
    """
    # Step 1: 三列核心指标。
    metric_columns = st.columns(3)
    with metric_columns[0]:
        st.metric("Chunks", int(document.get("chunk_count") or 0))
    with metric_columns[1]:
        st.metric("Images", int(document.get("image_count") or 0))
    with metric_columns[2]:
        st.metric("Collection", str(document.get("collection") or collection))

    # Step 2: 路径 / 哈希 / 处理时间用 caption 展示（哈希只显示前 16 位防刷屏）。
    source_hash = str(document.get("source_hash") or "")
    st.caption(
        f"**Source:** `{document.get('source_path') or '-'}`  \n"
        f"**Hash:** `{source_hash[:16] or '-'}`  \n"
        f"**Processed at:** {document.get('processed_at') or '-'}"
    )

    # Step 3: Chunk 卡片区。
    st.markdown("#### 🧩 Chunks")
    try:
        chunks = service.get_chunks(source_hash, collection) if source_hash else []
    except Exception as exc:
        st.warning(f"Failed to load chunks: {exc}")
        chunks = []

    if not chunks:
        st.caption("No chunk found for this document.")
    else:
        for chunk_index, chunk in enumerate(chunks):
            _render_chunk_card(chunk, chunk_index, f"doc{index}")

    # Step 4: 图片预览区（4 列网格）。
    st.markdown("#### 🖼️ Images")
    _render_images(service, source_hash, collection)


def _render_chunk_card(chunk: dict[str, Any], chunk_index: int, key_prefix: str) -> None:
    """渲染单个 chunk 卡片（标题 + 只读正文 + metadata JSON）。

    Args:
        chunk: ``get_chunks`` 返回的单条 dict（chunk_id/text/metadata/char_len）。
        chunk_index: chunk 在文档内的序号（仅用于展示与 key）。
        key_prefix: 文档级 key 前缀，保证跨文档 widget key 唯一。

    Returns:
        None。

    Raises:
        无。

    Note:
        ``st.text_area(disabled=True)`` 是规格要求的"只读滚动区"：它保留换行与滚动，
        又不会被误编辑；高度按文本行数在 120–600px 之间自适应。
    """
    metadata = chunk.get("metadata") or {}
    text = str(chunk.get("text") or "")
    chunk_id = str(chunk.get("chunk_id") or f"chunk-{chunk_index}")

    # Step 1: 标题优先用 metadata.title，缺失则截取正文前 60 字符。
    title = str(metadata.get("title") or "").strip() or text[:60].strip() or "(untitled chunk)"

    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(f"`…{chunk_id[-16:]}` · {len(text):,} chars")

        # Step 2: 只读正文区；高度随行数增长，最长 600px 后内部滚动。
        height = _adaptive_height(text, minimum=120, maximum=600)
        st.text_area(
            label=f"text-{chunk_id}",
            value=text,
            height=height,
            disabled=True,
            label_visibility="collapsed",
            key=f"chunk_text_{key_prefix}_{chunk_id}",
        )

        # Step 3: 完整 metadata 放折叠区，方便排障时对照 Chroma 原始字段。
        with st.expander("Metadata", expanded=False):
            st.json(metadata)


def _render_images(service: DataService, source_hash: str, collection: str) -> None:
    """渲染文档关联图片的 4 列预览。

    Args:
        service: 数据门面实例。
        source_hash: 文档哈希。
        collection: 当前 collection。

    Returns:
        None。

    Raises:
        无。读取失败降级为 caption；文件缺失显示占位说明。

    Note:
        ``st.image(width=200)`` 是规格要求；文件不存在时**不能**调用 st.image，
        否则 Streamlit 会抛文件读取异常。
    """
    # Step 1: 没有哈希就没有图片可查，直接返回。
    if not source_hash:
        st.caption("No image index available for this document.")
        return

    try:
        images = service.get_images(source_hash, collection)
    except Exception as exc:
        st.warning(f"Failed to load images: {exc}")
        return

    # Step 2: 空图片列表对纯文本文档是正常状态。
    if not images:
        st.caption("No images associated with this document.")
        return

    columns = st.columns(4)
    # Step 3: 每 4 张换一行；每张先判断文件存在，缺失时给出可读占位。
    for image_index, image in enumerate(images):
        if image_index > 0 and image_index % 4 == 0:
            columns = st.columns(4)
        with columns[image_index % 4]:
            image_id = str(image.get("image_id") or f"image-{image_index}")
            file_path = str(image.get("file_path") or "")
            # Step 4: 图片路径可能是相对路径（手工数据/旧版本），统一经 resolve_path
            #         锚定仓库根后再判断存在性，避免受启动 CWD 影响。
            resolved_path = resolve_path(file_path) if file_path else None
            if resolved_path is not None and resolved_path.exists():
                try:
                    st.image(str(resolved_path), width=200, caption=image_id)
                except Exception as exc:
                    st.caption(f"🖼️ {image_id} — failed to render: {exc}")
            else:
                st.caption(f"🖼️ {image_id} — file missing: `{file_path or '-'}`")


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
        估算规则：每行约 22px + 40px 内边距；行数用 ``splitlines()`` 统计，
        空文本按 1 行处理，避免高度为 0。
    """
    # Step 1: 行数至少 1，防止空字符串算出负高度。
    lines = max(1, len(text.splitlines())) if text else 1
    # Step 2: 估算后夹紧上下限。
    return max(minimum, min(maximum, lines * 22 + 40))
