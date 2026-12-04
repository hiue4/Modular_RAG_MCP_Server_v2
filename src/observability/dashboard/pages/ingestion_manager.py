"""页面 3：摄取管理——上传文件、六阶段进度条、文档删除。

为什么存在这个模块
------------------
验收 V8 要求"在 Dashboard 里摄取一个 PDF，进度条按 integrity → load → split →
transform → embed → upsert 六阶段实时推进"。本页把 IngestionPipeline 的同步执行包进
Streamlit 的渲染循环：``on_progress`` 回调直接更新 ``st.progress``，每次回调触发一次
脚本重跑渲染，进度条就"原地"前进。摄取完成后同一页下方即可管理已入库文档。

它在流水线中的位置
------------------
    st.file_uploader ──> 临时文件 ──> IngestionPipeline.run(on_progress=...)
                                              │
                                              └──TraceCollector──> logs/traces.jsonl
    文档列表 ──> DataService ──> DocumentManager.delete_document()

设计原则：
- **同步阻塞 + 原地刷新**：Pipeline 是同步 API，进度条依赖 Streamlit 的 rerun 机制，
  刻意不引入线程/异步，避免临时文件与 SQLite 跨线程问题。
- **临时文件必清理**：无论成功失败，``finally`` 都删临时文件并落 trace。
- **删除可回显**：删除后 rerun 刷新列表，同时用 session_state 保留结果提示。

注意事项：
- 上传文件必须保留原后缀（``.pdf`` 等），否则 Loader 按后缀路由会失败。
- 摄取失败也要 ``TraceCollector().collect(trace)``，这样 Ingestion Traces 页面能看到
  失败发生在哪个阶段。
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import streamlit as st

from src.core.settings import Settings, load_settings
from src.core.trace.trace_collector import TraceCollector
from src.core.trace.trace_context import TraceContext
from src.observability.dashboard.services.data_service import DataService
from src.observability.logger import get_logger

logger = get_logger("modular-rag.dashboard.pages.ingestion_manager")

# 六个阶段的中文/英文提示：键与 IngestionPipeline.on_progress 的 stage 参数一致。
_STAGE_LABELS: dict[str, str] = {
    "integrity": "🔍 Checking file integrity…",
    "load": "📄 Loading document…",
    "split": "✂️ Chunking…",
    "transform": "🔄 Transforming chunks (LLM refine + enrich)…",
    "embed": "🔢 Encoding vectors…",
    "upsert": "💾 Storing to database…",
}

# 删除结果跨 rerun 回显的 session_state 键。
_DELETE_MESSAGE_KEY = "ingestion_delete_message"


def render() -> None:
    """渲染摄取管理页。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。配置加载失败时 ``st.error`` 并终止本页；摄取异常由内部捕获提示。

    Note:
        上半部分是上传与进度条，下半部分是当前 collection 的文档管理（4:1 双列）。
    """
    # Step 1: 页头。
    st.markdown("## 📥 Ingestion Manager")
    st.caption("Upload a document and watch the six-stage pipeline progress in real time.")

    # Step 2: 配置是摄取的前提；读不到配置时终止上传区，避免半途炸出堆栈。
    settings = _load_settings_safe()
    if settings is None:
        return

    # Step 3: 上传控件与 collection 输入（默认 default，与 CLI 一致）。
    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "txt", "md", "docx"],
        key="ingestion_uploader",
    )
    collection = st.text_input(
        "Collection",
        value="default",
        key="ingestion_collection",
        help="Chroma collection name; defaults to 'default'.",
    ).strip() or "default"

    # Step 4: 开始按钮——没有文件时禁用，给出明确的状态而不是点了没反应。
    start_clicked = st.button(
        "🚀 Start Ingestion",
        type="primary",
        disabled=uploaded_file is None,
        key="ingestion_start_button",
    )

    # Step 5: 真正执行摄取（进度条与状态文本在本轮内原地刷新）。
    if start_clicked and uploaded_file is not None:
        progress_bar = st.progress(0.0, text="Preparing upload…")
        status_text = st.empty()
        _run_ingestion(uploaded_file, collection, settings, progress_bar, status_text)

    # Step 6: 文档管理区；与上传区用分隔线隔开，避免误点删除。
    st.divider()
    _render_document_management(collection)


def _load_settings_safe() -> Settings | None:
    """加载配置并在失败时渲染错误。

    Args:
        无。

    Returns:
        加载成功的 Settings；失败返回 None（页面已展示 ``st.error``）。

    Raises:
        无。所有异常降级为 ``st.error``。

    Note:
        摄取与文档管理都依赖配置（存储路径、provider），失败时整页无法工作。
    """
    try:
        # Step 1: 走统一配置入口，保证与 CLI / MCP Server 读到同一份校验结果。
        return load_settings()
    except Exception as exc:
        st.error(f"Failed to load configuration: {exc}")
        return None


def _run_ingestion(
    uploaded_file: Any,
    collection: str,
    settings: Settings,
    progress_bar: Any,
    status_text: Any,
) -> None:
    """执行一次完整的摄取流程。

    Args:
        uploaded_file: Streamlit ``UploadedFile``（需有 ``name`` 与 ``getbuffer()``）。
        collection: 目标 collection 名。
        settings: 已加载的 Settings。
        progress_bar: ``st.progress`` 返回的进度条对象。
        status_text: ``st.empty`` 返回的状态占位对象。

    Returns:
        None。

    Raises:
        无。Pipeline 异常被捕获后展示 ``st.error``；``finally`` 必定落 trace 并清理临时文件。

    Note:
        临时文件写入系统临时目录而非仓库目录，避免污染 ``data/``；后缀必须保留，
        否则 Loader 无法按扩展名选择解析器。
    """
    # Step 1: 延迟导入 Pipeline——它依赖 embedding/LLM 等重组件，只在本页真正摄取时加载。
    try:
        from src.ingestion.pipeline import IngestionPipeline
    except Exception as exc:
        st.error(f"Failed to import ingestion pipeline: {exc}")
        return

    # Step 2: 保留原后缀写入 NamedTemporaryFile（delete=False，由 finally 负责删除）。
    suffix = Path(str(getattr(uploaded_file, "name", "upload.bin"))).suffix or ".bin"
    tmp_path: Path | None = None
    trace = TraceContext(trace_type="ingestion")
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            # Streamlit UploadedFile 提供 getbuffer()；普通文件对象回退 getvalue()。
            raw_bytes = (
                uploaded_file.getbuffer()
                if hasattr(uploaded_file, "getbuffer")
                else uploaded_file.getvalue()
            )
            handle.write(bytes(raw_bytes))
            tmp_path = Path(handle.name)

        # Step 3: trace 元数据写全，Ingestion Traces 页面才能显示来源与集合。
        trace.metadata.update(
            {
                "source_path": str(getattr(uploaded_file, "name", tmp_path.name)),
                "collection": collection,
                "source": "dashboard",
            }
        )

        # Step 4: 回调把 Pipeline 的 (stage, current, total) 翻译成进度条分数与文案。
        on_progress = _build_progress_callback(progress_bar, status_text)

        # Step 5: 构造 Pipeline 并同步执行整个六阶段流程。
        pipeline = IngestionPipeline(settings, collection=collection)
        result = pipeline.run(tmp_path, trace=trace, on_progress=on_progress)

        # Step 6: 按 PipelineResult 的 success/error 展示最终状态。
        if getattr(result, "success", False):
            progress_bar.progress(1.0, text="✅ Ingestion finished")
            chunk_count = int(getattr(result, "chunk_count", 0) or 0)
            image_count = int(getattr(result, "image_count", 0) or 0)
            status_text.success(
                f"Ingested **{getattr(uploaded_file, 'name', tmp_path.name)}** into "
                f"`{collection}` · {chunk_count} chunks · {image_count} images."
            )
            # 阶段摘要让用户在不跳页的情况下看到每一步是否成功。
            _render_result_stages(result)
        else:
            progress_bar.progress(1.0, text="❌ Ingestion failed")
            error_message = str(getattr(result, "error", None) or "Unknown ingestion error")
            status_text.error(f"Ingestion failed: {error_message}")
            _render_result_stages(result)
    except Exception as exc:
        # Step 7: 任何未预期异常都必须变成页面错误，不能冒泡到 Streamlit 红屏。
        logger.exception("Dashboard ingestion failed")
        progress_bar.progress(1.0, text="❌ Ingestion crashed")
        status_text.error(f"Ingestion crashed: {exc}")
    finally:
        # Step 8: 成功/失败都要落 trace（Ingestion Traces 依赖），并删除临时文件。
        try:
            TraceCollector().collect(trace)
        except Exception as exc:  # pragma: no cover - 写 trace 失败不应影响页面
            logger.debug("Failed to collect ingestion trace: %s", exc)
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as exc:  # pragma: no cover - Windows 句柄偶发占用
                logger.debug("Failed to remove temp file %s: %s", tmp_path, exc)


def _build_progress_callback(progress_bar: Any, status_text: Any) -> Callable[[str, int, int], None]:
    """构造 IngestionPipeline 的 ``on_progress`` 回调。

    Args:
        progress_bar: Streamlit 进度条对象。
        status_text: Streamlit 状态占位对象。

    Returns:
        回调函数 ``(stage, current, total) -> None``。

    Raises:
        无。

    Note:
        分数按规格用 ``(current - 1) / total``：第 1 阶段开始时为 0，最后阶段开始时
        为 5/6，全部完成后再由调用方补到 1.0。Pipeline 同步阻塞执行，Streamlit 的
        rerun 机制让每次 ``progress()`` 调用都能即时反映到浏览器。
    """

    def on_progress(stage: str, current: int, total: int) -> None:
        """单次阶段进度回调。

        Args:
            stage: 阶段名（integrity/load/split/transform/embed/upsert）。
            current: 当前阶段序号（1 基）。
            total: 阶段总数（固定 6）。

        Returns:
            None。

        Raises:
            无。分母为 0 时按 1 处理，避免除零。
        """
        # Step 1: 计算并夹紧进度分数；total 非法时兜底为 1。
        safe_total = max(1, int(total or 1))
        fraction = max(0.0, min(1.0, (int(current) - 1) / safe_total))
        # Step 2: 阶段文案优先查表，未知阶段给通用文案。
        label = _STAGE_LABELS.get(stage, f"Running {stage}…")
        # Step 3: 同时更新进度条文本与独立状态行，长耗时阶段也有可见反馈。
        progress_bar.progress(fraction, text=f"[{current}/{total}] {label}")
        status_text.caption(f"Stage {current}/{total}: {stage}")

    return on_progress


def _render_result_stages(result: Any) -> None:
    """渲染摄取结果的阶段摘要（成功/失败通用）。

    Args:
        result: ``PipelineResult``，需有 ``stages`` 属性（dict）。

    Returns:
        None。

    Raises:
        无。字段缺失时跳过。

    Note:
        只展示阶段名与关键计数字段，详细 trace 请去 Ingestion Traces 页面。
    """
    stages = getattr(result, "stages", None)
    # Step 1: 没有 stages 或形态不对时不渲染，避免影响主流程。
    if not isinstance(stages, dict) or not stages:
        return

    with st.expander("Stage summary", expanded=False):
        # Step 2: 逐阶段展示；每个 value 是 dict，挑常见字段拼一行。
        for stage_name, payload in stages.items():
            if not isinstance(payload, dict):
                st.text(f"{stage_name}: {payload}")
                continue
            # Step 3: 过滤掉大字段（chunks/images 明细），只保留计数与状态。
            summary_items = {
                key: value
                for key, value in payload.items()
                if not isinstance(value, (list, dict))
            }
            st.text(f"{stage_name}: {summary_items}")


def _render_document_management(collection: str) -> None:
    """渲染文档管理区（4:1 双列：信息 + 删除按钮）。

    Args:
        collection: 当前 collection。

    Returns:
        None。

    Raises:
        无。取数/删除失败均降级为页面提示。

    Note:
        删除成功后 ``st.rerun()`` 刷新列表；结果消息写入 session_state 以便 rerun 后
        仍能看到"删了多少 chunk/图片"。
    """
    st.markdown(f"### 📚 Document Management · `{collection}`")

    # Step 1: 回显上一次删除结果（rerun 后从 session_state 取出并清除）。
    message = st.session_state.pop(_DELETE_MESSAGE_KEY, None)
    if message:
        level, text = message
        if level == "success":
            st.success(text)
        else:
            st.warning(text)

    # Step 2: 新建服务实例取列表（不复用上传区的对象，确保看到刚摄取的数据）。
    service = DataService()
    try:
        documents = service.list_documents(collection)
    except Exception as exc:
        st.error(f"Failed to load documents: {exc}")
        return

    # Step 3: 空列表提示先去上传。
    if not documents:
        st.info("No documents in this collection yet. Upload one above to get started.")
        return

    # Step 4: 每个文档一行 4:1 双列。
    for index, document in enumerate(documents):
        source_path = str(document.get("source_path") or "")
        source_hash = str(document.get("source_hash") or "")
        file_name = Path(source_path).name or source_path or "unknown"
        info_column, action_column = st.columns([4, 1])

        with info_column:
            st.markdown(f"**📄 {file_name}**")
            st.caption(
                f"`{source_path}` · collection={document.get('collection') or collection} · "
                f"{int(document.get('chunk_count') or 0)} chunks · "
                f"{int(document.get('image_count') or 0)} images"
            )

        with action_column:
            if st.button("🗑️ Delete", key=f"ingestion_delete_{index}", type="secondary"):
                _delete_document(service, source_path, collection, source_hash)


def _delete_document(
    service: DataService, source_path: str, collection: str, source_hash: str
) -> None:
    """删除单个文档并回显结果。

    Args:
        service: 数据门面实例。
        source_path: 文档原始路径。
        collection: 当前 collection。
        source_hash: 已知文档哈希（缺失时由 DocumentManager 反查）。

    Returns:
        None。

    Raises:
        无。删除失败写入 session_state 后 rerun 展示。

    Note:
        ``DeleteResult.success=False`` 但部分存储删除成功时按"partial"警告展示明细。
    """
    try:
        # Step 1: 委托服务层跨四存储删除。
        with st.spinner(f"Deleting {Path(source_path).name}…"):
            result = service.delete_document(
                source_path=source_path,
                collection=collection,
                source_hash=source_hash or None,
            )
    except Exception as exc:
        st.session_state[_DELETE_MESSAGE_KEY] = ("warning", f"Delete failed: {exc}")
        st.rerun()
        return

    # Step 2: 组装结果文案：成功与部分失败用不同级别。
    chunks_deleted = int(result.get("chunks_deleted") or 0)
    images_deleted = int(result.get("images_deleted") or 0)
    errors = result.get("errors") or []
    if result.get("success"):
        st.session_state[_DELETE_MESSAGE_KEY] = (
            "success",
            f"Deleted **{Path(source_path).name}** · {chunks_deleted} chunks · "
            f"{images_deleted} images · BM25: {'✅' if result.get('bm25_removed') else '❌'}",
        )
    else:
        st.session_state[_DELETE_MESSAGE_KEY] = (
            "warning",
            f"Partial delete for **{Path(source_path).name}** · {chunks_deleted} chunks · "
            f"{images_deleted} images · errors: {errors or 'unknown'}",
        )

    # Step 3: rerun 让列表与提示立即刷新。
    st.rerun()
