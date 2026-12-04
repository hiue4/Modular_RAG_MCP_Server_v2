"""页面 6：评估面板——配置、回答覆盖、运行 EvalRunner、结果与历史。

为什么存在这个模块
------------------
召回率/答案质量不能只靠"感觉搜得准"。本页把 :class:`EvalRunner` 做成可配置的
手工评估入口：选择评估器后端（custom / ragas / composite）、Top-K、collection 与
golden test set，为 RAGAS 补充 Answer，然后跑一次完整评估并展示聚合指标、逐 query
明细与历史。历史写入 ``logs/eval_history.jsonl``（一行一次运行），与 traces.jsonl
一样是纯文本、可 diff、可跨进程读取。

它在流水线中的位置
------------------
    tests/fixtures/golden_test_set.json ──load_test_set──> GoldenTestCase
                                                              │
    EvaluatorFactory ──> evaluator ──┐                        ▼
    create_hybrid_search ──> HybridSearch ──> EvalRunner.run ──> EvalReport ──> 页面 / JSONL

设计原则：
- **配置驱动**：后端用 ``dataclasses.replace`` 覆盖 Settings 的 evaluation 段，不修改
  全局配置；collection 通过覆盖 vector_store 段传入。
- **可降级**：HybridSearch 构造失败只 warning，EvalRunner 仍可用 mock/空检索跑评估器；
  Reranker 可选，失败不影响主流程。
- **历史可审计**：每次运行追加一行 JSONL，包含时间戳、评估器、query 数与全部指标。

注意事项：
- Ragas 需要 Answer；未填写的用例会由 EvalRunner 用前 5 条检索文本拼接兜底，
  页面必须明确提示这一点，避免用户误以为评估的是"标准答案"。
- 默认 golden set 可能不存在（fixtures 由脚本生成）；路径不存在时只 warning，不崩溃。
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

import streamlit as st

from src.core.settings import EvaluationSettings, Settings, load_settings, resolve_path
from src.observability.logger import get_logger

logger = get_logger("modular-rag.dashboard.pages.evaluation_panel")

# 规格 11.8 的常量：默认 golden set 与历史文件。
DEFAULT_GOLDEN_SET = "tests/fixtures/golden_test_set.json"
EVAL_HISTORY_PATH = "logs/eval_history.jsonl"

# UI 可选后端与各自的指标集合（ragas 三项为规格 11.7/11.8 的固定要求）。
_BACKENDS: tuple[str, ...] = ("custom", "ragas", "composite")
_RAGAS_METRICS: tuple[str, ...] = ("faithfulness", "answer_relevancy", "context_precision")
_CUSTOM_METRICS: tuple[str, ...] = ("hit_rate", "mrr")

# 结果报告在 session_state 中的键；rerun 后仍能展示上一次运行。
_REPORT_KEY = "evaluation_panel_report"


def render() -> None:
    """渲染评估面板页。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。配置/测试集/评估失败均降级为 ``st.error`` / ``st.warning``。

    Note:
        页面结构：配置区（3 列）→ 回答输入区 → Run Evaluation → 结果区 → 历史表格。
    """
    # Step 1: 页头。
    st.markdown("## 📏 Evaluation Panel")
    st.caption("Run recall/answer evaluation against a golden test set and keep a local history.")

    # Step 2: 配置是评估的前提；失败时终止本页。
    settings = _load_settings_safe()
    if settings is None:
        return

    # Step 3: 配置区（3 列）+ golden set 路径输入。
    backend, top_k, collection, test_set_path = _render_configuration(settings)

    # Step 4: custom / composite 需要 expected_chunk_ids，先提示用户。
    if backend in {"custom", "composite"}:
        st.info(
            "🚧 The `custom` / `composite` backends need `expected_chunk_ids` in every test case. "
            "If your golden set only has reference answers, use the **ragas** backend."
        )

    # Step 5: 加载测试集；失败时展示格式说明并停止后续操作。
    cases = _load_cases(test_set_path)
    if not cases:
        _render_history()
        return

    st.caption(f"Loaded **{len(cases)}** test case(s) from `{test_set_path}`.")

    # Step 6: RAGAS 需要 Answer；逐用例提供默认填 reference_answer 的输入框。
    answer_overrides: dict[int, str] = {}
    if backend == "ragas":
        answer_overrides = _render_answer_inputs(cases)

    # Step 7: 运行按钮——没有测试集时不会走到这里。
    run_clicked = st.button("▶️ Run Evaluation", type="primary", key="evaluation_run_button")
    if run_clicked:
        _run_and_store(settings, backend, top_k, collection, test_set_path, answer_overrides)

    # Step 8: 结果区（session_state 缓存，rerun 后仍展示）。
    report = st.session_state.get(_REPORT_KEY)
    if isinstance(report, dict):
        _render_aggregate_metrics(report)
        _render_query_details(report)

    # Step 9: 历史表格（始终展示，即使本次没有运行）。
    _render_history()


def _load_settings_safe() -> Settings | None:
    """加载配置并在失败时渲染错误。

    Args:
        无。

    Returns:
        加载成功的 Settings；失败返回 None（页面已展示 ``st.error``）。

    Raises:
        无。
    """
    try:
        # Step 1: 统一配置入口。
        return load_settings()
    except Exception as exc:
        st.error(f"Failed to load configuration: {exc}")
        return None


def _render_configuration(settings: Settings) -> tuple[str, int, str, str]:
    """渲染顶部配置区并返回用户选择。

    Args:
        settings: 当前配置（用于 collection 默认值）。

    Returns:
        ``(backend, top_k, collection, test_set_path)`` 四元组。

    Raises:
        无。

    Note:
        三列分别是 Evaluator Backend / Top-K / Collection；golden set 路径单独一行，
        路径不存在时 warning 附格式说明（规格 11.8）。
    """
    st.markdown("### ⚙️ Configuration")
    columns = st.columns(3)

    with columns[0]:
        # Step 1: 后端下拉；默认 ragas（唯一不依赖 expected_chunk_ids 的开箱后端）。
        backend = (
            st.selectbox(
                "Evaluator Backend",
                options=list(_BACKENDS),
                index=1,
                key="evaluation_backend",
            )
            or "ragas"
        )
    with columns[1]:
        # Step 2: Top-K 数字框，范围与检索侧保持合理。
        top_k = int(
            st.number_input(
                "Top-K",
                min_value=1,
                max_value=50,
                value=10,
                step=1,
                key="evaluation_top_k",
            )
        )
    with columns[2]:
        # Step 3: collection 默认跟随配置。
        collection = st.text_input(
            "Collection",
            value=settings.vector_store.collection_name,
            key="evaluation_collection",
        ).strip() or settings.vector_store.collection_name

    # Step 4: golden set 路径；相对路径按仓库根解析（与 CLI 一致）。
    test_set_path = st.text_input(
        "Golden Test Set Path",
        value=DEFAULT_GOLDEN_SET,
        key="evaluation_test_set_path",
        help="Relative paths are resolved against the repository root.",
    ).strip() or DEFAULT_GOLDEN_SET

    # Step 5: 路径不存在时给出格式说明，而不是让后续 load_test_set 抛异常。
    if not resolve_path(test_set_path).exists():
        st.warning(
            f"Golden set not found: `{test_set_path}`. Expected JSON format:\n"
            '```json\n{"test_cases": [{"query": "...", "expected_chunk_ids": [], '
            '"expected_sources": [], "reference_answer": "..."}]}\n```'
        )
    return backend, top_k, collection, test_set_path


def _load_cases(test_set_path: str) -> list[Any]:
    """加载 golden test set（容错包装）。

    Args:
        test_set_path: 测试集路径（相对路径按仓库根解析）。

    Returns:
        GoldenTestCase 列表；加载失败或为空返回 ``[]``。

    Raises:
        无。所有异常（文件缺失、格式错误、模块未就绪）都降级为 ``st.error``。

    Note:
        ``load_test_set`` 缺 ``test_cases`` 键会抛 ValueError；页面把它转成可读错误。
    """
    resolved = resolve_path(test_set_path)
    # Step 1: 文件不存在时不再调用 loader，直接返回空列表。
    if not resolved.exists():
        return []
    try:
        # Step 2: 延迟导入——评估模块可能尚未完成/依赖可选包。
        from src.observability.evaluation.eval_runner import load_test_set

        cases = load_test_set(resolved)
    except Exception as exc:
        st.error(f"Failed to load golden test set: {exc}")
        return []
    # Step 3: 空测试集对评估无意义，明确提示。
    if not cases:
        st.warning("Golden test set contains no test case.")
        return []
    return list(cases)


def _render_answer_inputs(cases: list[Any]) -> dict[int, str]:
    """为 RAGAS 渲染逐用例的回答输入区。

    Args:
        cases: GoldenTestCase 列表（需有 ``query`` / ``reference_answer`` 属性）。

    Returns:
        ``{case_index: answer}`` 覆盖字典；只为填了非空回答的索引入项。

    Raises:
        无。

    Note:
        默认填 ``reference_answer``；未填全时 warning 说明会用检索片段拼接兜底
        （EvalRunner 的答案三级回退，规格 12.1）。
    """
    st.markdown("### ✏️ Answer Inputs (RAGAS)")
    st.caption(
        "RAGAS judges faithfulness/answer_relevancy against an answer. Defaults come from "
        "`reference_answer`; edit them if you want to evaluate a different response."
    )

    overrides: dict[int, str] = {}
    # Step 1: 逐用例渲染 text_area；key 用索引保证稳定。
    for index, case in enumerate(cases):
        query = str(getattr(case, "query", "") or "")
        reference = str(getattr(case, "reference_answer", "") or "")
        answer = st.text_area(
            f"Q{index + 1}: {query[:80]}",
            value=reference,
            height=100,
            key=f"evaluation_answer_{index}",
        ).strip()
        # Step 2: 只有非空回答才进入 overrides；空值交给 EvalRunner 兜底。
        if answer:
            overrides[index] = answer

    # Step 3: 填写进度提示。
    filled = len(overrides)
    if filled < len(cases):
        st.warning(
            f"{filled}/{len(cases)} answer(s) filled. Unfilled cases will use the first "
            "retrieved chunks concatenated as the answer (EvalRunner fallback)."
        )
    else:
        st.success(f"All {len(cases)} answer(s) filled.")
    return overrides


def _run_and_store(
    settings: Settings,
    backend: str,
    top_k: int,
    collection: str,
    test_set_path: str,
    answer_overrides: dict[int, str],
) -> None:
    """执行评估并把报告写入 session_state / 历史文件。

    Args:
        settings: 当前配置。
        backend: 用户选择的评估器后端。
        top_k: 检索条数。
        collection: 目标 collection。
        test_set_path: golden set 路径。
        answer_overrides: 回答覆盖字典（索引 → 回答）。

    Returns:
        None。

    Raises:
        无。评估异常转换为 ``st.error``；成功后 ``st.session_state[_REPORT_KEY]`` 有值。

    Note:
        历史写入失败只 warning——报告已经算出来了，不应因磁盘问题丢失展示。
    """
    try:
        # Step 1: 同步执行完整评估（可能调用 LLM，用 spinner 给出反馈）。
        with st.spinner("Running evaluation… this may take a while"):
            report = _execute_evaluation(
                settings=settings,
                backend=backend,
                top_k=top_k,
                collection=collection,
                test_set_path=test_set_path,
                answer_overrides=answer_overrides,
            )
    except Exception as exc:
        logger.exception("Evaluation failed")
        st.error(f"Evaluation failed: {exc}")
        return

    # Step 2: 结果写入 session_state，供本轮与 rerun 后渲染。
    st.session_state[_REPORT_KEY] = report
    st.success("Evaluation finished.")

    # Step 3: 追加历史；失败不阻断结果展示。
    try:
        _save_to_history(report)
    except Exception as exc:
        logger.warning("Failed to save evaluation history: %s", exc)
        st.warning(f"Evaluation finished, but history could not be saved: {exc}")


def _execute_evaluation(
    settings: Settings,
    backend: str,
    top_k: int,
    collection: str,
    test_set_path: str,
    answer_overrides: dict[int, str],
) -> dict[str, Any]:
    """按 UI 选择执行一次 EvalRunner 评估。

    Args:
        settings: 当前配置。
        backend: ``ragas`` / ``custom`` / ``composite``。
        top_k: 检索条数。
        collection: 目标 collection。
        test_set_path: golden set 路径。
        answer_overrides: 回答覆盖字典。

    Returns:
        ``EvalReport.to_dict()`` 的 dict。

    Raises:
        ValueError: 评估器/测试集配置不合法时（由 EvalRunner 抛出）。
        Exception: EvaluatorFactory / 检索 / 评估失败时向上抛出，由调用方展示。

    Note:
        规格 11.8 的既定流程：``dc_replace`` 覆盖 evaluation provider → EvaluatorFactory
        → 可选 HybridSearch / Reranker → EvalRunner.run → to_dict。
    """
    # Step 1: 延迟导入——评估栈（ragas 等）只在真正运行时加载。
    from src.libs.evaluator.evaluator_factory import EvaluatorFactory
    from src.observability.evaluation.eval_runner import EvalRunner

    # Step 2: 按后端决定指标集合；覆盖 evaluation 段（frozen dataclass 用 replace）。
    metrics = list(_RAGAS_METRICS) if backend == "ragas" else list(_CUSTOM_METRICS)
    evaluation = EvaluationSettings(enabled=True, provider=backend, metrics=metrics)
    run_settings = replace(settings, evaluation=evaluation)

    # Step 3: 构造评估器（缺依赖/缺 Key 会抛出可操作错误）。
    evaluator = EvaluatorFactory.create(run_settings)

    # Step 4: 尝试构造 HybridSearch；失败仅 warning，EvalRunner 仍可评估（空检索）。
    hybrid_search = _try_create_hybrid_search(run_settings, collection)

    # Step 5: 可选 Reranker——只有配置开启时才构造，失败不影响主流程。
    reranker = None
    if run_settings.rerank.enabled:
        try:
            from src.core.query_engine.reranker import create_core_reranker

            reranker = create_core_reranker(run_settings)
        except Exception as exc:
            logger.warning("Failed to create reranker for evaluation: %s", exc)
            st.warning(f"Reranker unavailable, continuing without it: {exc}")

    # Step 6: 组装 EvalRunner（注意签名：settings, hybrid_search, evaluator,
    #         answer_overrides, reranker 均按关键字传入）。
    runner = EvalRunner(
        run_settings,
        hybrid_search=hybrid_search,
        evaluator=evaluator,
        answer_overrides=answer_overrides or None,
        reranker=reranker,
    )

    # Step 7: 执行评估并转 dict（to_dict 已把各分值 round 4）。
    report = runner.run(resolve_path(test_set_path), top_k=top_k, collection=collection)
    return report.to_dict()


def _try_create_hybrid_search(settings: Settings, collection: str) -> Any:
    """尝试构造绑定到指定 collection 的 HybridSearch。

    Args:
        settings: 已覆盖 evaluation 段的 Settings。
        collection: 目标 collection。

    Returns:
        HybridSearch 实例；构造失败返回 None（已 ``st.warning``）。

    Raises:
        无。

    Note:
        collection 通过替换 ``settings.vector_store.collection_name`` 传入；Embedding
        未配置 Key 时会在这里失败，此时评估退化为"无检索"模式。
    """
    try:
        from src.core.query_engine.hybrid_search import create_hybrid_search

        # Step 1: 覆盖 collection 后构造工厂。
        scoped = replace(
            settings,
            vector_store=replace(settings.vector_store, collection_name=collection),
        )
        return create_hybrid_search(scoped)
    except Exception as exc:
        logger.warning("Failed to create hybrid search for evaluation: %s", exc)
        st.warning(f"HybridSearch unavailable, evaluation will run without retrieval: {exc}")
        return None


def _render_aggregate_metrics(report: dict[str, Any]) -> None:
    """渲染聚合指标区（4 列 metric + caption）。

    Args:
        report: ``EvalReport.to_dict()`` 结果。

    Returns:
        None。

    Raises:
        无。

    Note:
        最多展示 4 个指标；指标不足 4 个时剩余列留空，不补造数据。
    """
    st.markdown("### 📈 Aggregate Metrics")

    metrics = report.get("aggregate_metrics")
    # Step 1: 没有指标（评估全失败）时提示。
    if not isinstance(metrics, dict) or not metrics:
        st.info("No aggregate metric in this report.")
        return

    # Step 2: 前 4 个指标铺 4 列，值统一 4 位小数。
    items = list(metrics.items())[:4]
    columns = st.columns(4)
    for column, (name, value) in zip(columns, items):
        with column:
            st.metric(str(name), f"{float(value):.4f}" if isinstance(value, (int, float)) else str(value))

    # Step 3: 评估器 / query 数 / 总耗时 caption。
    query_results = report.get("query_results") or []
    st.caption(
        f"Evaluator: `{report.get('evaluator_name') or '-'}` · "
        f"Queries: `{len(query_results)}` · "
        f"Time: `{_safe_float(report.get('total_elapsed_ms')):,.2f} ms` · "
        f"Test set: `{report.get('test_set_path') or '-'}`"
    )


def _render_query_details(report: dict[str, Any]) -> None:
    """渲染逐 query 的评估明细。

    Args:
        report: ``EvalReport.to_dict()`` 结果。

    Returns:
        None。

    Raises:
        无。单条明细字段缺失时用安全默认值。

    Note:
        每条 query 一个 expander：指标 4 列 + 检索 chunk id 代码块 + 生成答案。
    """
    query_results = report.get("query_results")
    if not isinstance(query_results, list) or not query_results:
        st.info("No per-query detail in this report.")
        return

    st.markdown("### 🔍 Query Details")
    for index, result in enumerate(query_results):
        if not isinstance(result, dict):
            continue
        query = str(result.get("query") or f"query-{index}")
        with st.expander(f"❓ {query[:60]}", expanded=(index == 0)):
            # Step 1: 该 query 的指标（最多 4 列）。
            metrics = result.get("metrics")
            if isinstance(metrics, dict) and metrics:
                columns = st.columns(4)
                for column, (name, value) in zip(columns, list(metrics.items())[:4]):
                    with column:
                        st.metric(
                            str(name),
                            f"{float(value):.4f}" if isinstance(value, (int, float)) else str(value),
                        )

            # Step 2: 检索到的 chunk id（代码块便于复制）。
            chunk_ids = result.get("retrieved_chunk_ids")
            if isinstance(chunk_ids, list) and chunk_ids:
                st.code("\n".join(str(item) for item in chunk_ids), language="text")
            else:
                st.caption("No retrieved chunk ids.")

            # Step 3: 生成答案 / 回答覆盖。
            answer = str(result.get("generated_answer") or "")
            st.markdown("**Generated Answer**")
            st.markdown(answer if answer else "_No answer generated._")

            # Step 4: 单条耗时。
            st.caption(f"Elapsed: {_safe_float(result.get('elapsed_ms')):,.2f} ms")


def _save_to_history(report: dict[str, Any]) -> None:
    """把一次评估报告追加到 JSONL 历史。

    Args:
        report: ``EvalReport.to_dict()`` 结果。

    Returns:
        None。

    Raises:
        OSError: 目录创建或文件写入失败时（调用方捕获并 warning）。

    Note:
        行结构：时间戳 + evaluator + queries + time_ms + 全部聚合指标（扁平化），
        历史表格可直接用 ``st.dataframe`` 渲染。
    """
    aggregate = report.get("aggregate_metrics")
    aggregate = aggregate if isinstance(aggregate, dict) else {}

    # Step 1: 组装历史行——时间戳用 UTC ISO-8601，与 trace 一致。
    row: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluator": report.get("evaluator_name") or "-",
        "queries": len(report.get("query_results") or []),
        "time_ms": round(_safe_float(report.get("total_elapsed_ms")), 2),
        "test_set": report.get("test_set_path") or "-",
    }
    row.update({str(key): value for key, value in aggregate.items()})

    # Step 2: 确保目录存在后以追加模式写一行。
    history_path = resolve_path(EVAL_HISTORY_PATH)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _load_history(limit: int = 10) -> list[dict[str, Any]]:
    """读取最近的评估历史。

    Args:
        limit: 最多返回条数（默认 10）。

    Returns:
        历史行 dict 列表，最新在前；文件不存在或全部坏行时返回 ``[]``。

    Raises:
        无。读取/解析异常降级为空列表。

    Note:
        坏行静默跳过（与 TraceService 同策略），保证手工编辑历史文件不会让页面白屏。
    """
    history_path = resolve_path(EVAL_HISTORY_PATH)
    if not history_path.exists():
        return []

    rows: list[dict[str, Any]] = []
    try:
        with history_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                if isinstance(payload, dict):
                    rows.append(payload)
    except OSError as exc:
        logger.debug("Failed to read evaluation history: %s", exc)
        return []

    # Step 1: 取最后 limit 条并反转成"最新在前"。
    return list(reversed(rows[-limit:]))


def _render_history() -> None:
    """渲染 Evaluation History 表格。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。无历史时给 ``st.info``。

    Note:
        只展示最近 10 次运行（规格 11.8）；列由数据行并集决定，缺失字段自动留白。
    """
    st.divider()
    st.markdown("### 📈 Evaluation History")

    rows = _load_history(limit=10)
    if not rows:
        st.info("No evaluation history yet. Run an evaluation to create `logs/eval_history.jsonl`.")
        return

    st.dataframe(rows, width="stretch", hide_index=True)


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
