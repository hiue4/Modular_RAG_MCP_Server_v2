"""CLI 评估入口：在 golden test set 上跑一轮检索质量评估并打印报告。

为什么存在这个模块
------------------
评估（11.8 / 12.x）平时只在 Streamlit 面板里用，但"模型/参数改动前后差了多少"是典型的
批处理问题：需要能进 CI、能把结果存成 JSON 做对比、能在没有浏览器的机器上跑。本脚本因此
只做三件事：装配评估器与检索器、调用 ``EvalRunner.run``、把 ``EvalReport`` 渲染成人读报告
（或 ``--json`` 直出结构化结果）。

设计原则：
- **评估器与检索解耦**：``--no-search`` 时注入 :class:`_MockChunkSearch`，用合成 chunk
  替代真实检索——它验证的是"评估器 + EvalRunner 能不能跑通打分链路"，不需要向量库、BM25
  或任何 API Key；同时仍满足评估器"chunk 列表非空"的输入校验。
- **失败不阻断**：除 ``--no-search`` 外的检索装配失败只 warning 并继续，评估器仍会输出
  逐 query 的明细（只是 ``retrieved_chunk_ids`` 为空）——配置不全时也能先跑通管线。
- **机器可读优先**：``--json`` 输出 ``report.to_dict()``，且 stdout 只允许出现这一份 JSON，
  所有告警一律走 stderr（logging），便于 ``jq`` / 脚本消费。
- **零硬依赖**：评估器由 ``EvaluatorFactory`` 按配置路由；provider 关闭时退化为
  ``NoneEvaluator``，此时报告指标为空但流程完整。

注意事项：
- 默认 golden 文件是 ``tests/fixtures/golden_test_set.json``；文件缺失或 JSON 非法属于
  用户配置问题，退出码为 2。
- ``--json`` 与人类可读输出互斥：一旦指定 ``--json``，终端不会再有表头/条形图。
- 本脚本在 Windows 把 stdout/stderr 重包为 UTF-8，否则中文 query 打印会抛
  ``UnicodeEncodeError``。
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 仓库根：scripts/evaluate.py 的上一级即仓库根。必须赶在 import src.* 之前插入 sys.path，
# 否则从任意 CWD 直接运行都会 ModuleNotFoundError: No module named 'src'。
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Windows 控制台默认 GBK：中文 query / 指标名 print 会抛 UnicodeEncodeError。
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.core.network import (  # noqa: E402
    DISABLE_PROXY_ENV,
    disable_proxy_for_process,
    proxy_policy_summary,
)
from src.core.query_engine.dense_retriever import create_dense_retriever  # noqa: E402
from src.core.query_engine.hybrid_search import (  # noqa: E402
    HybridSearch,
    create_hybrid_search,
)
from src.core.query_engine.query_processor import create_query_processor  # noqa: E402
from src.core.query_engine.sparse_retriever import SparseRetriever  # noqa: E402
from src.core.settings import (  # noqa: E402
    Settings,
    SettingsError,
    load_settings,
    resolve_path,
)
from src.core.types import RetrievalResult  # noqa: E402
from src.ingestion.storage.bm25_indexer import BM25Indexer  # noqa: E402
from src.libs.embedding.embedding_factory import EmbeddingFactory  # noqa: E402
from src.libs.evaluator.evaluator_factory import EvaluatorFactory  # noqa: E402
from src.libs.vector_store.vector_store_factory import VectorStoreFactory  # noqa: E402
from src.observability.evaluation.eval_runner import EvalReport, EvalRunner  # noqa: E402
from src.observability.logger import configure_cli_logging, get_logger  # noqa: E402

# 默认测试集：与 11.8 的 Evaluation Panel 使用同一个常量值，保证两处评估口径一致。
DEFAULT_TEST_SET = "tests/fixtures/golden_test_set.json"

# 默认集合名：与 ingest.py / query.py 保持一致。不能用 settings.vector_store.collection_name：
# 摄取 CLI 的缺省集合是 "default"，两者不一致时"刚摄取完就跑评估"会得到 0 条召回。
DEFAULT_COLLECTION = "default"

# 条形图宽度（字符数）：20 格足够分辨 5% 的差异，又不会在 80 列终端里换行。
BAR_WIDTH = 20


class _UnavailableDenseRetriever:
    """稠密路装配失败时的占位检索器（让评估退化为 BM25 单路而不是无检索）。

    职责：
        评估器需要"有检索结果"才能算 hit_rate/mrr。Embedding 客户端不可用（没配 API Key）
        时，若直接给 ``create_hybrid_search`` 传 ``dense_retriever=None``，工厂会把它理解
        为"未注入"并再次创建稠密检索器，结果整条装配失败、评估退化成空 chunk。本占位类
        让稠密路"存在但失败"，HybridSearch 才能按设计降级到 BM25 单路。

    设计原则：
        - 最小契约：只有 ``provider_name`` 与 ``retrieve``。
        - 失败可解释：每次调用都把真实原因抛进 ``dense_error``，日志里能看出缺什么。

    Attributes:
        provider_name: 固定 ``"unavailable"``。
        reason: 装配失败原因（异常类型 + 消息）。

    Example:
        >>> stub = _UnavailableDenseRetriever("missing API key")  # doctest: +SKIP
        >>> stub.retrieve(query="q", top_k=1, filters=None)  # doctest: +SKIP
        Traceback (most recent call last):
        RuntimeError: missing API key
    """

    # 固定标签：trace 的 dense provider 字段会显示它，便于区分"环境缺依赖"与"真的没命中"。
    provider_name = "unavailable"

    def __init__(self, reason: str) -> None:
        """保存装配失败原因。

        Args:
            reason: 失败原因文本。

        Returns:
            None。

        Raises:
            无。
        """
        self.reason = reason

    def retrieve(self, **kwargs: Any) -> list[Any]:
        """模拟一次必然失败的稠密检索。

        Args:
            **kwargs: 与 ``DenseRetriever.retrieve`` 同名的参数（本实现不使用）。

        Returns:
            从不返回（必定抛错）。

        Raises:
            RuntimeError: 永远抛出，消息包含装配失败原因。
        """
        # 抛给 HybridSearch 的故障隔离边界，由它转成 dense_error 并降级到稀疏路。
        raise RuntimeError(f"稠密检索不可用：{self.reason}")


class _MockChunkSearch:
    """``--no-search`` 时替代真实检索器的合成检索器（mock chunk 来源）。

    职责：
        评估器（Custom / Ragas）普遍要求 ``retrieved_chunks`` 非空，而 ``--no-search`` 的
        目的正是"不连向量库、只验证评估器打分链路"。本类为每条 query 合成固定数量的 chunk，
        让 EvalRunner → evaluator.evaluate 真正跑到打分逻辑，而不是每个用例都因"空 chunk"
        失败。``EvalRunner`` 只要求注入对象暴露可调用的 ``search(...)``，因此无需继承
        HybridSearch。

    设计原则：
        - **确定性**：同一 query 每次返回同样的 ID 与文本，报告可重复对比。
        - **不喂标准答案**：文本是占位说明而非 ``reference_answer``——否则评估器会"看到"
          答案，指标虚高，失去"只测链路"的意义。
        - **零依赖**：不读向量库、不调模型，连 Embedding 客户端都不需要。

    Attributes:
        chunk_count: 每条 query 合成的 chunk 条数（固定 2，足够让指标有多条候选）。
        source_path: 写进 metadata 的占位来源，便于一眼认出这是 mock 数据。

    Example:
        >>> mock = _MockChunkSearch()
        >>> results = mock.search("RAG 是什么", top_k=10)
        >>> len(results)
        2
        >>> results[0].metadata["source_path"]
        'mock://golden_test_set.json'
    """

    def __init__(self, chunk_count: int = 2) -> None:
        """保存 mock 规模。

        Args:
            chunk_count: 每条 query 返回的 chunk 数；必须为正整数。

        Returns:
            None。

        Raises:
            ValueError: ``chunk_count`` 不是正整数时。

        Note:
            默认 2 条：既能让 hit_rate/mrr 有"命中与未命中"的区分空间，又不会伪造出一个
            看起来很可观的召回。
        """
        if isinstance(chunk_count, bool) or not isinstance(chunk_count, int) or chunk_count < 1:
            raise ValueError("chunk_count must be a positive integer")
        self.chunk_count = chunk_count
        # 占位来源：报告 / trace 里看到它就说明本次是 --no-search 的 mock 链路。
        self.source_path = "mock://golden_test_set.json"

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: Any = None,
        trace: Any = None,
        return_details: bool = False,
    ) -> list[RetrievalResult]:
        """按 query 合成一组 ``RetrievalResult``（保持与 HybridSearch.search 相似的签名）。

        Args:
            query: 查询串；仅用于合成 ID / 文本，不做任何解析或检索。
            top_k: 请求条数；None 表示使用 ``chunk_count``。
            filters: 兼容 EvalRunner 的调用形态；本实现忽略。
            trace: 兼容参数；本实现不写 trace（无真实阶段可记）。
            return_details: 兼容参数；本实现始终返回裸列表。

        Returns:
            长度为 ``min(top_k or chunk_count, chunk_count)`` 的 ``RetrievalResult`` 列表，
            score 依次递减（模拟"越靠前越相关"）。

        Raises:
            ValueError: ``query`` 为空或 ``top_k`` 非正整数时。

        Note:
            ID 由 query 文本派生（``mock::{query}::{i}``）：不同 query 的 chunk 不会互相
            串味，同一 query 反复运行结果完全一致。
        """
        # Step 1: 参数校验。空 query 在真实链路上也会被拒绝，mock 不应放宽标准。
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        effective_top_k = self.chunk_count if top_k is None else top_k
        if isinstance(effective_top_k, bool) or not isinstance(effective_top_k, int):
            raise ValueError("top_k must be a positive integer")
        if effective_top_k < 1:
            raise ValueError("top_k must be a positive integer")

        # Step 2: 合成 chunk。文本带 query 前缀，仅为让报告可读，不参与任何相似度计算。
        limit = min(effective_top_k, self.chunk_count)
        results: list[RetrievalResult] = []
        for index in range(limit):
            results.append(
                RetrievalResult(
                    chunk_id=f"mock::{query[:32]}::{index}",
                    score=round(1.0 - index * 0.1, 4),
                    text=f"[mock] 与查询「{query}」相关的占位内容片段 {index}。",
                    metadata={
                        "source_path": self.source_path,
                        "chunk_index": index,
                        "page_num": index + 1,
                    },
                )
            )

        # Step 3: 忽略 filters/trace/return_details（本对象只服务 --no-search 的自检场景）。
        return results


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；None 表示取 ``sys.argv[1:]``。

    Returns:
        含 ``test_set`` / ``collection`` / ``top_k`` / ``json_output`` / ``no_search``
        五个属性的 Namespace。

    Raises:
        SystemExit: ``--help`` 或参数非法时由 argparse 抛出（退出码 2）。

    Note:
        ``--json`` 的目的地字段名用 ``json_output``：``json`` 是模块名，作为属性名会盖住
        模块引用，容易在后续维护中写出 ``args.json.dumps`` 这类难查的 bug。
    """
    parser = argparse.ArgumentParser(
        prog="evaluate.py",
        description="在 golden test set 上评估检索/评估链路。",
    )
    # 测试集路径：相对路径经 resolve_path 锚定仓库根，与 Dashboard 面板的解析规则一致。
    parser.add_argument(
        "--test-set",
        default=DEFAULT_TEST_SET,
        help=f"golden test set 路径（默认 {DEFAULT_TEST_SET}）。",
    )
    # 集合限定：None 表示不额外限定（检索器自身绑定默认 collection）。
    parser.add_argument(
        "--collection",
        default=None,
        help="只在该 collection 上评估（默认使用检索器绑定的集合）。",
    )
    # 每条 query 保留的 chunk 数：与 MCP 工具的默认 top_k 对齐，保证评估口径贴近线上。
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="每条 query 保留的 chunk 数（默认 10）。",
    )
    # 结构化输出：CI 里直接管道给 jq，或在两次运行之间 diff。
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="以 JSON 打印 report.to_dict()（stdout 只输出这一份 JSON）。",
    )
    # 跳过检索：用合成 mock chunk 只验证评估器打分链路（不需要向量库/API Key）。
    parser.add_argument(
        "--no-search",
        action="store_true",
        help="跳过真实检索，用合成 mock chunk 验证评估器链路。",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="仅本进程直连：忽略 HTTP(S)_PROXY 环境变量（不影响机器上其它应用）",
    )
    return parser.parse_args(argv)


def _format_bar(value: float) -> str:
    """把 [0, 1] 的指标值渲染成 20 格条形图。

    Args:
        value: 指标值。理论上在 [0, 1]，越界值会被夹紧到该区间。

    Returns:
        恰好 20 个字符的字符串：已填充格为 ``█``，空白格为 ``░``。

    Raises:
        无。非数值输入不会被传进来（调用方来自 ``Dict[str, float]``），但仍用 float() 兜底。

    Note:
        必须先夹紧再乘：自定义评估器给出 1.5 或 -0.2 时，直接按原值算会得到超过 20 格或
        负数个 ``░``——后者在 Python 里是合法的空字符串乘法，会静默画出错误长度的条形图。
    """
    # Step 1: 夹紧到 [0, 1]；NaN 也归为 0（NaN 与任何数比较都是 False，两个 min/max 都能兜住）。
    clamped = float(value)
    if clamped != clamped:  # NaN 自检：NaN 不参与任何大小比较，必须显式处理
        clamped = 0.0
    clamped = max(0.0, min(1.0, clamped))

    # Step 2: 计算填充格数，并补齐剩余空白格（两者之和恒等于 BAR_WIDTH）。
    filled = int(clamped * BAR_WIDTH)
    return "█" * filled + "░" * (BAR_WIDTH - filled)


def _build_hybrid_search(settings: Settings, collection: str | None) -> HybridSearch | None:
    """按 CLI 参数装配 HybridSearch（失败返回 None，让评估降级为"无检索"）。

    Args:
        settings: 已加载的全局配置。
        collection: 目标 collection；None 表示 ``"default"``（与摄取 CLI 一致）。

    Returns:
        装配完成的 :class:`HybridSearch`；任何一步失败都返回 None。

    Raises:
        无。所有异常都被捕获并转成 warning——评估是离线批处理，不应因为检索不可用而中止。

    Note:
        与 ``query.py`` 的 ``_build_components`` 保持同一套装配顺序，唯一区别是这里**不**
        建精排器（``--top-k`` 已经是最终条数，再加精排会让评估口径偏离配置）。
        稠密路缺密钥时同样降级为 BM25 单路。
    """
    log = get_logger("modular-rag.cli.evaluate")

    # Step 1: 决定绑定的 collection：显式参数优先，否则用 "default"（与 ingest.py 对齐）。
    effective_collection = (collection or DEFAULT_COLLECTION).strip()
    if not effective_collection:
        log.warning("collection 名为空，回退到默认集合 '%s'", DEFAULT_COLLECTION)
        effective_collection = DEFAULT_COLLECTION

    try:
        # Step 2: 向量库（按 collection 绑定）。它同时服务稠密检索与 BM25 的正文回查。
        vector_store = VectorStoreFactory.create(settings, collection_name=effective_collection)

        # Step 3: 稠密路——Embedding 缺密钥时用占位实现，交由 HybridSearch 走单路降级。
        dense_retriever: Any
        try:
            embedding_client = EmbeddingFactory.create(settings)
            dense_retriever = create_dense_retriever(
                settings,
                embedding_client=embedding_client,
                vector_store=vector_store,
            )
        except Exception as exc:  # noqa: BLE001 - 缺密钥/网络配置错误统一降级
            reason = f"{type(exc).__name__}: {exc}"
            log.warning("稠密检索不可用，评估将只使用 BM25 单路：%s", reason)
            # 不能传 None：工厂会把 None 当成"未注入"并重建，导致整条装配失败。
            dense_retriever = _UnavailableDenseRetriever(reason)

        # Step 4: 稀疏路。索引目录与 default_collection 都必须对齐摄取侧，否则恒为空召回。
        bm25_index_dir = resolve_path(f"data/db/bm25/{effective_collection}")
        sparse_retriever = SparseRetriever(
            settings=settings,
            bm25_indexer=BM25Indexer(index_dir=bm25_index_dir),
            vector_store=vector_store,
            default_collection=effective_collection,
        )

        # Step 5: 编排器；query_processor 用工厂默认实现，保证查询解析与线上一致。
        return create_hybrid_search(
            settings,
            query_processor=create_query_processor(),
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
        )
    except Exception as exc:  # noqa: BLE001 - 装配失败只降级，不阻断评估
        log.warning("HybridSearch 装配失败，评估将以无检索模式继续：%s", exc)
        return None


def _print_report(report: EvalReport) -> None:
    """把人读版评估报告打印到 stdout。

    Args:
        report: ``EvalRunner.run`` 返回的评估报告。

    Returns:
        None（只写 stdout）。

    Raises:
        无。空指标、空明细都按"无数据"渲染，不会索引越界。

    Note:
        先聚合后明细：读者通常先看"整体 hit_rate 是多少"，再决定要不要下钻到某条 query。
        条形图只对 [0, 1] 的指标有意义（hit_rate / mrr / faithfulness 都满足）。
    """
    # Step 1: 报告头——评估器名、测试集与规模，三者决定这份报告能不能与上次对比。
    print("=" * 68)
    print(f"评估器  : {report.evaluator_name}")
    print(f"测试集  : {report.test_set_path}")
    print(f"查询数  : {len(report.query_results)}    总耗时: {report.total_elapsed_ms:.1f} ms")
    print("-" * 68)

    # Step 2: 聚合指标 + 条形图。指标名左对齐，保证多行条形图起点一致。
    print("聚合指标：")
    if report.aggregate_metrics:
        for name in sorted(report.aggregate_metrics):
            value = report.aggregate_metrics[name]
            print(f"  {name:<24} {_format_bar(value)} {value:.4f}")
    else:
        print("  （无指标：评估器未返回任何分数，请检查 evaluation.enabled / provider 配置）")

    # Step 3: 逐 query 明细——定位"哪条问题掉分"的唯一入口。
    print("-" * 68)
    print("逐条明细：")
    for index, query_result in enumerate(report.query_results, 1):
        print(f"  [{index}] {query_result.query}")
        print(
            f"      检索到 {len(query_result.retrieved_chunk_ids)} 条 | "
            f"耗时 {query_result.elapsed_ms:.1f} ms"
        )
        if query_result.metrics:
            metrics_text = "  ".join(
                f"{name}={value:.4f}" for name, value in sorted(query_result.metrics.items())
            )
            print(f"      指标: {metrics_text}")
        else:
            print("      指标: （空，评估失败或评估器已关闭）")

        # Step 4: 回答只给前 120 字符：目标是比较"答得对不对"，全文会淹没有效信息。
        answer = " ".join(str(query_result.generated_answer or "").split())
        if answer:
            print(f"      回答(前 120 字): {answer[:120]}")

    # Step 5: 结尾分隔线，让报告在长日志里边界清晰。
    print("=" * 68)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主流程：加载配置 → 创建评估器 → 可选装配检索 → 评估 → 输出。

    Args:
        argv: 参数列表；None 表示取 ``sys.argv[1:]``。

    Returns:
        进程退出码：``0`` 评估完成（含空指标）；``1`` 评估过程中抛出运行期错误；
        ``2`` 配置/测试集/评估器/参数错误（用户需要改输入）。

    Raises:
        无。所有异常都被翻译成 stderr 提示 + 退出码。

    Note:
        ``--json`` 模式下 stdout 只允许出现 JSON：任何进度/告警都必须走 logging（stderr），
        否则下游 ``json.loads`` 会直接失败。
    """
    args = _parse_args(argv)
    if args.no_proxy:
        os.environ[DISABLE_PROXY_ENV] = "1"
    disable_proxy_for_process()
    log_path = configure_cli_logging("evaluate")
    log = get_logger("modular-rag.cli.evaluate")
    print(f"[INFO] 运行日志：{log_path}")
    log.info("network | %s", proxy_policy_summary())

    # Step 1: 参数预检——top_k 非正会让 EvalRunner 抛 ValueError，提前拒绝更清楚。
    if args.top_k < 1:
        print(f"[ERROR] --top-k 必须是正整数，收到 {args.top_k}", file=sys.stderr)
        return 2

    # Step 2: 加载配置。评估器与检索器都依赖它，配置错就没有继续的意义。
    try:
        settings: Settings = load_settings()
    except (SettingsError, OSError) as exc:
        print(f"[ERROR] 配置加载失败：{exc}", file=sys.stderr)
        return 2

    # Step 3: 创建评估器。provider 未注册 / 缺 ragas 依赖都会在这里抛 ValueError。
    try:
        evaluator = EvaluatorFactory.create(settings)
    except Exception as exc:  # noqa: BLE001 - 评估器创建失败属于配置问题
        print(f"[ERROR] 评估器创建失败：{exc}", file=sys.stderr)
        return 2

    # Step 4: 关闭状态的评估器只会返回空指标——必须提示，否则用户会误以为"全 0 分"。
    if type(evaluator).__name__ == "NoneEvaluator":
        log.warning(
            "当前评估器为 NoneEvaluator（evaluation.enabled=false 或 provider=none），"
            "本次报告不会包含任何指标。请在 config/settings.yaml 打开 evaluation.enabled。"
        )

    # Step 5: 可选装配检索器。--no-search 时用 mock chunk，EvalRunner 无需向量库即可跑通。
    hybrid_search: Any
    if args.no_search:
        mock_search = _MockChunkSearch()
        log.info(
            "--no-search 已指定：使用 %d 条合成 mock chunk，跳过真实检索。",
            mock_search.chunk_count,
        )
        hybrid_search = mock_search
    else:
        hybrid_search = _build_hybrid_search(settings, args.collection)
        if hybrid_search is None:
            log.warning("检索器不可用，本次评估将在无检索结果的情况下进行。")

    # Step 6: 组装 EvalRunner。不注入 reranker：CLI 的 top_k 就是最终条数，避免双重截断。
    runner = EvalRunner(settings, hybrid_search=hybrid_search, evaluator=evaluator)

    # Step 7: 跑评估。测试集问题（缺失/非法 JSON/空集）归为输入错误（2），其余归运行失败（1）。
    try:
        report = runner.run(args.test_set, top_k=args.top_k, collection=args.collection)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] 评估输入非法：{exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"[ERROR] 读取测试集失败：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - 评估过程中的运行期错误
        log.exception("Evaluation failed")
        print(f"[ERROR] 评估失败：{exc}", file=sys.stderr)
        return 1

    # Step 8: 输出。--json 时 stdout 只放 JSON（ensure_ascii=False 保留中文可读性）。
    if args.json_output:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_report(report)

    # Step 9: 评估跑完即成功——指标高低是数据结论，不是命令失败。
    return 0


if __name__ == "__main__":
    # 用 SystemExit 携带退出码，便于 CI 判定评估是否成功执行。
    raise SystemExit(main())
