"""检索质量基准：recall@k / MRR / nDCG@k + 延迟压测 + 消融对比。

为什么要这个脚本
----------------
简历和验收都需要**可复现的检索质量数字**，但"感觉搜得挺准"不是数字。
本脚本用一个**合成标注集**把检索效果量化下来：

1. 从现有索引里抽样 chunk；
2. 让 LLM 为每个 chunk 生成一条"只能靠这段内容回答"的自然语言问题；
3. 把该 chunk 的 id 作为唯一正确答案（ground truth）；
4. 跑四组配置，算 recall@5 / MRR / nDCG@10，并测每组的延迟分位数。

四组配置（消融）：
    dense-only     只用向量召回
    sparse-only    只用 BM25
    hybrid         双路召回 + RRF 融合
    hybrid+rerank  在上面基础上加 LLM 精排

重要说明（务必如实标注）
------------------------
这是**合成标注集**，不是人工标注集：
- 问题由 LLM 从 chunk 反向生成，与原文措辞相近，因此指标**偏乐观**；
- 结论只适合做"相对比较"（四组之间谁更好），不适合当作绝对检索质量；
- 对外引用时必须写"合成标注集"，否则一旦被追问标注流程就会露。

成本
----
默认 50 条 query：
- 生成问题 50 次 LLM 调用 + 精排 50 次 LLM 调用；
- 向量化 ~100 次（每次几十 token）；
- 实测成本约 ¥0.3–0.6（DeepSeek Flash，thinking 已关闭）。

生成的问题会缓存到 ``data/benchmark/queries_<collection>.json``，重跑不重复付费；
加 ``--regenerate`` 才会重新生成。

用法
----
    uv run python scripts/benchmark_retrieval.py --limit 50
    uv run python scripts/benchmark_retrieval.py --limit 20 --collection default --no-proxy
    uv run python scripts/benchmark_retrieval.py --skip-rerank     # 不测精排，省 LLM 调用
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

# 以 `python scripts/xxx.py` 运行时 sys.path[0] 是 scripts/，必须把仓库根加进来。
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Windows 控制台默认 GBK：中文输出需要 UTF-8，否则出现乱码或 UnicodeEncodeError。
# 只在作为脚本直接运行时重包 stdio：模块级重包会破坏 pytest 的 capture（读写已关闭的临时文件）。
def _ensure_utf8_stdio() -> None:
    """把 stdout/stderr 重包为 UTF-8（仅 Windows 且仅 CLI 入口调用）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。

    Note:
        被单元测试 import 时**不会**执行，避免干扰 pytest 的输出捕获。
    """
    if sys.platform != "win32":  # pragma: no cover - 平台相关
        return
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.core.network import disable_proxy_for_process, proxy_policy_summary  # noqa: E402
from src.core.query_engine.dense_retriever import create_dense_retriever  # noqa: E402
from src.core.query_engine.fusion import RRFFusion  # noqa: E402
from src.core.query_engine.hybrid_search import (  # noqa: E402
    HybridSearch,
    HybridSearchConfig,
)
from src.core.query_engine.reranker import create_core_reranker  # noqa: E402
from src.core.query_engine.sparse_retriever import create_sparse_retriever  # noqa: E402
from src.core.settings import SettingsError, load_settings, resolve_path  # noqa: E402
from src.observability.logger import configure_cli_logging, get_logger  # noqa: E402

logger = get_logger("benchmark")

# 默认抽样条数：50 条足以看出组间差异，成本控制在 1 元以内。
DEFAULT_LIMIT = 50

# 指标截断位置：recall@5 看"前 5 条能否命中"，nDCG@10 看排序质量。
RECALL_K = 5
NDCG_K = 10

# 缓存目录（已被 .gitignore 覆盖）。
BENCHMARK_DIR = "data/benchmark"

# 生成问题时使用的提示词：要求只输出一句自然语言问题，避免模型输出解释。
_QUERY_GEN_PROMPT = """下面是一段技术文档的正文。请基于它生成**一个**中文问题，要求：

1. 问题必须**只能**依靠这段正文回答；
2. 像真实用户提问，不要照抄原句，不要出现"这段文字""本文"等指代；
3. 只输出问题本身，不要编号、不要解释、不要引号。

正文：
{text}

问题："""


def _load_chunks(settings: Any, collection: str) -> list[dict[str, Any]]:
    """从向量库读出全部 chunk（id / 正文 / 元数据）。

    Args:
        settings: 全量配置（用于定位 Chroma 目录）。
        collection: collection 名。

    Returns:
        形如 ``[{"id":..., "text":..., "metadata":...}, ...]`` 的列表。

    Raises:
        RuntimeError: collection 不存在或读取失败时（附带原始异常信息）。

    Note:
        必须通过 ``VectorStoreFactory`` 取 collection，而不是自己 ``chromadb.PersistentClient``：
        Chroma 对同一持久化目录只允许一个 client，且两处 settings 不一致会直接抛
        "An instance of Chroma already exists with different settings"。
    """
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    try:
        store = VectorStoreFactory.create(settings, collection_name=collection)
        payload = store.collection.get(include=["documents", "metadatas"])
    except Exception as exc:  # noqa: BLE001 - CLI 边界统一转可读错误
        raise RuntimeError(f"Failed to load collection '{collection}': {exc}") from exc

    ids = payload.get("ids") or []
    documents = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []
    chunks: list[dict[str, Any]] = []
    for index, chunk_id in enumerate(ids):
        text = documents[index] if index < len(documents) else ""
        metadata = metadatas[index] if index < len(metadatas) else {}
        if text and str(text).strip():
            chunks.append({"id": str(chunk_id), "text": str(text), "metadata": metadata or {}})
    return chunks


def _sample_chunks(chunks: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    """按固定随机种子抽样，保证多次运行选到同一批 chunk。

    Args:
        chunks: 全部候选 chunk。
        limit: 抽样条数（超过总数时取全部）。
        seed: 随机种子。

    Returns:
        抽样后的 chunk 列表（保持原顺序）。

    Raises:
        无。
    """
    if limit >= len(chunks):
        return list(chunks)
    rng = random.Random(seed)
    picked = sorted(rng.sample(range(len(chunks)), limit))
    return [chunks[index] for index in picked]


def _generate_queries(
    settings: Any,
    samples: list[dict[str, Any]],
    cache_path: Path,
    regenerate: bool,
) -> list[dict[str, Any]]:
    """为抽样 chunk 生成合成问题（带磁盘缓存）。

    Args:
        settings: 全量配置（构造 LLM 用）。
        samples: 抽中的 chunk 列表。
        cache_path: 缓存文件路径。
        regenerate: True 时忽略缓存重新生成。

    Returns:
        形如 ``[{"query":..., "gold_id":..., "gold_doc":...}, ...]`` 的列表。

    Raises:
        RuntimeError: LLM 客户端构造失败时。

    Note:
        单条生成失败不中断整体：该条被跳过并记 warning，最终条数可能少于抽样数。
    """
    if cache_path.exists() and not regenerate:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        logger.info("Reusing %d cached queries from %s", len(cached), cache_path)
        return cached

    from src.libs.llm import LLMFactory, Message

    try:
        llm = LLMFactory.create(settings)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to create LLM client for query generation: {exc}") from exc

    generated: list[dict[str, Any]] = []
    for position, sample in enumerate(samples, start=1):
        # 只截前 1200 字符：足够让模型理解主题，又不浪费输入 token。
        prompt = _QUERY_GEN_PROMPT.replace("{text}", sample["text"][:1200])
        try:
            response = llm.chat([Message(role="user", content=prompt)])
        except Exception as exc:  # noqa: BLE001 - 单条失败不影响整体
            logger.warning("Query generation failed for %s: %s", sample["id"], exc)
            continue
        question = str(getattr(response, "content", "") or "").strip().strip('"').strip()
        if not question or len(question) > 300:
            logger.warning("Query generation produced unusable text for %s", sample["id"])
            continue
        generated.append(
            {
                "query": question,
                "gold_id": sample["id"],
                "gold_doc": str(sample["metadata"].get("source_path", "")),
            }
        )
        if position % 10 == 0:
            logger.info("[progress] generated %d/%d queries", position, len(samples))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(generated, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Generated %d queries, cached to %s", len(generated), cache_path)
    return generated


def _build_search(settings: Any, collection: str, config: HybridSearchConfig) -> HybridSearch:
    """按配置组装一个 HybridSearch 实例。

    Args:
        settings: 全量配置。
        collection: 目标 collection（稀疏检索需要）。
        config: 运行参数（决定开启哪几路）。

    Returns:
        可直接调用 ``search`` 的 HybridSearch。

    Raises:
        RuntimeError: 检索器构造失败时。

    Note:
        稠密与稀疏检索器都只构造一次并复用，避免每条 query 重建客户端。

        三个**必须**写对的细节（写错会导致检索静默为空）：
        - ``vector_store`` 要绑定到目标 collection：``settings.vector_store.collection_name``
          只是默认值（本仓库为 ``knowledge_hub``），而实际数据的 collection 由摄取时的
          ``--collection`` 决定；
        - 稀疏路 ``index_dir`` 要指到 ``data/db/bm25/{collection}``，与摄取侧写盘路径一致；
        - 稀疏路 ``default_collection`` 要显式传 collection，否则会去找
          ``default_bm25.json``。
    """
    from src.core.query_engine.query_processor import QueryProcessor
    from src.ingestion.storage.bm25_indexer import BM25Indexer
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    store = VectorStoreFactory.create(settings, collection_name=collection)
    dense = create_dense_retriever(settings, vector_store=store)
    bm25_dir = resolve_path(f"data/db/bm25/{collection}")
    sparse = create_sparse_retriever(
        settings,
        bm25_indexer=BM25Indexer(index_dir=bm25_dir),
        vector_store=store,
        index_dir=str(bm25_dir),
        default_collection=collection,
    )
    fusion = RRFFusion(k=settings.retrieval.rrf_k)
    # QueryProcessor 必须显式注入：缺省时 HybridSearch 退化为"按空格切词"，
    # 中文查询会被当成一个整串关键词，BM25 必然召回为空。
    return HybridSearch(
        query_processor=QueryProcessor(),
        dense_retriever=dense,
        sparse_retriever=sparse,
        fusion=fusion,
        config=config,
    )


def _rank_of(ranked_ids: list[str], gold_id: str) -> int | None:
    """返回 gold 在排序列表中的 1 基名次。

    Args:
        ranked_ids: 按相关性降序排列的 chunk id。
        gold_id: 正确答案的 chunk id。

    Returns:
        命中时返回 1..N 的名次；未命中返回 None。

    Raises:
        无。
    """
    for position, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id == gold_id:
            return position
    return None


def _score_query(ranked: list[Any], gold_id: str, gold_doc: str) -> dict[str, float]:
    """计算单条 query 的四个指标。

    Args:
        ranked: 检索结果列表（元素需有 ``chunk_id`` 与 ``metadata``）。
        gold_id: 正确答案 chunk id。
        gold_doc: 正确答案所属文档路径（用于文档级命中率）。

    Returns:
        含 ``recall5`` / ``rr`` / ``ndcg10`` / ``doc_hit`` 的字典（均为 0/1 或浮点）。

    Raises:
        无。

    Note:
        ``ndcg10`` 按"单条相关文档"化简为 ``1 / log2(rank + 1)``；
        这对"一个问题只有一个标准答案"的设定是精确的，不是近似。
    """
    ranked_ids = [str(getattr(item, "chunk_id", "")) for item in ranked]
    rank = _rank_of(ranked_ids, gold_id)

    recall5 = 1.0 if rank is not None and rank <= RECALL_K else 0.0
    reciprocal = 1.0 / rank if rank is not None else 0.0
    if rank is not None and rank <= NDCG_K:
        ndcg = 1.0 / math.log2(rank + 1)
    else:
        ndcg = 0.0
    doc_hit = 0.0
    for item in ranked:
        metadata = getattr(item, "metadata", None) or {}
        if str(metadata.get("source_path", "")) == gold_doc:
            doc_hit = 1.0
            break
    return {"recall5": recall5, "rr": reciprocal, "ndcg10": ndcg, "doc_hit": doc_hit}


def _run_config(
    name: str,
    search: HybridSearch,
    queries: list[dict[str, Any]],
    top_k: int,
    reranker: Any | None = None,
) -> dict[str, Any]:
    """跑完一组配置下的全部 query，返回指标汇总与延迟分布。

    Args:
        name: 配置名（用于报告）。
        search: 已组装的检索器。
        queries: 合成 query 列表。
        top_k: 每条 query 取回的结果数。
        reranker: 可选精排器；None 表示不做精排。

    Returns:
        含 ``name`` / ``queries`` / ``recall5`` / ``mrr`` / ``ndcg10`` /
        ``doc_hit`` / ``latency_ms`` / ``failures`` 的字典。

    Raises:
        无。单条 query 异常被计入 ``failures``，不中断整体。
    """
    scores: list[dict[str, float]] = []
    latencies: list[float] = []
    failures = 0

    for item in queries:
        started = time.monotonic()
        try:
            results = search.search(item["query"], top_k=top_k)
            if reranker is not None:
                results = reranker.rerank(item["query"], results, top_k=top_k).results
        except Exception as exc:  # noqa: BLE001 - 单条失败不影响整体指标
            failures += 1
            logger.warning("[%s] query failed: %s", name, exc)
            continue
        latencies.append((time.monotonic() - started) * 1000.0)
        scores.append(_score_query(results, item["gold_id"], item["gold_doc"]))

    if not scores:
        return {
            "name": name,
            "queries": 0,
            "recall5": 0.0,
            "mrr": 0.0,
            "ndcg10": 0.0,
            "doc_hit": 0.0,
            "latency_ms": {"p50": 0.0, "p95": 0.0, "mean": 0.0},
            "failures": failures,
        }

    latencies.sort()
    return {
        "name": name,
        "queries": len(scores),
        "recall5": statistics.mean(s["recall5"] for s in scores),
        "mrr": statistics.mean(s["rr"] for s in scores),
        "ndcg10": statistics.mean(s["ndcg10"] for s in scores),
        "doc_hit": statistics.mean(s["doc_hit"] for s in scores),
        "latency_ms": {
            "p50": latencies[len(latencies) // 2],
            "p95": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))],
            "mean": statistics.mean(latencies),
        },
        "failures": failures,
    }


def _run_config_multi(
    name: str,
    search: Any,
    queries: list[dict[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    """跑多查询配置（``MultiQuerySearch.search`` 的签名与 ``HybridSearch`` 一致）。

    Args:
        name: 配置名。
        search: ``MultiQuerySearch`` 实例。
        queries: 合成 query 列表。
        top_k: 每条 query 取回条数。

    Returns:
        与 :func:`_run_config` 同结构的指标字典。

    Raises:
        无。单条失败计入 ``failures``。

    Note:
        单独写一个函数而不是给 ``_run_config`` 加分支：多查询属于另一层编排
        （变体扩展 + 跨变体融合），分开描述比挤在一个函数里清楚。
    """
    scores: list[dict[str, float]] = []
    latencies: list[float] = []
    failures = 0

    for item in queries:
        started = time.monotonic()
        try:
            results = search.search(item["query"], top_k=top_k)
        except Exception as exc:  # noqa: BLE001 - 单条失败不影响整体指标
            failures += 1
            logger.warning("[%s] query failed: %s", name, exc)
            continue
        latencies.append((time.monotonic() - started) * 1000.0)
        scores.append(_score_query(results, item["gold_id"], item["gold_doc"]))

    if not scores:
        return {
            "name": name,
            "queries": 0,
            "recall5": 0.0,
            "mrr": 0.0,
            "ndcg10": 0.0,
            "doc_hit": 0.0,
            "latency_ms": {"p50": 0.0, "p95": 0.0, "mean": 0.0},
            "failures": failures,
        }

    latencies.sort()
    return {
        "name": name,
        "queries": len(scores),
        "recall5": statistics.mean(s["recall5"] for s in scores),
        "mrr": statistics.mean(s["rr"] for s in scores),
        "ndcg10": statistics.mean(s["ndcg10"] for s in scores),
        "doc_hit": statistics.mean(s["doc_hit"] for s in scores),
        "latency_ms": {
            "p50": latencies[len(latencies) // 2],
            "p95": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))],
            "mean": statistics.mean(latencies),
        },
        "failures": failures,
    }


def _render_markdown(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    """把结果渲染成 Markdown 报告。

    Args:
        rows: 每组配置的指标字典列表。
        meta: 元信息（collection / query 数 / 语料 chunk 数 / 时间等）。

    Returns:
        完整 Markdown 文本。

    Raises:
        无。
    """
    lines: list[str] = []
    lines.append("# 检索质量基准（合成标注集）\n")
    lines.append(f"- 生成时间：{meta['generated_at']}")
    lines.append(f"- collection：`{meta['collection']}`")
    lines.append(f"- 语料规模：{meta['chunks']} 个 chunk / {meta['docs']} 篇文档")
    lines.append(f"- 评估集：{meta['queries']} 条**合成** query（LLM 从 chunk 反向生成）")
    lines.append(f"- 每条取回：top-{meta['top_k']}\n")
    lines.append("> 说明：合成 query 与原文措辞相近，指标偏乐观；")
    lines.append("> 结论适合做配置间的**相对比较**，不代表绝对检索质量。\n")

    lines.append("## 消融结果\n")
    lines.append("| 配置 | recall@5 | MRR | nDCG@10 | 文档级命中 | P50 (ms) | P95 (ms) | 失败 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['recall5'] * 100:.1f}% | {row['mrr']:.3f} | "
            f"{row['ndcg10']:.3f} | {row['doc_hit'] * 100:.1f}% | "
            f"{row['latency_ms']['p50']:.0f} | {row['latency_ms']['p95']:.0f} | {row['failures']} |"
        )

    # 与 dense-only 的差值：这就是"混合检索带来了多少提升"的直接证据。
    baseline = next((row for row in rows if row["name"] == "dense-only"), None)
    if baseline is not None and len(rows) > 1:
        lines.append("\n## 相对 dense-only 的增益\n")
        lines.append("| 配置 | recall@5 变化 | MRR 变化 | nDCG@10 变化 |")
        lines.append("|---|---|---|---|")
        for row in rows:
            if row is baseline:
                continue
            lines.append(
                f"| {row['name']} | {(row['recall5'] - baseline['recall5']) * 100:+.1f} pt | "
                f"{row['mrr'] - baseline['mrr']:+.3f} | {row['ndcg10'] - baseline['ndcg10']:+.3f} |"
            )
    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；None 表示读取命令行。

    Returns:
        Namespace。

    Raises:
        SystemExit: 参数非法时由 argparse 抛出。
    """
    parser = argparse.ArgumentParser(description="检索质量基准：recall@k / MRR / nDCG@k + 消融")
    parser.add_argument("--collection", "-c", default="default", help="目标 collection")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="合成 query 条数")
    parser.add_argument("--top-k", type=int, default=10, help="每条 query 取回结果数")
    parser.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    parser.add_argument("--skip-rerank", action="store_true", help="不测精排（省 LLM 调用）")
    parser.add_argument(
        "--skip-multi-query", action="store_true", help="不测多查询（省 LLM 调用）"
    )
    parser.add_argument(
        "--multi-query-mode",
        choices=("llm", "rule"),
        default="llm",
        help="多查询的改写模式（rule 零成本，llm 效果更好）",
    )
    parser.add_argument("--regenerate", action="store_true", help="忽略缓存重新生成 query")
    parser.add_argument(
        "--query-cache",
        default=None,
        help="指定 query 缓存文件（A/B 对比两个 collection 时必须共用，保证问的是同一批问题）",
    )
    parser.add_argument("--no-proxy", action="store_true", help="本进程直连，不走系统代理")
    parser.add_argument("--json-out", default=None, help="指标 JSON 输出路径")
    parser.add_argument("--md-out", default="docs/benchmark.md", help="Markdown 报告输出路径")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """脚本入口。

    Args:
        argv: 参数列表；None 表示读取命令行。

    Returns:
        0 成功；1 运行期失败；2 参数或配置错误。

    Raises:
        无。预期错误都翻译成 stderr 提示与退出码。

    Example:
        >>> main(["--limit", "10"])  # doctest: +SKIP
        0
    """
    args = _parse_args(argv)
    if args.limit <= 0 or args.top_k <= 0:
        print("[ERROR] --limit 与 --top-k 必须是正整数", file=sys.stderr)
        return 2

    log_path = configure_cli_logging("benchmark")
    logger.info("运行日志：%s", log_path)
    if args.no_proxy:
        disable_proxy_for_process()
        logger.info("network | %s", proxy_policy_summary())

    try:
        settings = load_settings()
    except (SettingsError, OSError) as exc:
        print(f"[ERROR] 配置加载失败：{exc}", file=sys.stderr)
        return 2

    try:
        chunks = _load_chunks(settings, args.collection)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    if not chunks:
        print(f"[ERROR] collection '{args.collection}' 里没有可用 chunk", file=sys.stderr)
        return 1
    docs = {str(c["metadata"].get("source_path", "")) for c in chunks}
    logger.info("Corpus: %d chunks / %d documents", len(chunks), len(docs))

    samples = _sample_chunks(chunks, args.limit, args.seed)
    cache_path = resolve_path(
        args.query_cache or f"{BENCHMARK_DIR}/queries_{args.collection}.json"
    )
    try:
        queries = _generate_queries(settings, samples, cache_path, args.regenerate)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    if not queries:
        print("[ERROR] 没有生成任何可用 query", file=sys.stderr)
        return 1

    # Step 1: 组装四组配置。稠密/稀疏检索器在各组内复用同一实例。
    dense_only = _build_search(
        settings,
        args.collection,
        HybridSearchConfig(enable_dense=True, enable_sparse=False, fusion_top_k=args.top_k),
    )
    sparse_only = _build_search(
        settings,
        args.collection,
        HybridSearchConfig(enable_dense=False, enable_sparse=True, fusion_top_k=args.top_k),
    )
    hybrid = _build_search(
        settings,
        args.collection,
        HybridSearchConfig(enable_dense=True, enable_sparse=True, fusion_top_k=args.top_k),
    )

    rows: list[dict[str, Any]] = []
    logger.info("Running dense-only ...")
    rows.append(_run_config("dense-only", dense_only, queries, args.top_k))
    logger.info("Running sparse-only ...")
    rows.append(_run_config("sparse-only", sparse_only, queries, args.top_k))
    logger.info("Running hybrid (RRF) ...")
    rows.append(_run_config("hybrid", hybrid, queries, args.top_k))

    if not args.skip_rerank:
        try:
            from src.libs.reranker.llm_reranker import LLMReranker

            rerank_settings = replace(settings.rerank, enabled=True, provider="llm", top_k=args.top_k)
            reranker = create_core_reranker(
                replace(settings, rerank=rerank_settings),
                reranker=LLMReranker(settings),
            )
            logger.info("Running hybrid + rerank (LLM) ...")
            rows.append(_run_config("hybrid+rerank", hybrid, queries, args.top_k, reranker=reranker))
        except Exception as exc:  # noqa: BLE001 - 精排失败不影响前三组结果
            logger.error("Rerank ablation skipped: %s", exc)

    if not args.skip_multi_query:
        try:
            from src.core.query_engine.multi_query import MultiQuerySearch
            from src.core.query_engine.query_rewriter import QueryRewriter

            mq_config = dict(settings.retrieval.multi_query or {})
            mq_config.update({"enabled": True, "mode": args.multi_query_mode})
            mq_settings = replace(
                settings, retrieval=replace(settings.retrieval, multi_query=mq_config)
            )
            multi = MultiQuerySearch(hybrid, QueryRewriter(mq_settings))
            logger.info("Running hybrid + multi-query (%s) ...", args.multi_query_mode)
            rows.append(
                _run_config_multi(
                    f"hybrid+multi({args.multi_query_mode})", multi, queries, args.top_k
                )
            )
        except Exception as exc:  # noqa: BLE001 - 多查询失败不影响已有结果
            logger.error("Multi-query ablation skipped: %s", exc)

    # Step 2: 输出报告。
    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "collection": args.collection,
        "chunks": len(chunks),
        "docs": len(docs),
        "queries": len(queries),
        "top_k": args.top_k,
    }
    markdown = _render_markdown(rows, meta)
    md_path = resolve_path(args.md_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown, encoding="utf-8")

    json_path = resolve_path(args.json_out or f"{BENCHMARK_DIR}/results_{args.collection}.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Step 3: 控制台摘要。
    print("\n" + "=" * 78)
    print(f"检索质量基准 | collection={args.collection} | {len(queries)} 条合成 query")
    print("-" * 78)
    print(f"{'配置':<16}{'recall@5':>10}{'MRR':>8}{'nDCG@10':>10}{'P50(ms)':>10}{'P95(ms)':>10}")
    for row in rows:
        print(
            f"{row['name']:<16}{row['recall5'] * 100:>9.1f}%{row['mrr']:>8.3f}"
            f"{row['ndcg10']:>10.3f}{row['latency_ms']['p50']:>10.0f}{row['latency_ms']['p95']:>10.0f}"
        )
    print("-" * 78)
    print(f"报告：{md_path}")
    print(f"数据：{json_path}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    _ensure_utf8_stdio()
    raise SystemExit(main())
