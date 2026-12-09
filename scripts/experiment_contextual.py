"""上下文感知检索的 A/B 实验：把已有 chunk 加前缀重建一份向量库，对比召回效果。

为什么单独写一个脚本，而不是直接重跑摄取
----------------------------------------
重跑摄取会重新走 refine / enrich / caption（一次约 ¥2 和 5 分钟），但这里的实验变量
**只有"有没有上下文前缀"**。为了做干净的单变量对照，本脚本复用已有的 chunk 正文，
只做「加前缀 → 重新向量化 → 写入新 collection」，其余条件完全不变。

得到的结果可以直接用 ``benchmark_retrieval.py`` 对两个 collection 各跑一次，
并且**必须共用同一个 query 缓存文件**（``--query-cache``），否则两次问的问题不同，
指标不可比。

用法
----
    # 1) 用规则前缀（零成本，先验证管线）
    uv run python scripts/experiment_contextual.py --mode rule

    # 2) 用 LLM 前缀（每块一次调用，结果有缓存，重跑免费）
    uv run python scripts/experiment_contextual.py --mode llm --limit 200

    # 3) 两个 collection 用同一批问题跑基准
    uv run python scripts/benchmark_retrieval.py --collection default    --query-cache data/benchmark/queries_ab.json --skip-rerank
    uv run python scripts/benchmark_retrieval.py --collection ctx_default --query-cache data/benchmark/queries_ab.json --skip-rerank

设计说明
--------
- **chunk id 保持不变**：新 collection 与旧 collection 的 id 一一对应，这样基准脚本里的
  gold chunk id 在两边都成立，指标才可比；
- **只改正文，不改元数据语义**：额外写入 ``context_prefix`` 字段，方便事后检查；
- **元数据清洗**：Chroma 只接受标量，列表/字典一律 JSON 序列化后写入。

注意事项：
- 本脚本只写新 collection，**不动原有数据**；
- 想删掉实验结果：``scripts/delete_documents.py --purge-collection --collection ctx_default --yes``。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if sys.platform == "win32":  # pragma: no cover - 平台相关
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.core.settings import SettingsError, load_settings  # noqa: E402
from src.core.types import Chunk  # noqa: E402
from src.ingestion.transform.contextualizer import Contextualizer  # noqa: E402
from src.observability.logger import configure_cli_logging, get_logger  # noqa: E402

logger = get_logger("experiment")

# 每批向量化的文本数：与摄取侧 batch_size 保持一致，避免触发网关单请求上限。
EMBED_BATCH = 32


def _load_source_chunks(collection: str) -> list[dict[str, Any]]:
    """按文档顺序读出源 collection 的全部 chunk。

    Args:
        collection: 源 collection 名。

    Returns:
        ``[{"id","text","metadata"}]``，按 ``(source_path, chunk_index)`` 升序。

    Raises:
        RuntimeError: 读取失败或 collection 为空时。

    Note:
        必须排序：上下文前缀依赖"前后邻居"，乱序会让前缀描述错位。
    """
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    settings = load_settings()
    store = VectorStoreFactory.create(settings, collection_name=collection)
    payload = store.collection.get(include=["documents", "metadatas"])
    ids = payload.get("ids") or []
    documents = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []
    if not ids:
        raise RuntimeError(f"collection '{collection}' is empty")

    rows: list[dict[str, Any]] = []
    for index, chunk_id in enumerate(ids):
        rows.append(
            {
                "id": str(chunk_id),
                "text": str(documents[index] if index < len(documents) else ""),
                "metadata": dict(metadatas[index] or {}) if index < len(metadatas) else {},
            }
        )
    rows.sort(
        key=lambda row: (
            str(row["metadata"].get("source_path", "")),
            int(row["metadata"].get("chunk_index") or 0),
        )
    )
    return rows


def _document_groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """按 source_path 分组（保持组内顺序）。

    Args:
        rows: 已排序的 chunk 行。

    Returns:
        ``{source_path: [rows...]}``；组的插入顺序即文档在语料中的顺序。
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = str(row["metadata"].get("source_path", ""))
        groups.setdefault(key, []).append(row)
    return groups


def _clean_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """把元数据清洗成 Chroma 可接受的标量字典。

    Args:
        metadata: 原始元数据。

    Returns:
        只含 str/int/float/bool 的字典；None 被丢弃，列表/字典被 JSON 序列化。

    Raises:
        无。
    """
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[str(key)] = value
        else:
            try:
                cleaned[str(key)] = json.dumps(value, ensure_ascii=False)
            except (TypeError, ValueError):
                cleaned[str(key)] = str(value)
    return cleaned


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；None 表示读取命令行。

    Returns:
        Namespace。

    Raises:
        SystemExit: 参数非法时。
    """
    parser = argparse.ArgumentParser(description="上下文感知检索 A/B：把已有 chunk 加前缀重建向量库")
    parser.add_argument("--collection", "-c", default="default", help="源 collection")
    parser.add_argument("--target", default=None, help="目标 collection（默认 ctx_<源>）")
    parser.add_argument("--mode", choices=("rule", "llm"), default="rule", help="前缀生成模式")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个文档（0=全部）")
    parser.add_argument("--no-proxy", action="store_true", help="本进程直连")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """脚本入口。

    Args:
        argv: 参数列表；None 表示读取命令行。

    Returns:
        0 成功；1 运行失败；2 参数/配置错误。

    Raises:
        无。预期错误翻译成 stderr + 退出码。

    Example:
        >>> main(["--mode", "rule"])  # doctest: +SKIP
        0
    """
    args = _parse_args(argv)
    log_path = configure_cli_logging("experiment")
    logger.info("运行日志：%s", log_path)
    if args.no_proxy:
        from src.core.network import disable_proxy_for_process, proxy_policy_summary

        disable_proxy_for_process()
        logger.info("network | %s", proxy_policy_summary())

    try:
        settings = load_settings()
    except (SettingsError, OSError) as exc:
        print(f"[ERROR] 配置加载失败：{exc}", file=sys.stderr)
        return 2

    try:
        rows = _load_source_chunks(args.collection)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    groups = _document_groups(rows)
    documents = list(groups.items())
    if args.limit > 0:
        documents = documents[: args.limit]
    logger.info(
        "Loaded %d chunk(s) from %d document(s) (processing %d)",
        len(rows),
        len(groups),
        len(documents),
    )

    # Step 1: 构造启用状态的分词器——直接复用生产实现，保证 A/B 与线上同一套逻辑。
    ingestion = settings.ingestion
    assert ingestion is not None
    config = dict(ingestion.contextual_retrieval or {})
    config.update({"enabled": True, "mode": args.mode})
    contextualizer = Contextualizer(replace(settings, ingestion=replace(ingestion, contextual_retrieval=config)))

    # Step 2: 逐文档加前缀（按文档分批，前缀才能用到正确的邻居与标题）。
    prefixed: list[dict[str, Any]] = []
    total_prefixed = 0
    for path, group in documents:
        chunks = [
            Chunk(
                id=row["id"],
                text=row["text"],
                metadata=row["metadata"],
                source_ref=str(row["metadata"].get("source_ref", "")),
            )
            for row in group
        ]
        title = str(group[0]["metadata"].get("title") or Path(path).stem)
        contextualizer.transform(chunks, title=title)
        for chunk in chunks:
            if chunk.metadata.get("context_prefix"):
                total_prefixed += 1
            prefixed.append({"id": chunk.id, "text": chunk.text, "metadata": chunk.metadata})
        logger.info("[%s] prefixed %d chunk(s)", Path(path).name[:40], len(group))

    # Step 3: 向量化（只做 embedding，不重跑 refine/enrich/caption）。
    from src.libs.embedding import EmbeddingFactory
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    target = args.target or f"ctx_{args.collection}"
    embedder = EmbeddingFactory.create(settings)
    store = VectorStoreFactory.create(settings, collection_name=target)
    # 先清空目标集合，保证实验可重复（否则残留旧向量会污染结果）。
    try:
        store.clear(target)
    except Exception as exc:  # noqa: BLE001 - 首次创建时无可清空，忽略
        logger.debug("Clear collection skipped: %s", exc)

    written = 0
    for start in range(0, len(prefixed), EMBED_BATCH):
        batch = prefixed[start : start + EMBED_BATCH]
        vectors = embedder.embed([row["text"] for row in batch])
        store.collection.upsert(
            ids=[row["id"] for row in batch],
            documents=[row["text"] for row in batch],
            metadatas=[_clean_metadata(row["metadata"]) for row in batch],
            embeddings=vectors,
        )
        written += len(batch)
        logger.info("[progress] embedded+upserted %d/%d", written, len(prefixed))

    # Step 4: 重建 BM25 索引——否则稀疏路永远为空，hybrid 对比会失真。
    from src.core.settings import resolve_path
    from src.ingestion.embedding.sparse_encoder import SparseEncoder
    from src.ingestion.storage.bm25_indexer import BM25Indexer

    sparse_encoder = SparseEncoder()
    stats = sparse_encoder.encode(
        [
            Chunk(id=row["id"], text=row["text"], metadata=row["metadata"], source_ref="")
            for row in prefixed
        ]
    )
    bm25 = BM25Indexer(index_dir=resolve_path(f"data/db/bm25/{target}"))
    bm25.build(stats, target)
    logger.info("BM25 index rebuilt for %s: %d docs", target, len(stats))

    avg_gain = sum(len(r["metadata"].get("context_prefix", "")) for r in prefixed) / max(len(prefixed), 1)
    print("\n" + "=" * 70)
    print(f"上下文前缀实验完成 | mode={args.mode}")
    print(f"  源 collection    : {args.collection}（{len(rows)} chunk）")
    print(f"  目标 collection  : {target}（{written} chunk）")
    print(f"  已加前缀         : {total_prefixed}/{len(prefixed)}")
    print(f"  平均前缀长度     : {avg_gain:.0f} 字符")
    print(f"  BM25 索引        : data/db/bm25/{target}")
    print("  下一步：用同一个 --query-cache 分别对两个 collection 跑 benchmark_retrieval.py")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
