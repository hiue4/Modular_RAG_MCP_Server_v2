"""从 ChromaDB 全量重建 BM25 索引（派生数据修复工具）。

为什么存在这个模块
------------------
BM25 索引是**派生数据**：它只由 chunk 正文重新计算而来，随时可以丢掉重算。但有两类场景
会让磁盘上的旧索引与查询侧不一致，进而静默毁掉稀疏召回：

1. 分词器变更（``src/core/text_tokenizer.py``）。索引侧与查询侧必须切出同一套 token，
   旧索引里的词形与新分词器产出的词形对不上，查询永远命中不到。
2. 索引文件损坏 / 与 Chroma 的 chunk 集合漂移（比如手工删过 Chroma 记录）。

重新跑一次摄取也能修好，但那要重解析 PDF、重新调用 Embedding API（花钱、慢），而 chunk
正文早已持久化在 Chroma 的 ``documents`` 列里。本脚本因此走"本地离线重建"路线：从 Chroma
分页读出 (vector_id, text, metadata) → 复用生产路径的 ``SparseEncoder`` → 用
``BM25Indexer.rebuild`` 整体替换旧索引。全程不联网、不碰 Embedding。

**关键不变量（本脚本存在的全部意义）**：摄取管线在 9.2 Step 2 把 BM25 的 ``chunk_id``
对齐为 Chroma 的向量 ID。稀疏检索先按 BM25 拿到 chunk_id，再用它到向量库回查正文；一旦
两侧 ID 不一致，结果就是"BM25 命中但取不到正文"，且**不会报错**。因此本脚本在写索引前
显式校验"统计项的 chunk_id 与 Chroma 返回的 id 一一对应"，不满足就拒绝落盘。

设计原则：
- **复用生产路径**：编码走 ``SparseEncoder().encode``（与摄取侧同一个类、同一个分词器），
  落盘走 ``BM25Indexer.rebuild``（与首次构建同一套统计与原子写逻辑）。绝不在这里手写
  倒排结构——那会立刻产生第二套格式。
- **整体替换**：``rebuild`` 语义是全量替换而非增量合并，避免"旧索引残留文档"污染 IDF。
- **只读 Chroma**：只调用 ``collection.get``，不 upsert / 不删除向量。
- **可演练**：``--dry-run`` 完整读一遍 Chroma 并报告条数，但不编码、不落盘。

注意事项：
- ``BM25Indexer`` 的索引文件是 ``data/db/bm25/{collection}/{collection}_bm25.json``；
  ``SparseRetriever`` 必须用同样的 ``default_collection`` 才能加载到它（query.py 已如此）。
- ``--all`` 需要枚举 collection，而 ``ChromaStore`` 按规格 8.9 刻意不封装
  ``list_collections``，因此这里通过 Chroma 的底层 client 枚举；这一步会顺带
  ``get_or_create`` 配置里的默认集合（Chroma 构造函数行为），属于可接受的副作用。
- 本脚本在 Windows 把 stdout/stderr 重包为 UTF-8，否则中文路径打印会抛
  ``UnicodeEncodeError``。
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 仓库根：scripts/rebuild_bm25_index.py 的上一级即仓库根。
# 必须在 import src.* 之前插入 sys.path，否则从任意 CWD 直接运行都会找不到 src 包。
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Windows 控制台默认 GBK：中文 collection 名 / 错误信息 print 会抛 UnicodeEncodeError。
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.core.network import (  # noqa: E402
    DISABLE_PROXY_ENV,
    disable_proxy_for_process,
    proxy_policy_summary,
)
from src.core.settings import (  # noqa: E402
    Settings,
    SettingsError,
    load_settings,
    resolve_path,
)
from src.core.types import Chunk  # noqa: E402
from src.ingestion.embedding.sparse_encoder import SparseEncoder  # noqa: E402
from src.ingestion.storage.bm25_indexer import BM25Indexer  # noqa: E402
from src.libs.vector_store.vector_store_factory import VectorStoreFactory  # noqa: E402
from src.observability.logger import configure_cli_logging, get_logger  # noqa: E402

# Chroma 分页批大小默认值：500 是吞吐与内存的折中（规格 13.3 的缺省值）。
DEFAULT_BATCH_SIZE = 500

# 从 Chroma 读出的一条记录：(向量 ID, 正文, 元数据)。
ChunkTriple = tuple[str, str, dict[str, Any]]


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；None 表示取 ``sys.argv[1:]``。

    Returns:
        含 ``collection`` / ``all_collections`` / ``dry_run`` / ``batch_size`` 的 Namespace。

    Raises:
        SystemExit: ``--help``、``--collection`` 与 ``--all`` 同时给出，或参数非法时。

    Note:
        ``--collection`` 与 ``--all`` 互斥：前者是"精确修一个集合"，后者是"全库巡检"，
        同时给会让"默认集合"的语义变得含糊，不如让 argparse 直接拒绝。
    """
    parser = argparse.ArgumentParser(
        prog="rebuild_bm25_index.py",
        description="从 ChromaDB 的 chunk 正文全量重建 BM25 索引（离线、不调 Embedding）。",
    )
    # 目标集合：缺省时回退 settings.vector_store.collection_name（见 main）。
    parser.add_argument(
        "--collection",
        default=None,
        help="要重建的 collection 名（默认取 settings.vector_store.collection_name）。",
    )
    # 全库巡检：枚举 Chroma 中全部 collection 逐个重建，单个失败继续。
    parser.add_argument(
        "--all",
        dest="all_collections",
        action="store_true",
        help="重建 Chroma 中所有 collection（单个失败不影响其余）。",
    )
    # 演练模式：只读 Chroma 并报告将重建多少条，不编码、不落盘。
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只统计待重建的 chunk 数量，不写 BM25 索引文件。",
    )
    # 分页批大小：大库上控制单次 Chroma get 的内存峰值。
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Chroma 分页读取批大小（默认 {DEFAULT_BATCH_SIZE}）。",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="仅本进程直连：忽略 HTTP(S)_PROXY 环境变量（不影响机器上其它应用）",
    )
    return parser.parse_args(argv)


def read_chunks_from_chroma(
    collection: Any,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[ChunkTriple]:
    """分页读取一个 Chroma collection 的全部 chunk。

    Args:
        collection: Chroma 的原生 collection 对象（``ChromaStore.collection``）。
        batch_size: 单次 ``get`` 的条数上限，正整数。

    Returns:
        ``[(vector_id, text, metadata), ...]``，顺序即 Chroma 的返回顺序（稳定）。

    Raises:
        ValueError: ``batch_size`` 不是正整数时。
        RuntimeError: collection 为空（没有任何 chunk），或底层 ``get`` 失败时。

    Note:
        空集合按错误处理而不是返回 ``[]``：本脚本的目标是"修复索引"，对空集合写一份空索引
        只会把"数据还没摄取"伪装成"重建成功"，用户更难排查。
        ``text`` 的回退链是 documents → ``metadata["text"]`` → 空串：与 ChromaStore 写入时
        的冗余策略保持一致，兼容早期只写 metadata 的数据。
    """
    # Step 1: 参数校验——batch_size=0 会让 Chroma 的 limit=0 返回空页，进而误判"空集合"。
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

    collection_name = str(getattr(collection, "name", "<unknown>"))
    triples: list[ChunkTriple] = []
    offset = 0

    # Step 2: 分页循环。每页都显式带 limit/offset，避免一次性把大 collection 拉进内存。
    while True:
        try:
            page = collection.get(
                limit=batch_size,
                offset=offset,
                include=["documents", "metadatas"],
            )
        except Exception as exc:  # noqa: BLE001 - Chroma 底层异常统一包成可读错误
            raise RuntimeError(
                f"Failed to read chunks from collection '{collection_name}' "
                f"at offset {offset}: {exc}"
            ) from exc

        # Step 3: 取本页各列。空页（ids 为空）说明已经翻到底，直接结束。
        page_ids = list(page.get("ids") or [])
        if not page_ids:
            break
        page_documents = list(page.get("documents") or [])
        page_metadatas = list(page.get("metadatas") or [])

        # Step 4: 逐条组装三元组，并对缺失列做越界保护（Chroma 各列理论等长）。
        for index, raw_id in enumerate(page_ids):
            vector_id = str(raw_id)
            metadata: dict[str, Any] = {}
            if index < len(page_metadatas) and isinstance(page_metadatas[index], dict):
                metadata = dict(page_metadatas[index])

            # Step 5: 正文优先取 documents；老数据可能只写了 metadata["text"]。
            text = ""
            if index < len(page_documents) and isinstance(page_documents[index], str):
                text = page_documents[index]
            if not text:
                fallback = metadata.get("text")
                text = fallback if isinstance(fallback, str) else ""

            triples.append((vector_id, text, metadata))

        # Step 6: 推进 offset。短页说明已经是最后一页，无需再发一次空查询。
        offset += len(page_ids)
        if len(page_ids) < batch_size:
            break

    # Step 7: 空集合是硬错误（见 docstring 的 Note）。
    if not triples:
        raise RuntimeError(
            f"Collection '{collection_name}' contains no chunks; "
            f"run scripts/ingest.py first, or check the collection name."
        )

    # Step 8: 汇总日志——大库重建时这是唯一能看到"读了多少"的地方。
    get_logger("modular-rag.cli.rebuild_bm25").info(
        "Read %d chunks from collection '%s' (batch_size=%d)",
        len(triples),
        collection_name,
        batch_size,
    )
    return triples


def _build_chunks(triples: Sequence[ChunkTriple]) -> list[Chunk]:
    """把 Chroma 三元组转换成生产用的 ``Chunk``（补齐 ``source_path`` 契约）。

    Args:
        triples: ``read_chunks_from_chroma`` 的输出。

    Returns:
        ``Chunk`` 列表，``id`` 就是 Chroma 向量 ID（维持"BM25 chunk_id == 向量 ID"不变量）。

    Raises:
        ValueError: 某条记录的 metadata 不是 dict（只可能来自被外部改坏的集合）时。

    Note:
        ``Chunk.__post_init__`` 强制要求 ``metadata["source_path"]``；Chroma 里的历史数据
        可能缺这个键（早期写入路径未补），这里补 ``"unknown"`` 而不是丢弃该 chunk——
        丢掉会让索引少一条文档，IDF 与召回都会偏，而补占位只影响引用展示。
    """
    # Step 1: 逐条构造。metadata 先复制再补键，避免修改调用方传入的 dict。
    chunks: list[Chunk] = []
    for vector_id, text, metadata in triples:
        if not isinstance(metadata, dict):
            raise ValueError(f"Chunk '{vector_id}' has non-dict metadata")
        chunk_metadata = dict(metadata)
        chunk_metadata.setdefault("source_path", "unknown")
        chunks.append(Chunk(id=vector_id, text=text, metadata=chunk_metadata))

    # Step 2: 返回顺序与输入一致——编码顺序不影响 BM25，但便于日志对账。
    return chunks


def _verify_chunk_id_alignment(
    chunks: Sequence[Chunk],
    term_stats: Sequence[dict[str, Any]],
) -> None:
    """校验编码结果的 chunk_id 与 Chroma 向量 ID 一一对应（核心不变量）。

    Args:
        chunks: 由 Chroma 记录构造的 ``Chunk`` 列表。
        term_stats: ``SparseEncoder.encode`` 的输出。

    Returns:
        None（校验通过即静默返回）。

    Raises:
        RuntimeError: 条数不一致或存在 ID 错位时——宁可拒绝写索引，也不要写出一份
            "命中但取不到正文"的索引。

    Note:
        ``SparseEncoder`` 保证"输出顺序与输入一致"，因此这里可以按下标配对；一旦这个约定
        被破坏（有人改编码器实现），本条校验会立刻失败，而不是让问题潜伏到检索期。
    """
    # Step 1: 条数必须一致——少一条就意味着某个 chunk 的正文没进索引。
    if len(chunks) != len(term_stats):
        raise RuntimeError(
            f"SparseEncoder returned {len(term_stats)} stats for {len(chunks)} chunks"
        )

    # Step 2: 逐条比对 ID；收集前 5 个错位样本用于报错，避免刷屏。
    mismatched: list[str] = []
    for chunk, stat in zip(chunks, term_stats):
        stat_id = str(stat.get("chunk_id", ""))
        if stat_id != chunk.id:
            mismatched.append(f"{chunk.id} != {stat_id}")
            if len(mismatched) >= 5:
                break
    if mismatched:
        raise RuntimeError(
            "BM25 chunk_id / Chroma vector id invariant violated: " + "; ".join(mismatched)
        )


def rebuild_collection(
    settings: Settings,
    collection: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    dry_run: bool = False,
) -> int:
    """重建单个 collection 的 BM25 索引。

    Args:
        settings: 全局配置（用于创建 ChromaStore）。
        collection: 目标 collection 名。
        batch_size: Chroma 分页批大小。
        dry_run: True 时只读取并统计，不编码、不落盘。

    Returns:
        本次参与重建的 chunk 条数。

    Raises:
        ValueError: collection 为空或 batch_size 非法时。
        RuntimeError: Chroma 读取失败、集合为空、编码结果 ID 错位、索引落盘失败时。

    Note:
        ``BM25Indexer`` 的 ``index_dir`` 必须与摄取侧完全一致
        （``data/db/bm25/{collection}``），否则重建出的索引文件不会被 ``SparseRetriever``
        加载——这是最容易犯、也最难察觉的错误（不报错，只是稀疏召回恒空）。
    """
    # Step 1: 参数校验。空 collection 会拼出 data/db/bm25/ 根目录，必须拦住。
    if not isinstance(collection, str) or not collection.strip():
        raise ValueError("collection must be a non-empty string")
    name = collection.strip()

    # Step 2: 打开 Chroma 并读取全量 chunk（只读操作）。
    vector_store = VectorStoreFactory.create(settings, collection_name=name)
    triples = read_chunks_from_chroma(vector_store.collection, batch_size=batch_size)

    index_dir = resolve_path(f"data/db/bm25/{name}")
    index_path = index_dir / f"{name}_bm25.json"

    # Step 3: dry-run 到此为止——报告规模与目标路径，不产生任何文件。
    if dry_run:
        print(
            f"[DRY-RUN] collection '{name}'：将从 {len(triples)} 条 chunk 重建 BM25 索引 "
            f"→ {index_path}"
        )
        return len(triples)

    # Step 4: 构造 Chunk 并走生产编码路径。tokenizer 变更后这里会自动用新分词器。
    chunks = _build_chunks(triples)
    term_stats = SparseEncoder().encode(chunks)

    # Step 5: 写盘前校验核心不变量，确保 BM25 的 chunk_id 仍是 Chroma 向量 ID。
    _verify_chunk_id_alignment(chunks, term_stats)

    # Step 6: 整体替换索引（rebuild == build，原子写）。索引目录随构造自动创建。
    BM25Indexer(index_dir=index_dir).rebuild(term_stats, collection=name)

    # Step 7: 报告结果。日志同时给出条数与目标文件，便于运维确认写对了位置。
    get_logger("modular-rag.cli.rebuild_bm25").info(
        "Rebuilt BM25 index: collection=%s chunks=%d path=%s",
        name,
        len(term_stats),
        index_path,
    )
    print(f"[OK] collection '{name}'：已重建 {len(term_stats)} 条 chunk 的 BM25 索引 → {index_path}")
    return len(term_stats)


def _resolve_chroma_client(vector_store: Any) -> Any:
    """从 ChromaStore 实例取出底层 Chroma client（用于枚举 collection）。

    Args:
        vector_store: ``ChromaStore`` 实例（或其鸭子类型替身）。

    Returns:
        具备 ``list_collections()`` 的 Chroma client。

    Raises:
        RuntimeError: 取不到 client，或 client 不支持 ``list_collections`` 时。

    Note:
        规格 8.9 第 8 条明确要求 ``ChromaStore`` **不封装** ``get_all`` / 集合枚举，
        因此这里只能触碰底层对象。优先用 collection 自带的 client（与 store 完全同源，
        不会触发第二个 PersistentClient），取不到再退回 store 的 ``_client``。
    """
    # Step 1: 首选 collection._client：它与当前 store 绑定的是同一个连接，最安全。
    collection = getattr(vector_store, "collection", None)
    client = getattr(collection, "_client", None)

    # Step 2: 回退到 store 自身的 _client（ChromaStore 内部持有，版本差异时的兜底）。
    if client is None:
        client = getattr(vector_store, "_client", None)

    # Step 3: 仍然取不到说明后端不是 Chroma 或版本不兼容，给出可操作的错误。
    if client is None or not callable(getattr(client, "list_collections", None)):
        raise RuntimeError(
            "Cannot enumerate collections: the underlying vector store does not expose "
            "a Chroma client with list_collections(). Use --collection instead of --all."
        )
    return client


def _list_collection_names(vector_store: Any) -> list[str]:
    """枚举 Chroma 中的全部 collection 名。

    Args:
        vector_store: 用于借出 client 的 ``ChromaStore`` 实例。

    Returns:
        升序的 collection 名列表；库里没有任何集合时返回 ``[]``。

    Raises:
        RuntimeError: 无法枚举（见 ``_resolve_chroma_client``）时。

    Note:
        不同 Chroma 版本的 ``list_collections`` 可能返回对象也可能返回名字字符串，这里统一
        归一为 ``str``；排序是为了让 ``--all`` 的输出顺序稳定、便于 diff。
    """
    # Step 1: 拿 client 并调用枚举。
    client = _resolve_chroma_client(vector_store)
    raw_collections = client.list_collections()

    # Step 2: 归一化名字——对象取 .name，字符串原样，其余 str() 兜底。
    names: list[str] = []
    for item in raw_collections:
        name = getattr(item, "name", None)
        if name is None:
            name = item.get("name") if isinstance(item, dict) else str(item)
        if name:
            names.append(str(name))

    # Step 3: 去重 + 排序，保证输出确定性。
    return sorted(set(names))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主流程：加载配置 → 确定目标集合 → 逐个重建 → 汇总退出码。

    Args:
        argv: 参数列表；None 表示取 ``sys.argv[1:]``。

    Returns:
        进程退出码：``0`` 全部重建成功（含 --all 时库里没有集合）；``1`` 部分集合失败；
        ``2`` 配置/参数错误，或目标集合全部失败。

    Raises:
        无。预期失败都被翻译成 stderr 提示 + 退出码。

    Note:
        ``--all`` 的单个集合失败只计数并继续（规格 13.3 的硬性要求）：全库巡检时一个损坏
        的集合不应该阻止其余集合被修复。
    """
    args = _parse_args(argv)
    if args.no_proxy:
        os.environ[DISABLE_PROXY_ENV] = "1"
    disable_proxy_for_process()
    log_path = configure_cli_logging("rebuild_bm25")
    log = get_logger("modular-rag.cli.rebuild_bm25")
    print(f"[INFO] 运行日志：{log_path}")
    log.info("network | %s", proxy_policy_summary())

    # Step 1: 参数互斥校验——argparse 的 group 已拦一次，这里兜住直接调用 main 的场景。
    if args.all_collections and args.collection:
        print("[ERROR] --all 与 --collection 不能同时使用。", file=sys.stderr)
        return 2

    # Step 2: batch_size 必须为正，否则 read_chunks_from_chroma 会直接抛 ValueError。
    if args.batch_size < 1:
        print(f"[ERROR] --batch-size 必须是正整数，收到 {args.batch_size}", file=sys.stderr)
        return 2

    # Step 3: 加载配置。Chroma 路径与默认集合名都来自它。
    try:
        settings: Settings = load_settings()
    except (SettingsError, OSError) as exc:
        print(f"[ERROR] 配置加载失败：{exc}", file=sys.stderr)
        return 2

    # Step 4: 确定目标集合列表。--all 走枚举，否则用显式参数或配置默认值。
    try:
        if args.all_collections:
            # 借一个 store 拿 client；构造 store 会 get_or_create 默认集合，属于已知副作用。
            probe_store = VectorStoreFactory.create(settings)
            targets = _list_collection_names(probe_store)
            if not targets:
                print("[INFO] Chroma 中没有任何 collection，无需重建。")
                return 0
            print(f"[INFO] 将重建 {len(targets)} 个 collection：{', '.join(targets)}")
        else:
            raw_target = (args.collection or settings.vector_store.collection_name).strip()
            if not raw_target:
                print("[ERROR] 无法确定 collection 名（参数与配置均为空）。", file=sys.stderr)
                return 2
            targets = [raw_target]
    except Exception as exc:  # noqa: BLE001 - 枚举失败属于环境/后端问题
        print(f"[ERROR] 枚举 collection 失败：{exc}", file=sys.stderr)
        return 2

    # Step 5: 逐个重建。--all 时任何异常都只记录并继续；单集合时异常直接映射退出码。
    succeeded: list[tuple[str, int]] = []
    failed: list[tuple[str, str]] = []
    for name in targets:
        try:
            count = rebuild_collection(
                settings,
                name,
                batch_size=args.batch_size,
                dry_run=args.dry_run,
            )
            succeeded.append((name, count))
        except Exception as exc:  # noqa: BLE001 - 单集合失败不阻断其余集合
            log.error("Failed to rebuild BM25 index for collection '%s': %s", name, exc)
            print(f"[ERROR] collection '{name}' 重建失败：{exc}", file=sys.stderr)
            failed.append((name, str(exc)))
            # 单集合模式下没有"其余集合"可继续，直接按失败汇总。
            if not args.all_collections:
                break

    # Step 6: 汇总。dry-run 与真实重建共用同一份汇总，区别只在动作描述。
    action = "将重建" if args.dry_run else "已重建"
    print("")
    print("=" * 64)
    print(f"BM25 索引{action}：成功 {len(succeeded)} 个 collection | 失败 {len(failed)} 个")
    for name, count in succeeded:
        print(f"  [OK] {name}: {count} 条 chunk")
    for name, message in failed:
        print(f"  [FAIL] {name}: {message}")
    print("=" * 64)

    # Step 7: 退出码——0 全成功；1 部分失败；2 全部失败。
    if not failed:
        return 0
    return 1 if succeeded else 2


if __name__ == "__main__":
    # 用 SystemExit 携带退出码，便于运维脚本判断是否需要人工介入。
    raise SystemExit(main())
