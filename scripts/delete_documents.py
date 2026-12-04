"""删除已摄取的文档 / 清空某个 collection 的生成数据（源 PDF 不动）。

为什么需要它
------------
测试"重新摄取 / 去重 / 删除后重建"时，必须把**生成物**（Chroma、BM25、图片库、
ingestion_history）清掉，否则：
- 同内容再摄取会被 SHA256 判为 SKIP；
- 换配置重跑会产生新旧两套向量（旧版本残留）。

Dashboard 的 Data Browser 也能删，但批量/脚本化测试用命令行更快。

设计原则：
- **默认只预览**：不传 ``--yes`` 只打印"将要删除什么"，避免手滑。
- **四存储一致**：单文档删除走 ``DocumentManager.delete_document``（跨库级联）；
  整 collection 清空时依次清 Chroma / BM25 / 图片 / 去重表 / 图片索引。
- **绝不碰源文件**：只删 ``data/`` 与 SQLite 记录，``documents/`` 里的 PDF 原样保留。

注意事项：
- 删除单文档后，BM25 里可能残留该文档的 postings（规格 9.6.2 的已知边界：按 doc_id
  前缀匹配不到向量 ID）。需要彻底干净时加 ``--rebuild-bm25``。
- ``--purge-collection`` 会删掉整个 collection 的全部文档，不可恢复。
- 退出码：0 成功/预览；1 部分失败；2 参数或配置错误。
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

# 以 `python scripts/xxx.py` 直接运行时，sys.path[0] 是 scripts/，必须手动把仓库根
# 放进搜索路径，否则 `import src...` 会失败（与其它 CLI 保持一致）。
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Windows 控制台默认 GBK：中文路径/提示需要 UTF-8，避免乱码与 UnicodeEncodeError。
if sys.platform == "win32":  # pragma: no cover - 平台相关
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.core.settings import SettingsError, load_settings, resolve_path  # noqa: E402


def _build_manager(collection: str):
    """按当前配置组装四存储与 DocumentManager。

    Args:
        collection: 目标 collection 名。

    Returns:
        ``DocumentManager`` 实例。

    Raises:
        RuntimeError: 任一存储初始化失败时（原样冒泡给调用方）。
        SettingsError: 配置非法时。
    """
    from src.ingestion.document_manager import DocumentManager
    from src.ingestion.storage.bm25_indexer import BM25Indexer
    from src.ingestion.storage.image_storage import ImageStorage
    from src.libs.loader.file_integrity import SQLiteIntegrityChecker
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    settings = load_settings()
    # Step 1: 向量库绑定目标 collection（DataService 也走同一套工厂）。
    chroma = VectorStoreFactory.create(settings, collection_name=collection)
    # Step 2: 其余三个存储用与摄取完全一致的路径。
    bm25 = BM25Indexer(index_dir=resolve_path(f"data/db/bm25/{collection}"))
    images = ImageStorage(
        db_path=resolve_path("data/db/image_index.db"),
        images_root=resolve_path("data/images"),
    )
    integrity = SQLiteIntegrityChecker(db_path=resolve_path("data/db/ingestion_history.db"))
    return DocumentManager(chroma, bm25, images, integrity)


def _list_documents(collection: str) -> int:
    """列出某个 collection 下已摄取的文档。

    Args:
        collection: collection 名。

    Returns:
        退出码（0 成功）。

    Raises:
        无。异常转成 stderr 提示与退出码 1。

    Note:
        只读：不会修改任何数据。
    """
    try:
        manager = _build_manager(collection)
        documents = manager.list_documents(collection)
    except Exception as exc:  # noqa: BLE001 - CLI 边界统一转可读错误
        print(f"[ERROR] 读取文档列表失败：{exc}", file=sys.stderr)
        return 1

    print(f"collection={collection} | 文档数={len(documents)}")
    print(f"{'source_path':<70} {'chunks':>6} {'images':>6}  source_hash")
    print("-" * 110)
    for document in documents:
        print(
            f"{document.source_path:<70} {document.chunk_count:>6} "
            f"{document.image_count:>6}  {document.source_hash[:16]}"
        )
    return 0


def _delete_paths(collection: str, paths: Sequence[str], assume_yes: bool) -> int:
    """按源文件路径删除文档（四存储级联）。

    Args:
        collection: collection 名。
        paths: 源文件路径列表（相对路径按仓库根解析）。
        assume_yes: False 时只打印计划、不执行。

    Returns:
        退出码：0 全部成功/预览；1 有失败。

    Raises:
        无。
    """
    manager = _build_manager(collection)
    failures = 0

    for raw in paths:
        path = resolve_path(raw)
        print(f"\n[目标] {path}")
        if not assume_yes:
            print("  [预览] 将删除（全部是生成物，源 PDF 不动）：")
            print("         - Chroma 里的分块向量")
            print("         - BM25 倒排索引 postings")
            print("         - data/images 下的图片副本")
            print("         - image_index.db 图片记录")
            print("         - ingestion_history.db 去重记录（删后该 PDF 可重新摄取）")
            continue

        result = manager.delete_document(str(path), collection=collection)
        status = "OK" if result.success else "PARTIAL/FAILED"
        print(
            f"  [{status}] chunks={result.chunks_deleted} images={result.images_deleted} "
            f"bm25_removed={result.bm25_removed} integrity_removed={result.integrity_removed}"
        )
        print(f"  [保留] 源 PDF 未删除：{path}")
        for error in result.errors:
            print(f"  [ERR] {error}")
        if not result.success:
            failures += 1

    if not assume_yes:
        print("\n[预览] 未做任何修改。确认无误后加 --yes 执行。")
    return 1 if failures else 0


def _purge_collection(collection: str, assume_yes: bool) -> int:
    """清空一个 collection 的全部生成数据。

    Args:
        collection: collection 名。
        assume_yes: False 时只打印计划、不执行。

    Returns:
        退出码：0 成功/预览；1 有步骤失败。

    Raises:
        无。

    Note:
        顺序：先逐文档走 DocumentManager 级联删除，再清空目录与集合本身，
        最后可选重建 BM25。这样即使某篇文档删除失败，其余文档仍会被清掉。
    """
    bm25_dir = resolve_path(f"data/db/bm25/{collection}")
    images_dir = resolve_path(f"data/images/{collection}")

    print(f"[目标] collection={collection}")
    print("  将删除：该集合的全部文档（Chroma/BM25/图片/去重记录）、")
    print(f"         目录 {bm25_dir} 与 {images_dir}")

    if not assume_yes:
        print("\n[预览] 未做任何修改。确认无误后加 --yes 执行。")
        return 0

    failures = 0
    try:
        manager = _build_manager(collection)
        documents = manager.list_documents(collection)
        for document in documents:
            result = manager.delete_document(
                document.source_path, collection=collection, source_hash=document.source_hash
            )
            if not result.success:
                failures += 1
                print(f"  [WARN] {Path(document.source_path).name}: {'; '.join(result.errors)}")
        print(f"  已删除文档 {len(documents) - failures}/{len(documents)}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"  [ERROR] 逐文档删除失败：{exc}", file=sys.stderr)

    # 目录兜底：清掉残留文件（BM25 JSON / 图片）。
    for directory in (bm25_dir, images_dir):
        if directory.exists():
            shutil.rmtree(directory, ignore_errors=True)
            print(f"  已删除目录 {directory}")

    # 向量集合：clear 会删除并重建同名空集合。
    try:
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        store = VectorStoreFactory.create(load_settings(), collection_name=collection)
        store.clear(collection)
        print(f"  已清空 Chroma collection '{collection}'")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"  [ERROR] 清空 Chroma 失败：{exc}", file=sys.stderr)

    return 1 if failures else 0


def _rebuild_bm25(collection: str) -> None:
    """调用既有的重建脚本，保证 BM25 与 Chroma 一致。

    Args:
        collection: collection 名。

    Returns:
        None。

    Raises:
        无。重建失败只打印提示，不影响删除结果。

    Note:
        子进程调用而不是 import：复用 CLI 的参数校验与退出码，避免两套实现分叉。
    """
    print(f"\n[重建 BM25] collection={collection}")
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "rebuild_bm25_index.py"),
            "--collection",
            collection,
        ],
        cwd=str(REPO_ROOT),
        check=False,
    )
    if completed.returncode != 0:
        print("[WARN] BM25 重建未成功，后续稀疏检索可能缺少该集合的数据。", file=sys.stderr)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；None 表示读取命令行。

    Returns:
        Namespace。

    Raises:
        SystemExit: 参数非法时由 argparse 抛出（退出码 2）。
    """
    parser = argparse.ArgumentParser(
        description="删除已摄取的文档或清空 collection（只删生成物，不动源 PDF）"
    )
    parser.add_argument("--collection", "-c", default="default", help="目标 collection（默认 default）")
    parser.add_argument("--list", action="store_true", help="只列出文档，不删除")
    parser.add_argument(
        "--path",
        "-p",
        action="append",
        default=[],
        metavar="PDF",
        help="要删除的源文件路径，可重复指定（相对路径按仓库根解析）",
    )
    parser.add_argument("--purge-collection", action="store_true", help="清空该 collection 的全部数据")
    parser.add_argument("--rebuild-bm25", action="store_true", help="删除后重建 BM25（修复残留 postings）")
    parser.add_argument("--yes", action="store_true", help="确认执行（不加只预览）")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """脚本入口。

    Args:
        argv: 参数列表；None 表示读取命令行。

    Returns:
        0 成功/预览；1 部分失败；2 参数或配置错误。

    Raises:
        无。预期错误都翻译成 stderr 提示与退出码。

    Example:
        >>> main(["--list"])  # doctest: +SKIP
        0
    """
    args = _parse_args(argv)

    # Step 1: 参数互斥/必填校验。
    if not (args.list or args.path or args.purge_collection):
        print(
            "[ERROR] 至少指定一个动作：--list / --path <PDF> / --purge-collection",
            file=sys.stderr,
        )
        return 2
    if args.list and (args.path or args.purge_collection):
        print("[ERROR] --list 不能与删除动作同时使用。", file=sys.stderr)
        return 2

    # Step 2: 配置必须在加载期就合法，否则后面构造存储会报更难懂的错。
    try:
        load_settings()
    except (SettingsError, OSError) as exc:
        print(f"[ERROR] 配置加载失败：{exc}", file=sys.stderr)
        return 2

    # Step 3: 分派动作。
    try:
        if args.list:
            return _list_documents(args.collection)
        if args.purge_collection:
            code = _purge_collection(args.collection, args.yes)
        else:
            code = _delete_paths(args.collection, args.path, args.yes)
    except Exception as exc:  # noqa: BLE001 - CLI 边界
        print(f"[ERROR] 操作失败：{exc}", file=sys.stderr)
        return 1

    # Step 4: 可选的 BM25 重建（只有真正执行了删除才需要）。
    if args.rebuild_bm25 and args.yes and code == 0:
        _rebuild_bm25(args.collection)

    return code


if __name__ == "__main__":
    raise SystemExit(main())
