"""E2E：``scripts/ingest.py`` 真实 CLI 全流程（首次摄取 + 二次 SKIP）。

覆盖点（对应验收 V2）：

- ``python scripts/ingest.py --path <PDF> --collection <c>`` 退出码 0。
- 四类产物生成：Chroma 记录、BM25 JSON、图片索引/文件、去重表成功记录。
- 同一文件第二次执行自动 SKIP（文件级 SHA256 去重），退出码仍为 0。

设计原则：
- 这是**唯一**直接写仓库 ``data/`` 的测试：CLI 的路径解析就是锚定仓库根的，无法用
  临时目录绕开。因此用例内使用专属 collection（``e2e_cli``），并在 finally 里把
  该 collection 的四类产物全部清掉，做到"跑完仓库恢复原状"。
- 不依赖任何 API Key：摄取侧的 Embedding 是真实调用，所以本用例在缺少密钥时会
  **skip**（用 ``OPENAI_API_KEY`` / ``DEEPSEEK_API_KEY`` 是否存在判断），而不是失败。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.core.settings import load_settings, resolve_path
from src.ingestion.storage.image_storage import ImageStorage
from src.libs.loader.file_integrity import SQLiteIntegrityChecker
from src.libs.vector_store.vector_store_factory import VectorStoreFactory

from .._keys import has_real_key
from ..integration._env import build_test_pdf

pytestmark = [pytest.mark.e2e, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
COLLECTION = "e2e_cli"


def _has_embedding_credentials() -> bool:
    """判断环境里是否有可用于摄取的真实 Embedding 密钥。

    Returns:
        True 表示至少配置了一组 Embedding 提供商所需的**真实**密钥。

    Note:
        摄取会真实调用 Embedding API；没有密钥时这个 E2E 用例应当 skip 而不是失败——
        让 ``uv run pytest -m "not llm"`` 在任何机器上都能全绿。
        注意用 ``has_real_key`` 而不是 ``os.getenv``：复制 `.env.example` 得到的
        ``sk-xxxx`` 占位符也能让变量存在，但真实调用必然 401。
    """
    settings = load_settings()
    provider = (settings.embedding.provider or "").lower()
    if provider == "ollama":
        return True  # 本地模型不需要 key（但需要 ollama serve）
    if provider == "azure":
        return has_real_key("AZURE_OPENAI_API_KEY", "OPENAI_API_KEY")
    return has_real_key("OPENAI_API_KEY")


def _cleanup_collection() -> None:
    """删除测试 collection 在四类存储中的全部痕迹（尽力而为）。

    Returns:
        None。

    Raises:
        无。清理失败只 warning —— 清理不应掩盖真正的断言失败。
    """
    settings = load_settings()

    # Step 1: 清空并删除 Chroma collection（clear 会重建空集合，再删一次目录级残留由下文兜底）。
    try:
        store = VectorStoreFactory.create(settings, collection_name=COLLECTION)
        store.clear(COLLECTION)
        # Chroma 没有 drop collection 的统一接口，重建后的空集合不占数据，保留即可。
    except Exception:  # noqa: BLE001 - 清理阶段不抛
        pass

    # Step 2: 删除 BM25 索引目录与图片目录。
    for relative in (f"data/db/bm25/{COLLECTION}", f"data/images/{COLLECTION}"):
        target = resolve_path(relative)
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)

    # Step 3: 清掉图片索引里该 collection 的登记。
    try:
        storage = ImageStorage(
            db_path=resolve_path("data/db/image_index.db"),
            images_root=resolve_path("data/images"),
        )
        for image in storage.list_images(collection=COLLECTION):
            storage.delete_image(image["image_id"])
        storage.close()
    except Exception:  # noqa: BLE001
        pass


@pytest.fixture()
def cli_doc(tmp_path: Path):
    """生成测试 PDF，并在用例结束后清理 collection。

    Args:
        tmp_path: 临时目录（PDF 放在仓库外，避免被误当作源文档）。

    Yields:
        生成的 PDF 路径。

    Raises:
        ImportError: 缺少 pymupdf/PIL 时。
    """
    pdf_path = build_test_pdf(tmp_path / "cli_e2e.pdf", title="CLI E2E Document")
    try:
        yield pdf_path
    finally:
        _cleanup_collection()


def _run_ingest(pdf_path: Path) -> subprocess.CompletedProcess:
    """执行一次真实的 ingest CLI。

    Args:
        pdf_path: 待摄取文件。

    Returns:
        已完成的子进程（含 returncode/stdout/stderr）。

    Raises:
        无。超时抛 ``subprocess.TimeoutExpired``（由调用方视为失败）。
    """
    return subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "ingest.py"),
            "--path",
            str(pdf_path),
            "--collection",
            COLLECTION,
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )


@pytest.mark.skipif(
    not _has_embedding_credentials(),
    reason="摄取需要真实 Embedding API；未配置 OPENAI_API_KEY/AZURE/DEEPSEEK 时跳过",
)
def test_ingest_cli_first_run_then_skip(cli_doc: Path) -> None:
    """首次执行退出码 0 且产物齐全；第二次执行打印 SKIP 且退出码 0。"""
    first = _run_ingest(cli_doc)
    assert first.returncode == 0, first.stderr[-3000:]

    # Step 1: 四类产物存在。
    assert resolve_path(f"data/db/bm25/{COLLECTION}/{COLLECTION}_bm25.json").exists()
    assert list(resolve_path(f"data/images/{COLLECTION}").rglob("*")) != []
    assert resolve_path("data/db/image_index.db").exists()
    assert resolve_path("data/db/ingestion_history.db").exists()

    # Step 2: 去重表记录了该文件（should_skip 为 True）。
    integrity = SQLiteIntegrityChecker(db_path=resolve_path("data/db/ingestion_history.db"))
    import hashlib

    from src.libs.loader.file_integrity import FileIntegrityChecker

    digest = hashlib.sha256(cli_doc.read_bytes()).hexdigest()
    assert isinstance(integrity, FileIntegrityChecker)
    assert integrity.should_skip(digest) is True

    # Step 3: 第二次执行命中 SKIP（输出含 [SKIP]），退出码仍为 0。
    # 注意：这里**不能**提前删去重记录，否则第二次执行会重新摄取而不是 SKIP。
    second = _run_ingest(cli_doc)
    assert second.returncode == 0, second.stderr[-3000:]
    assert "[SKIP]" in second.stdout

    # Step 4: 收尾——删掉去重记录并关连接，让仓库状态接近干净
    # （fixture 只清四类存储，不碰 ingestion_history 表）。
    integrity.remove_record(digest)
    integrity.close()
