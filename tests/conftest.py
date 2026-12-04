"""pytest 全局配置与共享 fixture。

为什么需要它
------------
项目以 `src.` 作为绝对导入前缀（例如 ``from src.core.types import Chunk``），这要求
仓库根在 ``sys.path`` 上。测试可能从任意工作目录运行（IDE、`uv run pytest`、CI），
因此这里在导入期把仓库根插到 ``sys.path`` 最前面，而不是依赖 ``PYTHONPATH`` 或
``pip install -e .`` 的副作用。

设计原则：
- **不 mock 全局**：fixture 只提供路径与轻量构造器，具体 mock 由各测试文件自己声明，
  避免"某个测试偷偷改了全局状态导致另一个测试变绿"。
- **不依赖真实密钥**：这里不读 ``config/settings.yaml`` 里的 provider 密钥，单元测试
  必须能在没有任何 API Key 的机器上跑通。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# 让 `import src...` 在任何 CWD 下都成立。
# conftest.py 位于 <repo>/tests/，因此 parents[1] 就是仓库根。
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    """仓库根目录的绝对路径。

    Returns:
        ``<repo>`` 的 ``Path``，已 resolve。

    Note:
        session 级：路径是常量，没必要每个测试重算。
    """
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def config_dir(project_root: Path) -> Path:
    """``<repo>/config`` 目录。

    Args:
        project_root: 由同文件 fixture 注入。

    Returns:
        config 目录的 ``Path``。

    Raises:
        pytest.skip: 目录不存在时跳过依赖它的测试（只可能在极端裁剪的检出中出现）。
    """
    path = project_root / "config"
    if not path.exists():  # pragma: no cover - 仓库结构完整时不会触发
        pytest.skip(f"config directory not found: {path}")
    return path


@pytest.fixture(scope="session")
def sample_documents_dir(project_root: Path) -> Path:
    """``<repo>/tests/fixtures/sample_documents`` 目录（测试用 PDF 的落点）。

    Args:
        project_root: 由同文件 fixture 注入。

    Returns:
        sample_documents 目录的 ``Path``。

    Note:
        目录可能为空（fixture PDF 由脚本生成）；依赖真实 PDF 的测试应自行不存在则 skip。
    """
    return project_root / "tests" / "fixtures" / "sample_documents"


@pytest.fixture()
def tmp_traces_path(tmp_path: Path) -> Path:
    """为单个测试提供独立的 traces.jsonl 路径。

    Args:
        tmp_path: pytest 内置的临时目录 fixture。

    Returns:
        ``tmp_path/traces.jsonl``（文件尚不存在，由被测代码创建）。

    Note:
        永远不要把测试 trace 写进真实的 ``logs/traces.jsonl``：Dashboard 与断言都会串。
    """
    return tmp_path / "traces.jsonl"
