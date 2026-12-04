"""全局冒烟：``src`` 下全部模块可导入 + 各工厂注册表内容。

覆盖点（对应规格 15.1 / 8.9）：

- 用 ``Path.rglob`` 遍历 ``src/**/*.py``，逐个 ``importlib.import_module``，断言零失败
  （包括 Dashboard 页面模块、MCP Server、评估栈；不需要 Streamlit 运行时）；
- ``LLMFactory`` 文本 / 视觉 provider 注册表内容；
- ``EmbeddingFactory`` / ``RerankerFactory`` / ``EvaluatorFactory`` /
  ``SplitterFactory`` / ``VectorStoreFactory`` 的注册表内容；
- 关闭态工厂返回 ``NoneEvaluator`` / ``NoneReranker``（零依赖路径可用）。

设计原则：
- 不做任何网络 / 文件写入；import 本身即是被测行为。
- 失败时收集全部 ``(module, exception)`` 后一次性断言，避免只看到第一个 import 错误。
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from src.libs.embedding.embedding_factory import EmbeddingFactory
from src.libs.evaluator.base_evaluator import NoneEvaluator
from src.libs.evaluator.evaluator_factory import EvaluatorFactory
from src.libs.llm import LLMFactory
from src.libs.reranker.base_reranker import NoneReranker
from src.libs.reranker.reranker_factory import RerankerFactory
from src.libs.splitter.splitter_factory import SplitterFactory
from src.libs.vector_store.vector_store_factory import VectorStoreFactory

pytestmark = pytest.mark.unit


def _iter_source_modules(src_root: Path) -> list[tuple[str, Path]]:
    """把 ``src`` 下的 ``.py`` 文件映射成可导入的模块名。

    Args:
        src_root: 仓库里的 ``src`` 目录。

    Returns:
        ``(module_name, file_path)`` 列表，按模块名排序；``__init__.py`` 映射成包名。

    Raises:
        无。
    """
    modules: list[tuple[str, Path]] = []
    for file_path in sorted(src_root.rglob("*.py")):
        relative = file_path.relative_to(src_root.parent).with_suffix("")
        parts = list(relative.parts)
        if parts[-1] == "__init__":
            parts.pop()
        if not parts:
            continue
        modules.append((".".join(parts), file_path))
    return modules


def test_all_source_modules_import_cleanly(project_root: Path) -> None:
    """``src`` 下每个模块都必须能在无外部服务、无 Streamlit runtime 下导入。"""
    src_root = project_root / "src"
    modules = _iter_source_modules(src_root)

    assert len(modules) >= 50, f"suspiciously few modules discovered: {len(modules)}"

    failures: list[str] = []
    for module_name, _file_path in modules:
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - 冒烟测试需要收集全部失败
            failures.append(f"{module_name}: {type(exc).__name__}: {exc}")

    assert failures == [], "module import failures:\n" + "\n".join(failures)


def test_llm_factory_registry() -> None:
    """文本 provider 四个、视觉 provider 三个（无 ollama vision 实现）。"""
    assert LLMFactory.list_providers() == ["azure", "deepseek", "ollama", "openai"]
    assert LLMFactory.list_vision_providers() == ["azure", "deepseek", "openai"]


def test_embedding_factory_registry() -> None:
    """Embedding 注册表为 openai / azure / ollama。"""
    assert EmbeddingFactory.list_providers() == ["azure", "ollama", "openai"]


def test_reranker_factory_registry() -> None:
    """Reranker 注册表含即时 none 与懒加载 cross_encoder / llm。"""
    assert RerankerFactory.list_providers() == ["cross_encoder", "llm", "none"]


def test_evaluator_factory_registry() -> None:
    """Evaluator 注册表含 custom 与懒加载 ragas / composite。"""
    assert EvaluatorFactory.list_providers() == ["composite", "custom", "ragas"]


def test_splitter_and_vector_store_registries() -> None:
    """Splitter 注册 recursive；Vector Store 注册 chroma。"""
    assert SplitterFactory.list_providers() == ["recursive"]
    assert VectorStoreFactory.list_providers() == ["chroma"]


def test_disabled_factories_return_noop_implementations() -> None:
    """未配置时 Evaluator / Reranker 工厂返回明确的空实现，而不是抛错。"""
    assert isinstance(EvaluatorFactory.create(settings=None), NoneEvaluator)
    assert isinstance(RerankerFactory.create(settings=None), NoneReranker)
