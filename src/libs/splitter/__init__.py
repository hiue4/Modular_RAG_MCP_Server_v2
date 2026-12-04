"""Splitter 包入口：导出切分抽象、递归实现与工厂。

为什么存在这个包
----------------
摄取流水线 Stage 3（split）需要一个可替换的切分组件：

    Document ──DocumentChunker──> SplitterFactory.create(settings) ──> List[str] ──> Chunk

调用方只应 ``from src.libs.splitter import SplitterFactory, RecursiveSplitter``，
不直接依赖子模块文件布局；将来新增语义切分器时只需扩充工厂注册表。

设计原则：
- **稳定导出面**：``__all__`` 只列公共 API，内部模块（如默认分隔符常量之外的实现细节）
  不鼓励被外部直接 import。
- **导入即注册**：导入本包会连带导入 ``splitter_factory``，从而触发模块尾部的
  ``recursive`` 自注册（规格 8.9 第 3 条）；这是刻意的副作用。

注意事项：
- 本模块不做 I/O、不读配置、不构造实例；所有实例化都发生在 ``SplitterFactory.create``。
- 若 langchain 未安装，``RecursiveSplitter`` 类仍可导入，但构造时会抛 ImportError，
  工厂也不会注册 ``recursive``——包导入本身不会失败。
"""

from __future__ import annotations

from src.libs.splitter.base_splitter import BaseSplitter
from src.libs.splitter.recursive_splitter import DEFAULT_SEPARATORS, RecursiveSplitter
from src.libs.splitter.splitter_factory import SplitterFactory

__all__ = [
    "DEFAULT_SEPARATORS",
    "BaseSplitter",
    "RecursiveSplitter",
    "SplitterFactory",
]
