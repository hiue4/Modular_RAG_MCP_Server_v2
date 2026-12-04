"""向量库层包入口：导出契约、Chroma 实现与工厂，并在此完成**包导入期注册**。

为什么存在这个模块
------------------
规格 8.5 / 8.9 第 3 条明确规定：``"chroma"`` 的注册必须发生在**包 ``__init__`` 导入时**，
而不是工厂模块内部。这样做的好处是注册位置与"谁被 import"绑定：

- 业务代码 ``from src.libs.vector_store import VectorStoreFactory`` 直接就能用 chroma；
- 测试想注册假实现时，可以只 import 工厂模块本身（不经包入口），
  不会被强制拖入真实的 Chroma 依赖；
- 工厂文件保持"零内置注册"，注册表内容完全由包入口这一处决定，逻辑单一可推断。

它在流水线中的位置
------------------
    任何 import src.libs.vector_store 的模块
        → 本文件执行
        → VectorStoreFactory.register_provider("chroma", ChromaStore)
        → 之后 VectorStoreFactory.create(settings) 才能路由到 chroma

设计原则：
- **导入即注册**：包级副作用是刻意设计，且只做注册这一件事（不建目录、不连库）。
- **单一导出面**：把基类/实现/工厂都在这里暴露，调用方不必记住内部文件布局。

注意事项：
- 本模块会 ``import chromadb``（通过 ``chroma_store``），这是本项目唯一的重依赖入口；
  MCP Server 会在协议循环开始前预导入以规避导入锁死锁（见规格 10.2）。
- 注册语句必须写在本文件**末尾**：``ChromaStore`` 必须先导入成功，注册才有意义。
"""

from __future__ import annotations

from src.libs.vector_store.base_vector_store import BaseVectorStore
from src.libs.vector_store.chroma_store import ChromaStore
from src.libs.vector_store.vector_store_factory import VectorStoreFactory

# 包导入期注册（规格 8.9 第 3 条）：工厂模块自身不注册任何内置 provider。
# 放在 import 之后、__all__ 之前，保证 "先有类、再注册" 的顺序。
VectorStoreFactory.register_provider("chroma", ChromaStore)

__all__ = [
    "BaseVectorStore",
    "ChromaStore",
    "VectorStoreFactory",
]
