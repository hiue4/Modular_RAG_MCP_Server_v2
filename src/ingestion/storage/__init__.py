"""Storage 子包：导出向量写入、BM25 索引与图片存储三个组件。

为什么存在这个子包
------------------
Stage 6 要把同一批 chunk 写进三种异构存储：Chroma（向量）、BM25 JSON（倒排）、
SQLite 图片索引。三者生命周期、失败语义、幂等机制各不相同，但都属于"摄取落库"，
因此放在同一个包里，由 pipeline 统一按固定顺序调用。

设计原则：
- **薄导出层**：只做 re-export，不创建目录、不建库、不加载索引。
- **构造即校验**：各组件在自己的 ``__init__`` 里校验参数/建表，导入本包不触发任何 IO。

注意事项：
- 导入子包时 Python 会先执行父包 ``src/ingestion/__init__.py``（其中导出流水线），
  因此实际会连带导入 Chroma 等较重依赖；CLI/Dashboard 场景无影响，轻量脚本请知悉。
- 导入 ``VectorUpserter`` 会间接导入 ``src.libs.vector_store``（Chroma 依赖较重）；
  只做离线索引维护的脚本可以直接导入 ``src.ingestion.storage.bm25_indexer`` 模块文件。
"""

from __future__ import annotations

from src.ingestion.storage.bm25_indexer import BM25Indexer
from src.ingestion.storage.image_storage import ImageStorage
from src.ingestion.storage.vector_upserter import VectorUpserter

__all__ = ["BM25Indexer", "ImageStorage", "VectorUpserter"]
