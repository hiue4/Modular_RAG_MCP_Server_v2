"""Embedding 子包：导出稠密编码器、稀疏编码器与批处理器。

为什么存在这个子包
------------------
Stage 5 把"远程 Embedding"与"本地 BM25 词频"两条完全不同的路径封装成同一套批处理
语义；它们共享批大小、失败隔离与 trace 约定，因此放在同一个包里便于 pipeline 一次性
导入，也便于测试用固定向量的假 Embedding 替换底层实现。

设计原则：
- **薄导出层**：只做 re-export，不实例化任何编码器、不读配置。
- **依赖清晰**：``DenseEncoder`` 依赖 ``src.libs.embedding``（延迟到 TYPE_CHECKING），
  ``SparseEncoder`` 依赖 ``src.core.text_tokenizer``，两者互不依赖。

注意事项：
- 导入本包不会触发任何 Embedding 网络调用或模型加载；真正的后端由调用方注入。
"""

from __future__ import annotations

from src.ingestion.embedding.batch_processor import BatchProcessor, BatchResult
from src.ingestion.embedding.dense_encoder import DenseEncoder
from src.ingestion.embedding.sparse_encoder import SparseEncoder

__all__ = ["BatchProcessor", "BatchResult", "DenseEncoder", "SparseEncoder"]
