"""分块子包：对外暴露 ``DocumentChunker`` 与图片占位符正则。

为什么存在这个子包
------------------
流水线里"切分"是一个独立阶段（Stage 3），它既依赖可插拔的 Splitter（``src/libs/splitter``），
又承担 Chunk 契约组装（ID / 元数据继承）。把这两件事收在一个子包里，
pipeline 只需要 ``from src.ingestion.chunking import DocumentChunker`` 一行。

设计原则：
- **薄导出层**：本文件只做 re-export，不含任何逻辑，不触发耗时初始化。
- **稳定导入面**：其它模块（pipeline、Dashboard、测试）一律从包根导入，
  这样未来拆分/重命名内部模块时不必改消费方。

注意事项：
- 导入本包会间接导入 ``src.libs.splitter``（进而导入 LangChain 切分器），
  这是分块功能的硬依赖；不需要切分能力的模块请直接从 ``src.core`` 导入所需类型。
"""

from __future__ import annotations

from src.ingestion.chunking.document_chunker import (
    IMAGE_PLACEHOLDER_PATTERN,
    DocumentChunker,
)

__all__ = ["IMAGE_PLACEHOLDER_PATTERN", "DocumentChunker"]
