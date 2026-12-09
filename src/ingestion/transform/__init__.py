"""Transform 子包：导出契约基类与三个具体处理器。

为什么存在这个子包
------------------
Stage 4 的三步（清洗 / 元数据增强 / 图片打标）共享同一契约（等长保序、单块隔离），
但各自依赖不同的外部能力（文本 LLM / Vision LLM / 纯规则）。把它们收在一个包里，
pipeline 只需 ``from src.ingestion.transform import ChunkRefiner, MetadataEnricher, ImageCaptioner``，
而测试可以按需只构造其中一个。

设计原则：
- **薄导出层**：本文件只做 re-export，不做实例化、不读配置、不建客户端。
- **依赖惰性**：真正的 LLM 客户端在各处理器内部首次使用时才创建，
  因此导入本包本身不会产生任何网络/文件副作用（prompt 读取除外，且有兜底）。

注意事项：
- 导入 ``ImageCaptioner`` 会间接导入 ``src.libs.llm.base_vision_llm``（``ImageInput``
  的所在模块），这是类型契约的硬依赖；不涉及 Vision 的代码不需要导入本包。
"""

from __future__ import annotations

from src.ingestion.transform.base import BaseTransform
from src.ingestion.transform.chunk_refiner import ChunkRefiner
from src.ingestion.transform.contextualizer import Contextualizer
from src.ingestion.transform.image_captioner import ImageCaptioner
from src.ingestion.transform.metadata_enricher import MetadataEnricher

__all__ = [
    "BaseTransform",
    "ChunkRefiner",
    "Contextualizer",
    "ImageCaptioner",
    "MetadataEnricher",
]
