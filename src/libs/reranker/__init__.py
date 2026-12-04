"""精排层包入口：导出契约、三个后端实现与工厂。

为什么存在这个模块
------------------
精排是"可插拔"最典型的场景：默认关闭（``none``），需要精度时切 cross-encoder，
没有本地模型时切 LLM。所有调用方（``CoreReranker``、Dashboard、脚本）统一从这里
import，不必记住内部文件布局。

它在流水线中的位置
------------------
    CoreReranker → RerankerFactory.create(settings) → BaseReranker.rerank

设计原则：
- **导出完备**：基类 + 三个实现 + 两个专用异常 + 工厂，全部在此暴露。
- **不在包入口注册**：与 vector_store 相反，``cross_encoder`` / ``llm`` 的注册是
  **懒**的（规格 8.6）——发生在 ``RerankerFactory.create`` 选中它们时，
  这样 import 本包不会被强制加载任何模型代码。

注意事项：
- 本包会 import ``llm_reranker`` / ``cross_encoder_reranker`` 两个模块，但它们内部的
  重依赖（sentence-transformers / torch / LLM SDK）都是**函数体内延迟导入**，
  因此这里仍然保持轻量。
- ``NoneReranker`` 定义在 ``base_reranker`` 中（它是契约的空实现，不是一个独立后端文件）。
"""

from __future__ import annotations

from src.libs.reranker.base_reranker import BaseReranker, NoneReranker
from src.libs.reranker.cross_encoder_reranker import (
    CrossEncoderReranker,
    CrossEncoderRerankError,
)
from src.libs.reranker.llm_reranker import LLMReranker, LLMRerankError
from src.libs.reranker.reranker_factory import RerankerFactory

__all__ = [
    "BaseReranker",
    "NoneReranker",
    "CrossEncoderReranker",
    "CrossEncoderRerankError",
    "LLMReranker",
    "LLMRerankError",
    "RerankerFactory",
]
