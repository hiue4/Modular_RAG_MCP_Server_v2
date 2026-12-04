"""Embedding 抽象层包入口：导出契约、三个实现与工厂。

为什么存在这个模块
------------------
上层（DenseEncoder / DenseRetriever）只需要 ``from src.libs.embedding import BaseEmbedding,
EmbeddingFactory`` 就能拿到完整能力。导入本包会连带导入 ``embedding_factory``，
而工厂在模块尾部完成 openai/azure/ollama 三家注册（规格 8.2 / 8.9-3），
因此"包导入 ⇒ 工厂可用"同样是被代码结构保证的不变量。

它在流水线中的位置
-----------------
    DenseEncoder / DenseRetriever ──> BaseEmbedding（契约）
        └── EmbeddingFactory.create(settings) ──> 具体实现

设计原则：
- **唯一导出面**：上层不直接 import 子模块，避免踩到"注册顺序"的坑。
- **零重依赖**：openai SDK 只在 ``_get_client`` 内部导入，httpx 只在 ``embed`` 内部导入，
  因此导入本包不会拉起任何第三方 HTTP 栈。
- **与 LLM 包结构对称**：两个 libs 子包的入口风格保持一致，降低阅读成本。

注意事项：
- 三个 provider 的注册**不在本文件**，而在 ``embedding_factory.py`` 模块尾部（规格 8.2）。
  本文件只是通过导入工厂间接触发它；不要在这里重复注册（重复注册虽然幂等，但会掩盖
  "注册位置"这一规格约定）。
"""

from __future__ import annotations

from src.libs.embedding.azure_embedding import AzureEmbedding
from src.libs.embedding.base_embedding import KNOWN_MODEL_DIMENSIONS, BaseEmbedding
from src.libs.embedding.embedding_factory import EmbeddingFactory
from src.libs.embedding.ollama_embedding import OllamaEmbedding
from src.libs.embedding.openai_embedding import OpenAIEmbedding

__all__ = [
    # 契约
    "BaseEmbedding",
    "KNOWN_MODEL_DIMENSIONS",
    # 工厂
    "EmbeddingFactory",
    # 实现
    "AzureEmbedding",
    "OllamaEmbedding",
    "OpenAIEmbedding",
]
