"""LLM 抽象层包入口：导出契约与全部实现，并在此注册四个文本 provider。

为什么存在这个模块
------------------
业务代码只需要一行 ``from src.libs.llm import BaseLLM, LLMFactory, Message`` 就能拿到
完整能力。更重要的是：按规格 8.1.5，**文本 provider 的注册发生在本文件被导入时**——
这样"包导入 ⇒ 工厂可用"成为一条可以被代码结构保证的不变量，调用方不需要记得手动注册。

它在流水线中的位置
-----------------
    业务层 ──from src.libs.llm import ...──> 契约 / 工厂 / 实现类
        └── LLMFactory.create(settings) ──> 已注册的具体 Provider

设计原则：
- **唯一导出面**：上层只从本文件取类型，不直接 import 子模块，避免"注册顺序"变成隐性依赖。
- **零重依赖**：四个文本实现只在方法内部导入 httpx，vision 实现也不在顶层导入 PIL，
  因此导入本包不会拉起网络栈或图像库。
- **注册写在导出之后**：先保证所有类已定义/导入，再注册；顺序写错会得到 KeyError 式的
  启动崩溃，这里用文件结构把顺序固定下来。

注意事项：
- vision provider（openai/azure/deepseek）**不在**这里注册，而在 ``llm_factory.py`` 模块尾部
  自注册（规格 8.1.5 / 8.9-3）。导入本包会连带导入 ``llm_factory``，所以那里的注册同样完成。
- 本文件 import 了全部实现类（而不是延迟导入）：这是一次性的、可忽略的常量成本，
  换来的是"导入包即完整可用"的确定性。
"""

from __future__ import annotations

from src.libs.llm.azure_llm import AzureLLM, AzureLLMError
from src.libs.llm.azure_vision_llm import AzureVisionLLM, AzureVisionLLMError
from src.libs.llm.base_llm import BaseLLM, ChatResponse, Message
from src.libs.llm.base_vision_llm import BaseVisionLLM, ImageInput
from src.libs.llm.deepseek_llm import DeepSeekLLM, DeepSeekLLMError
from src.libs.llm.deepseek_vision_llm import DeepSeekVisionLLM, DeepSeekVisionLLMError
from src.libs.llm.llm_factory import LLMFactory
from src.libs.llm.ollama_llm import OllamaLLM, OllamaLLMError
from src.libs.llm.openai_llm import OpenAILLM, OpenAILLMError
from src.libs.llm.openai_vision_llm import OpenAIVisionLLM, OpenAIVisionLLMError

# ---------------------------------------------------------------------------
# 文本 provider 注册（规格 8.1.5：**包导入时**注册）。
#
# 顺序与规格表格一致（openai/azure/deepseek/ollama）。注册只是往字典里塞类对象，
# 不实例化、不读配置、不发请求，因此放在模块级不会产生导入期副作用。
# ---------------------------------------------------------------------------
LLMFactory.register_provider("openai", OpenAILLM)
LLMFactory.register_provider("azure", AzureLLM)
LLMFactory.register_provider("deepseek", DeepSeekLLM)
LLMFactory.register_provider("ollama", OllamaLLM)

__all__ = [
    # 契约
    "BaseLLM",
    "BaseVisionLLM",
    "ChatResponse",
    "ImageInput",
    "Message",
    # 工厂
    "LLMFactory",
    # 文本实现
    "AzureLLM",
    "AzureLLMError",
    "DeepSeekLLM",
    "DeepSeekLLMError",
    "OllamaLLM",
    "OllamaLLMError",
    "OpenAILLM",
    "OpenAILLMError",
    # 视觉实现
    "AzureVisionLLM",
    "AzureVisionLLMError",
    "DeepSeekVisionLLM",
    "DeepSeekVisionLLMError",
    "OpenAIVisionLLM",
    "OpenAIVisionLLMError",
]
