"""可插拔抽象层（libs）：LLM / Embedding / Loader / Splitter / VectorStore / Reranker / Evaluator。

为什么存在这个包
----------------
项目的核心卖点是"全链路可插拔"：换掉 LLM 厂商、换掉向量库、换掉评估器，业务代码一行不改。
实现手段是统一的 ``Base*`` 契约 + ``*_factory`` 按 ``settings.yaml`` 的 provider 字段路由。
本包就是这个约定的物理边界——上层（ingestion / query_engine / mcp_server）只允许依赖
本包暴露的抽象类型，不允许直接 import 某个厂商的 SDK。

它在流水线中的位置
-----------------
    settings.yaml ──> *Factory.create(settings) ──> Base* 实现
        └── IngestionPipeline / HybridSearch / MCP tools 只看到 Base* 接口

设计原则：
- **契约与实现分离**：``base_*.py`` 只放数据类型、抽象方法与共享校验；实现类各占一个文件。
- **配置驱动**：工厂读 provider 字段路由，配置错误在工厂处 fail-fast 并给出修复指引。
- **重依赖延迟导入**：httpx / openai / requests / PIL 都在方法内部才 import，保证
  ``import src.libs`` 的冷启动代价接近零，也保证单元测试无需任何真实密钥。
- **注册位置固定**：注册顺序是隐性契约，见下方注意事项。

注意事项：
- 本包 ``__init__`` 刻意**不 import 任何子包**：``import src.libs`` 不应把 chromadb、
  openai 之类的重依赖一并拉起。子包各自有独立的 ``__init__`` 负责导出与注册。
- 注册位置差异（规格 8.1.5 / 8.2 / 8.9-3）：文本 LLM provider 在 ``src/libs/llm/__init__.py``
  导入时注册；Vision 与 Embedding provider 在各自 ``*_factory.py`` 的**模块尾部**自注册。
  绕过包入口直接 import 实现类时，工厂注册表可能是空的——请优先走包入口或工厂模块。
"""

from __future__ import annotations
