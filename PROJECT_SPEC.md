# Modular RAG MCP Server —— 完整开发规格书

> **文档定位**：本规格书是一份**自包含**的开发规格（What + How exactly）。执行实现的 AI 或人类**不需要任何外部上下文**，仅凭本文档即可从零构建出完整、可运行、可验收的系统。凡实现过程中的直觉与本文档冲突，**一律以本文档为准**。
>
> **版本**：v1.0（2026-12）

---

## 目录

- [0. 使用说明与验收标准](#0-使用说明与验收标准)
- [1. 项目概述与总体架构](#1-项目概述与总体架构)
- [2. 强制工程规范（注释规范为最高优先级）](#2-强制工程规范注释规范为最高优先级)
- [3. 工程管理：uv](#3-工程管理uv)
- [4. 配置体系](#4-配置体系)
- [5. 核心数据契约（src/core/types.py）](#5-核心数据契约srccoretypespy)
- [6. Trace 可观测体系](#6-trace-可观测体系)
- [7. Core 模块函数级规格](#7-core-模块函数级规格)
- [8. Libs 可插拔抽象层规格](#8-libs-可插拔抽象层规格)
- [9. Ingestion 摄取流水线规格](#9-ingestion-摄取流水线规格)
- [10. MCP Server 规格](#10-mcp-server-规格)
- [11. 可视化面板（Streamlit Dashboard）规格](#11-可视化面板streamlit-dashboard规格)
- [12. 评估体系规格](#12-评估体系规格)
- [13. 脚本与 CLI 入口规格](#13-脚本与-cli-入口规格)
- [14. 存储布局与文件产物](#14-存储布局与文件产物)
- [15. 测试体系规格](#15-测试体系规格)
- [16. 构建顺序（阶段 A–I）](#16-构建顺序阶段-a--i)
- [17. 构建操作手册与验收清单](#17-构建操作手册与验收清单)

---

## 0. 使用说明与验收标准

### 0.1 本规格怎么用

1. 按 [第 16 节](#16-构建顺序阶段-a--i) 的阶段顺序（A → I）逐模块实现；每个阶段写完立即补测试。
2. **每个函数/类落地前**，先到本文档对应小节查它的：**签名、输入、输出、内部步骤、依赖的配置键、Trace 埋点、异常行为**。文档里的"内部逻辑步骤"就是实现顺序清单，照抄即可。
3. **每写完一个函数，立刻补齐第 2 节规定的教学级注释**，再进入下一个函数。注释不是事后补的，是写函数的一部分。
4. 阶段 I 结束时执行 [第 17 节](#17-构建操作手册与验收清单) 的验收清单，全部通过即视为交付完成。

### 0.2 硬性验收标准（Definition of Done）

| # | 验收项 | 通过标准 |
|---|--------|----------|
| V1 | `uv sync` 一键装齐全部依赖 | 无手工 pip 操作即得到可运行环境 |
| V2 | `uv run python scripts/ingest.py --path <PDF> --collection default` | 退出码 0；Chroma/BM25/图片/SQLite 四类产物生成；重复执行第二次自动 SKIP（哈希去重） |
| V3 | `uv run python scripts/query.py --query "..." --verbose` | 打印 Dense/Sparse/Fusion/Rerank 四段结果；`logs/traces.jsonl` 追加一条 `trace_type=query` 记录 |
| V4 | `uv run python main.py` | 以 stdio MCP Server 启动；stdout 仅输出 JSON-RPC 报文，日志全部走 stderr |
| V5 | MCP Client（或 `tests/e2e/test_mcp_client.py` 模拟）调用 `tools/list` | 返回 3 个工具：`query_knowledge_hub` / `list_collections` / `get_document_summary` |
| V6 | `tools/call query_knowledge_hub` | 返回 Markdown 文本 + 引用列表（`[1]` 标注），命中含图 chunk 时返回 base64 ImageContent |
| V7 | `uv run python scripts/start_dashboard.py` | 打开 `http://localhost:8501`，六个页面可切换 |
| V8 | Dashboard 摄取一个 PDF | 页面进度条按 integrity→load→split→transform→embed→upsert 六阶段实时推进 |
| V9 | Query Traces 页面 | 能看到耗时瀑布图、Dense/Sparse 两路结果对比、Rerank 前后列表、诊断提示 |
| V10 | 代码注释密度抽查 | 随机抽 10 个函数，**每个**都有前置 docstring（含输入/输出/异常）且内部有分步注释，0 缺失 |
| V11 | `uv run pytest tests/unit -q` | 全部单元测试通过（mock 外部服务，无需真实 API Key 即可跑） |
| V12 | 换配置零改码 | 修改 `settings.yaml` 的 `llm.provider` / `embedding.provider` 等字段后重启，工厂自动切换实现，无任何 import 分支被修改 |

---

## 1. 项目概述与总体架构

### 1.1 项目是什么

**Modular RAG MCP Server**：一个本地优先（Local-First）、全链路可插拔、全链路可观测的 **RAG（检索增强生成）知识库服务**，通过 **MCP（Model Context Protocol）** 以 stdio JSON-RPC 对外暴露 3 个工具，供 GitHub Copilot / Claude Desktop 等 MCP Client 直接调用；同时提供 **Streamlit 六页面可视化管理面板** 与 **Ragas/Custom 双评估体系**。

一句话数据流：

```
PDF ──摄取──> Loader(MarkItDown) → Splitter(递归切分) → Transform(LLM 润色/元数据/图片打标)
        → Embedding(稠密+稀疏双路) → 存储(Chroma + BM25 + 图片库 + SQLite 哈希表)

用户查询 ──检索──> QueryProcessor(关键词/过滤解析) → Dense(向量) ∥ Sparse(BM25) 并行召回
        → Fusion(RRF 融合) → Rerank(可选精排) → ResponseBuilder(引用+多模态) → MCP 返回
```

两条链路（摄取、查询）全程打 Trace，逐阶段 JSONL 落盘，Dashboard 可视化。

### 1.2 技术栈（锁定版本约束）

| 层 | 技术 | 约束 |
|----|------|------|
| 语言 | Python | **>= 3.10**（用到 `X \| None` 原生联合类型语法） |
| 包管理 | **uv**（见第 3 节） | 全部依赖由 `uv sync` 安装 |
| 配置 | PyYAML + python-dotenv | 密钥放 `.env`，不进 yaml/git |
| 切分 | langchain-text-splitters | `RecursiveCharacterTextSplitter` |
| 向量库 | chromadb（嵌入式 PersistentClient） | 无需外部 DB 服务 |
| 稀疏检索 | 自研 BM25（jieba 分词） | 索引以 JSON 持久化到 `data/db/bm25/{collection}/` |
| PDF 解析 | markitdown[pdf]（正文）+ pymupdf（图片提取） | |
| 协议 | mcp 官方 Python SDK（lowlevel Server + stdio） | `mcp>=1.0.0,<2.0.0` |
| 面板 | streamlit（`st.navigation` 多页） | `>=1.30.0` |
| 评估 | ragas（0.4+ collections API）+ datasets | 自研兼容 shim 处理 langchain 冲突 |
| 测试 | pytest + pytest-mock + pytest-asyncio + pytest-cov | 三层：unit/integration/e2e |
| Lint | ruff（line-length 100）+ mypy | |
| HTTP 客户端 | httpx（LLM 文本/vision）+ openai SDK（Embedding）+ requests（仅 AzureVisionLLM） | 见 8.x 各 Provider 明细 |

### 1.3 目录结构（最终形态，必须一致）

```
modular_rag_mcp_server/
├── main.py                      # MCP Server 进程入口：校验配置 → 委托 src.mcp_server.server
├── pyproject.toml               # uv/依赖/工具链配置（第 3 节给出全文）
├── README.md
├── PROJECT_SPEC.md              # 本规格书
├── .env                         # 密钥（gitignore）：OPENAI_API_KEY / DEEPSEEK_API_KEY / ...
├── config/
│   ├── settings.yaml            # 主配置（第 4 节给出全文）
│   ├── test_credentials.yaml.example
│   └── prompts/                 # 4 个 LLM Prompt 模板（9.x 给出全文）
│       ├── chunk_refinement.txt
│       ├── metadata_enrichment.txt
│       ├── image_captioning.txt
│       └── rerank.txt
├── scripts/
│   ├── ingest.py                # CLI 摄取入口（--path/--collection/--force/--dry-run）
│   ├── query.py                 # CLI 查询入口（--query/--top-k/--no-rerank/--verbose）
│   ├── evaluate.py              # CLI 评估入口（--test-set/--collection/--top-k/--json）
│   ├── rebuild_bm25_index.py    # 从 Chroma 反向重建 BM25 索引（--all/--dry-run）
│   └── start_dashboard.py      # 启动 Streamlit（--port/--host）
├── src/
│   ├── core/                    # 核心契约与业务（第 5、6、7 节）
│   │   ├── settings.py          # 配置加载/校验/resolve_path
│   │   ├── types.py             # Document/Chunk/ChunkRecord/ProcessedQuery/RetrievalResult
│   │   ├── text_tokenizer.py    # BM25 共享分词器（index/query 两侧必须同源）
│   │   ├── query_engine/        # query_processor / dense_retriever / sparse_retriever /
│   │   │                        # hybrid_search / fusion / reranker
│   │   ├── response/            # response_builder / citation_generator / multimodal_assembler
│   │   └── trace/               # trace_context / trace_collector
│   ├── ingestion/               # 摄取流水线（第 9 节）
│   │   ├── pipeline.py          # IngestionPipeline 编排（六阶段 + on_progress + trace）
│   │   ├── document_manager.py  # 跨 4 存储的文档生命周期管理
│   │   ├── chunking/document_chunker.py
│   │   ├── transform/           # base / chunk_refiner / metadata_enricher / image_captioner
│   │   ├── embedding/           # dense_encoder / sparse_encoder / batch_processor
│   │   └── storage/             # vector_upserter / bm25_indexer / image_storage
│   ├── libs/                    # 可插拔抽象层（第 8 节）
│   │   ├── llm/                 # base_llm/base_vision_llm + openai/azure/deepseek/ollama(+vision)
│   │   ├── embedding/           # base + openai/azure/ollama + factory
│   │   ├── loader/              # base_loader / pdf_loader / file_integrity
│   │   ├── splitter/            # base + recursive + factory
│   │   ├── vector_store/        # base + chroma_store + factory
│   │   ├── reranker/            # base(+NoneReranker) + cross_encoder + llm + factory
│   │   └── evaluator/           # base + custom + factory
│   ├── mcp_server/              # server / protocol_handler / tools/*（第 10 节）
│   └── observability/           # logger / dashboard(app+pages+services) / evaluation（第 11、12 节）
├── tests/                       # unit / integration / e2e / fixtures（第 15 节）
├── data/                        # 运行时生成（第 14 节）：db/chroma、db/bm25、db/*.db、images/
└── logs/                        # 运行时生成：traces.jsonl、eval_history.jsonl
```

### 1.4 顶层架构图（实现时可直接贴入 README）

```
MCP Clients (Copilot / Claude Desktop / e2e 模拟器)
        │ JSON-RPC 2.0 over stdio
        ▼
┌─ MCP Server 层 ─────────────────────────────────────────────┐
│ server.py(stdio+stderr约束) → protocol_handler(工具注册/执行)  │
│ tools: query_knowledge_hub / list_collections / get_document_summary │
└──────────────┬──────────────────────────────────────────────┘
               ▼
┌─ Core 查询引擎 ──────────────────────────────────────────────┐
│ QueryProcessor → HybridSearch(DenseRetriever ∥ SparseRetriever)│
│        → RRFFusion → CoreReranker(None/CrossEncoder/LLM)      │
│        → ResponseBuilder(Citation + Multimodal base64)       │
└──────────────┬──────────────────────────────────────────────┘
               ▼
┌─ Storage ───────────────────────────────────────────────────┐
│ ChromaDB(稠密向量+payload) · BM25 JSON索引 · 图片库+SQLite索引 │
│ ingestion_history.db(SHA256去重)                            │
└─────────────────────────────────────────────────────────────┘

离线：IngestionPipeline = FileIntegrity(SHA256) → PDFLoader(MarkItDown+图片)
      → DocumentChunker(Recursive) → Transform(Refine/Enrich/Caption)
      → BatchProcessor(Dense+Sparse 双编码) → Upsert(四存储原子写入)
观测：TraceContext(每阶段 record_stage) → TraceCollector → logs/traces.jsonl
      → Streamlit Dashboard(六页面) ← ConfigService/DataService/TraceService
```

---

## 2. 强制工程规范（注释规范为最高优先级）

> **本节是本项目的本质特征，违反任何一条即视为交付失败（对应验收 V10）。**
> 注释不是事后补写的文档，而是实现工作本身的一部分——每个函数写完，注释必须同时到位。

### 2.1 文件头注释规范

每个 `.py` 文件顶部必须有模块 docstring，包含四段：

```python
"""<模块一句话职责>。

<为什么存在这个模块 / 它在整条流水线中的位置（2-5 行说明）>。

设计原则：
- <可插拔/配置驱动/优雅降级/可观测…… 逐条列出本模块贯彻的原则>

注意事项：<若有跨模块约定、坑、导入顺序问题，必须写在这里>
"""
```

参照样例（可直接模仿的口吻）：

```python
"""Shared tokenizer for BM25 sparse retrieval.

Why this module exists
----------------------
BM25 only works when the **index side** (SparseEncoder) and the **query side**
(QueryProcessor) split text into exactly the same tokens. Any divergence
silently destroys recall: a query token that never appears in the index can
never match anything.
"""
```

### 2.2 函数/方法前置注释规范（强制，逐函数检查）

**每个**函数、方法、类、dataclass 之前必须有结构化注释（docstring），**最少**包含以下字段，缺一不可：

```python
def fuse(self, ranking_lists, top_k=None, trace=None):
    """<一句话：这个函数干什么>。

    Args:（输入——每个参数一行：类型 + 含义 + 默认值语义）
        ranking_lists: 排序列表的列表，每个子列表是按相关性降序的 RetrievalResult。
        top_k: 返回条数上限；None 表示不截断。
        trace: 可选 TraceContext，用于链路追踪。

    Returns:（输出——返回值结构，精确到字段）
        RetrievalResult 列表，按 RRF 分数降序；score 字段存的是 RRF 融合分而非原始分。

    Raises:（异常——什么条件抛什么异常）
        ValueError: ranking_lists 为空列表时。

    Note:（可选：副作用、性能特征、与其它模块的约定）
        同分时按 chunk_id 升序排序，保证结果确定、稳定。
    """
```

类的前置 docstring 必须包含：职责、设计原则、全部关键属性（Attributes）、至少一个可运行风格的 Example。

### 2.3 函数内部注释规范（"把读者当傻子教"）

函数体内的**每个逻辑步骤**前必须有一行中文（或英文，但同一文件内保持统一）注释，解释"这行代码在干什么、为什么"。标准密度：**每 3–8 行代码一条注释**。以下为强制风格样例（实现时必须达到同等解释力）：

```python
# Step 1: 先做查询预处理（分词 + 提取过滤条件）
processed_query = self._process_query(query)

# Step 2: 执行多路检索（配置开启并行时，内部用线程池并发跑稠密 + 稀疏两路）
dense_results, sparse_results, dense_error, sparse_error = self._run_retrievals(
    processed_query=processed_query, filters=merged_filters, trace=trace,
)

# Step 3: 处理降级场景
# 两路检索全都异常 → 直接抛 RuntimeError，系统已无法召回任何内容。
if dense_error and sparse_error:
    raise RuntimeError(...)
# 稠密检索报错 → 降级只用 BM25 稀疏结果，打上 fallback 标记并输出警告日志。
elif dense_error:
    logger.warning(f"Dense retrieval failed, using sparse only: {dense_error}")
    used_fallback = True
    fused_results = sparse_results or []
```

内部注释必须回答"为什么"，不允许只写"调用 x 函数"这类复述代码的废话。对**非显而易见的坑**（如 import 锁死锁、SQLite WAL、分词一致性）必须整段解释——例如 10.2 节 `_preload_heavy_imports` 规定的导入锁死锁说明，用 20 行注释解释 8 行代码，就是本项目要求的密度标杆。

### 2.4 其余工程规范

| 项 | 规范 |
|----|------|
| 类型注解 | 全量注解（`from __future__ import annotations`），对外签名不得出现裸 `dict`/`list`（用 `Dict[str, Any]`/`List[X]` 或内置泛型均可，但必须带参数类型） |
| 命名 | 类 PascalCase；函数/变量 snake_case；常量 UPPER_SNAKE；模块内私有前缀 `_` |
| 异常 | 自定义异常继承语义基类（如 `SettingsError(ValueError)`、`RerankError(RuntimeError)`、各 Provider 的 `<Name>LLMError(RuntimeError)`） |
| 日志 | 一律 `logging`，**MCP Server 进程内 stdout 禁止任何日志/打印**（协议通道），全部走 stderr（见 10.1） |
| 依赖注入 | 所有可插拔组件通过构造函数注入；`settings` 参数可为 None 时必须提供默认构建路径 |
| 工厂 | 每类组件配 `*_factory.py`；工厂读取 `settings.yaml` 的 provider 字段路由实现 |
| 幂等 | 摄取侧：文件级 SHA256 去重 + chunk 级确定性 ID upsert；同文件重复摄取零重复数据（V2 验收项） |
| 路径 | 一切相对路径经 `src/core/settings.py::resolve_path()` 解析为**基于仓库根**的绝对路径（`REPO_ROOT = Path(__file__).resolve().parents[2]`），保证 CWD 无关 |
| Windows | 所有 CLI 脚本开头对 `sys.stdout/stderr` 包 `io.TextIOWrapper(encoding="utf-8")`，防中文乱码 |
| 密钥 | 只从 `.env` / 环境变量读取；yaml 中 `api_key` 字段留空占位 |

---

## 3. 工程管理：uv

### 3.1 `pyproject.toml`（完整落地内容，逐字采用后按需微调版本号下限）

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "modular-rag-mcp-server"
version = "0.1.0"
description = "A modular RAG (Retrieval-Augmented Generation) MCP Server for knowledge management"
readme = "README.md"
requires-python = ">=3.10"
license = { text = "MIT" }
keywords = ["mcp", "rag", "retrieval", "llm", "knowledge-base"]

dependencies = [
    "pyyaml>=6.0",
    "python-dotenv>=1.0",
    "langchain-text-splitters>=0.3.0",
    "chromadb>=0.4.0",
    "mcp>=1.0.0,<2.0.0",
    "jieba>=0.42",
    "pymupdf>=1.24",
    "markitdown[pdf]>=0.1.0",
    "streamlit>=1.30.0",
    "ragas>=0.1.0",
    "datasets>=2.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
    "pytest-cov>=4.0",
    "pytest-asyncio>=0.21",
    "pytest-mock>=3.14",
    "ruff>=0.1.0",
    "mypy>=1.0",
    "openai>=1.0",        # OpenAIEmbedding / Ragas 包装器需要
    "httpx>=0.27",         # 文本 LLM 各 Provider 的 HTTP 客户端
    "requests>=2.31",      # 仅 AzureVisionLLM 使用
    "pillow>=10.0",        # Vision LLM 图片压缩
]

[project.scripts]
mcp-server = "main:main"

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
python_classes = ["Test*"]
python_functions = ["test_*"]
markers = [
    "unit: Unit tests (fast, no external dependencies)",
    "integration: Integration tests (may require external services)",
    "e2e: End-to-end tests (full system tests)",
    "llm: marks tests that require real LLM API calls (deselect with '-m \"not llm\"')",
    "slow: Slow tests that should be run less frequently",
]
addopts = "-v --tb=short"

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.ruff.lint]
select = ["E", "F", "I", "N", "W", "UP"]
ignore = ["E501"]

[tool.mypy]
python_version = "3.10"
warn_return_any = true
warn_unused_configs = true
ignore_missing_imports = true

[tool.hatch.build.targets.wheel]
packages = ["src"]
```

### 3.2 uv 操作手册（写进 README 的"快速开始"）

```bash
# 1. 初始化并锁定环境（等价于安装全部核心依赖）
uv sync                     # 生成 .venv/ 与 uv.lock
uv sync --extra dev          # 连开发/测试依赖一起装

# 2. 日常运行（必须用 uv run，保证在锁定的环境内执行）
uv run python scripts/ingest.py --path documents/demo.pdf --collection default
uv run python scripts/query.py --query "演示查询" --verbose
uv run python scripts/start_dashboard.py --port 8501
uv run python main.py                          # 启动 stdio MCP Server
uv run pytest tests/unit -q                    # 单元测试（无需 API Key）
uv run pytest -m "not llm" -q                  # 跳过真实 LLM 调用的全量测试
uv run ruff check src tests                    # Lint
uv run mypy src                                # 类型检查（ignore_missing_imports=true）

# 3. 增删依赖（修改 pyproject 后重新锁定）
uv add "pymupdf>=1.24"          # 新增运行依赖
uv add --optional dev pytest     # 新增 dev 组依赖
uv sync                          # 应用变更
```

### 3.3 `.env`（密钥文件，gitignore，提供 `.env.example`）

```dotenv
# 按你在 settings.yaml 里选择的 provider 填写对应密钥（至少填一组）
OPENAI_API_KEY=sk-xxxx               # provider: openai / openai 兼容网关(SiliconFlow等)
DEEPSEEK_API_KEY=sk-xxxx             # provider: deepseek（LLM 与 Vision 共用）
AZURE_OPENAI_API_KEY=xxxx            # provider: azure
AZURE_OPENAI_ENDPOINT=https://xxx.openai.azure.com/
OLLAMA_BASE_URL=http://localhost:11434   # provider: ollama（无需 key）
```

`.gitignore` 必须包含：`.venv/`、`.env`、`data/`、`logs/`、`__pycache__/`、`*.pyc`、`config/test_credentials.yaml`。

---

## 4. 配置体系

### 4.1 `config/settings.yaml`（完整落地内容）

```yaml
# Modular RAG MCP Server - 主配置文件
# 密钥一律放项目根 .env（python-dotenv 自动加载，不覆盖已有环境变量）

llm:
  provider: "deepseek"        # openai | azure | ollama | deepseek
  model: "deepseek-flash"     # DeepSeek-V4.1-Flash（旧名 deepseek-chat 已弃用）
  api_key: ""                 # 留空 → 读 .env 的 DEEPSEEK_API_KEY
  temperature: 0.0
  max_tokens: 4096
  # base_url / azure_endpoint / api_version / deployment_name 为可选字段，
  # 各 Provider 的解析规则见第 8.1/8.2 节

embedding:
  provider: "openai"          # openai(OpenAI 兼容网关) | azure | ollama
  model: "BAAI/bge-m3"        # 经 SiliconFlow 网关的 BGE-M3
  dimensions: 1024            # 必须与模型真实维度一致
  base_url: "https://api.siliconflow.cn/v1"
  api_key: ""                 # 留空 → 读 .env 的 OPENAI_API_KEY
  # Azure 用户改用: azure_endpoint / deployment_name / api_version

vision_llm:                   # Image Captioning 用；整段可缺省（=None → 不打标）
  enabled: true
  provider: "deepseek"         # deepseek | openai | azure | ollama
  model: "deepseek-flash"
  base_url: "https://api.deepseek.com"
  api_key: ""                  # 留空 → 读 .env 的 DEEPSEEK_API_KEY
  max_image_size: 2048         # 图片送 LLM 前等比压缩的最大边长(px)

vector_store:
  provider: "chroma"           # 当前仅实现 chroma（工厂预留扩展）
  persist_directory: "./data/db/chroma"
  collection_name: "knowledge_hub"

retrieval:
  dense_top_k: 20              # 稠密召回数
  sparse_top_k: 20             # 稀疏召回数
  fusion_top_k: 10             # RRF 融合后保留数
  rrf_k: 60                    # RRF 平滑常数

rerank:
  enabled: false
  provider: "none"             # none | cross_encoder | llm
  model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
  top_k: 5

evaluation:
  enabled: false
  provider: "custom"           # ragas | custom | composite
  metrics: ["hit_rate", "mrr", "faithfulness"]

observability:
  log_level: "INFO"
  trace_enabled: true
  trace_file: "./logs/traces.jsonl"
  structured_logging: true

ingestion:
  chunk_size: 1000
  chunk_overlap: 200
  splitter: "recursive"        # 当前仅实现 recursive
  batch_size: 100
  chunk_refiner:               # C5 Transform 配置
    use_llm: true              # false 或 LLM 失败时回退规则法
  metadata_enricher:            # C6 Transform 配置
    use_llm: true
```

### 4.2 `src/core/settings.py` 规格

**职责**：加载 yaml → 强类型 frozen dataclass；fail-fast 校验；提供仓库根定位。

**关键实现细节（必须照做）**：

- `REPO_ROOT = Path(__file__).resolve().parents[2]`（settings.py 位于 `<repo>/src/core/`，向上两级）。
- 模块导入时 `try: from dotenv import load_dotenv; load_dotenv(REPO_ROOT / ".env") except ImportError: pass`。
- `resolve_path(relative) -> Path`：绝对路径原样返回；相对路径拼到 REPO_ROOT 后 resolve。**全项目所有相对路径（chroma 目录、bm25 目录、traces 文件、图片目录）都必须经过它**。
- 校验辅助函数族（每个 6–10 行，抛 `SettingsError`，信息含字段全路径）：`_require_mapping / _require_value / _require_str（非空）/ _require_int / _require_number / _require_bool / _require_list`。
- `SettingsError(ValueError)`。
- 全部子配置 dataclass 为 `@dataclass(frozen=True)`：`LLMSettings(provider, model, temperature, max_tokens, api_key=None, api_version=None, azure_endpoint=None, deployment_name=None, base_url=None)`、`EmbeddingSettings(provider, model, dimensions, +同上 5 个可选)`、`VectorStoreSettings(provider, persist_directory, collection_name)`、`RetrievalSettings(dense_top_k, sparse_top_k, fusion_top_k, rrf_k)`、`RerankSettings(enabled, provider, model, top_k)`、`EvaluationSettings(enabled, provider, metrics: List[str])`、`ObservabilitySettings(log_level, trace_enabled, trace_file, structured_logging)`、`VisionLLMSettings(enabled, provider, model, max_image_size, api_key/api_version/azure_endpoint/deployment_name/base_url 均 Optional)`、`IngestionSettings(chunk_size, chunk_overlap, splitter, batch_size, chunk_refiner: Optional[Dict]=None, metadata_enricher: Optional[Dict]=None)`。
- `Settings` 主类字段：`llm/embedding/vector_store/retrieval/rerank/evaluation/observability` 必填；`ingestion: Optional`、`vision_llm: Optional`（yaml 中对应段**缺省时为 None**，`vision_llm.enabled` 在段存在时是**必填 bool**）。
- `Settings.from_dict(data)`：逐段 `_require_mapping` → 逐字段构造。必填字段缺失/类型不符 → `SettingsError`，信息形如 `"Missing required field: llm.provider"`。
- `validate_settings(settings)`：对 provider 等关键字段做非空复查。
- `load_settings(path=None) -> Settings`：path 缺省 = `REPO_ROOT/config/settings.yaml`；相对路径先 `resolve_path`；文件不存在 → `SettingsError(f"Settings file not found: ...")`；`yaml.safe_load` 后走 `from_dict + validate`。

**行数参照**：约 335 行（含注释）。本模块注释必须解释"为什么 frozen"（防配置被运行期篡改）与"为什么 fail-fast"。

---

## 5. 核心数据契约（src/core/types.py）

> 这是**全项目数据总线**：ingestion、retrieval、mcp_server 三层共用，字段名一个都不能错。约 315 行，每个 dataclass 有完整 docstring + Example。

所有类型均为 `@dataclass`，统一提供 `to_dict()`（`dataclasses.asdict`）与 `from_dict(cls, data)`（`cls(**data)`）。

### 5.1 `Document`（Loader 的输出）

| 字段 | 类型 | 约束/含义 |
|------|------|----------|
| `id` | `str` | 文档唯一标识（如文件哈希派生） |
| `text` | `str` | **规范化 Markdown**；图片以占位符 `[IMAGE: {image_id}]` 内嵌 |
| `metadata` | `dict[str, Any]` | **必须含 `source_path`**（`__post_init__` 校验，缺失抛 `ValueError`）；另含 `doc_type`（如 "pdf"）、`title`、`page_count`、`images: List[dict]` 等 |

`metadata.images` 每项的结构契约（Loader 与 MultimodalAssembler 依赖）：

```
{"id": str,                       # 全局唯一图片标识，格式 {doc_hash}_{page}_{seq}
 "path": str,                     # 图片落盘路径，约定 data/images/{collection}/{image_id}.png
 "page": int,                     # 源文档页码（可分页文档）
 "text_offset": int,              # 占位符在 Document.text 中的起始字符位置(0-based)
 "text_length": int,              # 占位符字符串长度
 "position": dict}                # 原文档中的物理位置信息（可选）
```

### 5.2 `Chunk`（Splitter 的输出、Transform 的输入）

| 字段 | 类型 | 含义 |
|------|------|------|
| `id` | `str` | 稳定唯一 ID，格式 `{doc_id}_{index:04d}_{hash8}`（见 9.4） |
| `text` | `str` | 分块正文（可能仍含图片占位符） |
| `metadata` | `dict` | **必须含 `source_path`**；继承文档级元数据 + `chunk_index`(0-based) + 本块内 `images` 子集 |
| `start_offset` / `end_offset` | `int \| None` | 在原文中的字符定位（可选） |
| `source_ref` | `str \| None` | 父 Document.id（MCP `get_document_summary` 依赖此字段检索文档） |

### 5.3 `ChunkRecord`（Embedding 输出、向量库存储单元）

| 字段 | 类型 | 含义 |
|------|------|------|
| `id` | `str` | 与 Chunk.id 一致（幂等 upsert 的 key） |
| `text` | `str` | 增强后的正文 |
| `metadata` | `dict` | 含 Transform 注入的 `title/summary/tags` 与 `image_captions: Dict[image_id, caption]` |
| `dense_vector` | `list[float] \| None` | 稠密向量 |
| `sparse_vector` | `dict[str, float] \| None` | 稀疏向量（词 → 权重） |

类方法 `from_chunk(cls, chunk, dense_vector=None, sparse_vector=None)`：从 Chunk 构造（metadata 拷贝）。

### 5.4 `ProcessedQuery`（QueryProcessor 输出）

字段：`original_query: str`、`keywords: list[str]`（去停用词后的关键词，**保留原始大小写**）、`filters: dict[str, Any]`（从 `key:value` 语法解析）、`expanded_terms: list[str]`（预留）。

### 5.5 `RetrievalResult`（一切检索器/融合器/重排器的统一输出契约）

字段：`chunk_id: str`（非空，校验）、`score: float`（越高越相关；校验必须 numeric）、`text: str`、`metadata: dict`。**四路（Dense/Sparse/Fusion/Rerank）全部输出此类型**，这是 HybridSearch 能自由组合组件的前提。

### 5.6 便捷别名

`Metadata = dict[str, Any]`、`Vector = list[float]`、`SparseVector = dict[str, float]`。

---

## 6. Trace 可观测体系

> 对应验收 V3/V8/V9。核心思想：**显式调用、零外部依赖**——不用装饰器魔法，不用 LangSmith/LangFuse，业务代码在阶段边界显式调用 `trace.record_stage()`；两条链路（ingestion/query）的全部阶段落成 JSONL 一行一 trace；Dashboard 只读该文件。

### 6.1 `src/core/trace/trace_context.py`（约 130 行）

**`@dataclass TraceContext`** —— 请求级追踪上下文：

| 字段 | 类型/默认 | 说明 |
|------|-----------|------|
| `trace_type` | `Literal["query", "ingestion"] = "query"` | 链路类型，Dashboard 按 it 分页 |
| `trace_id` | `str` | 默认 `str(uuid.uuid4())` |
| `started_at` / `finished_at` | `str \| None` | ISO-8601 UTC 时间戳 |
| `stages` | `List[Dict[str, Any]]` | 有序阶段记录列表 |
| `metadata` | `Dict[str, Any]` | 任意附加键值（query 链路放 query/top_k/collection/source/final_results；ingestion 链路放 source_path/collection/source） |
| `_start_mono` / `_finish_mono` / `_stage_timings` | 内部 | monotonic 时钟，`repr=False` |

**方法（逐个实现）**：

- `record_stage(stage_name: str, data: Dict[str, Any], elapsed_ms: float | None = None) -> None`
  - **输入**：阶段名（约定枚举见 6.3）；`data` 为该阶段负载（**必须**含 `method` 字段标识具体实现，供 Dashboard 动态渲染）；`elapsed_ms` 由调用方用 `time.monotonic()` 差值×1000 计算。
  - **行为**：向 `stages` 追加 `{"stage": name, "timestamp": ISO, "data": data}`；若给了 `elapsed_ms` 则四舍五入 2 位存入条目并登记 `_stage_timings[name]`。
- `finish()`：记录 `_finish_mono` 与 `finished_at`。
- `elapsed_ms(stage_name: str | None = None) -> float`：传阶段名返回该阶段耗时（未记录抛 `KeyError`）；不传返回整条 trace 总耗时（未 finish 则算到 now）。
- `to_dict()`：序列化为 `{"trace_id", "trace_type", "started_at", "finished_at", "total_elapsed_ms"(round 2), "stages"(拷贝), "metadata"(拷贝)}`。
- `get_stage_data(stage_name) -> Dict | None`：倒序找最近一条同名阶段的 `data`（last-write-wins）。

### 6.2 `src/core/trace/trace_collector.py`（约 55 行）

**`TraceCollector`**：
- `__init__(traces_path=str | Path = resolve_path("logs/traces.jsonl"))`：构造时 `mkdir(parents=True, exist_ok=True)`。
- `collect(trace: TraceContext) -> None`：**输入**一个已填充的 TraceContext；**行为**：未 `finish()` 则自动 `finish()` → `json.dumps(trace.to_dict(), ensure_ascii=False)` → 以 append 模式写一行 + `\n`；`OSError` 仅记日志不抛（写 trace 失败绝不能打断业务）。
- `path` property：返回解析后的文件路径。

**单 trace JSONL 行的完整 schema**（Dashboard `TraceService` 依赖）：

```json
{
  "trace_id": "uuid",
  "trace_type": "query | ingestion",
  "started_at": "ISO-8601",
  "finished_at": "ISO-8601 | null",
  "total_elapsed_ms": 1234.56,
  "stages": [
    {"stage": "dense_retrieval", "timestamp": "...", "elapsed_ms": 88.1,
     "data": {"method": "dense", "provider": "...", "top_k": 20,
              "result_count": 20, "chunks": [{"chunk_id","score","text","source"}]}}
  ],
  "metadata": {"query": "...", "top_k": 10, "collection": "default", "source": "mcp",
               "final_results": [{"chunk_id","score","text","source","title"}]}
}
```

### 6.3 阶段名与 `data` 字段契约（全项目埋点表）

**Query 链路**（`HybridSearch.search` 与 `query_knowledge_hub` 工具内埋点）：

| stage 名 | 埋点位置 | `data` 必含字段 |
|----------|----------|----------------|
| `initialization` | MCP 工具 `_ensure_initialized` 后 | `collection`、`cold_start`(bool, >500ms≈冷启动) |
| `query_processing` | `HybridSearch.search` Step1 | `method:"query_processor"`、`original_query`、`keywords` |
| `dense_retrieval` | `_run_dense_retrieval` 成功/失败 | `method:"dense"`、`provider`(retriever 的 provider_name 属性或 "unknown")、`top_k`、`result_count`、`chunks:[{chunk_id,score,text,source}]`；失败时 `error` + `result_count:0` |
| `sparse_retrieval` | `_run_sparse_retrieval` | `method:"bm25"`、`keyword_count`、`top_k`、`result_count`、`chunks`(同上) |
| `fusion` | `_fuse_results` | `method:"rrf"`、`input_lists`、`top_k`、`result_count`、`chunks` |
| `rerank` | `CoreReranker.rerank` | `method`/`provider`(=reranker_type)、`input_count`、`output_count`、`chunks` |

**Ingestion 链路**（`IngestionPipeline.run` 内埋点）：

| stage 名 | `data` 必含字段（Dashboard 逐字段消费，见 11.4/11.5） |
|----------|--------------------------------------------------------|
| `integrity` | `skipped`(bool)、file_hash、file_size 等 |
| `load` | `method:"markitdown"`、`doc_id`、`text_length`、`text_preview`（原文前若干字符）、`image_count`、`images`（id/page 明细） |
| `split` | `method`(splitter 名)、`chunk_count`、`avg_chunk_size`、`chunks:[{chunk_id,char_len,text}]` |
| `transform` | `refined_by_llm`、`refined_by_rule`、`enriched_by_llm`、`enriched_by_rule`、`captioned_chunks`、`chunks:[{chunk_id,refined_by,enriched_by,title,tags,summary,text_before,text_after}]` |
| `embed` | `method`、`dense_vector_count`、`dense_dimension`、`sparse_doc_count`、`chunks:[{chunk_id,char_len,dense_dim,doc_length,unique_terms,top_terms:[{term,freq}]}]` |
| `upsert` | `vector_count`、`dense_store:{backend,collection,path,count}`、`sparse_store:{backend,collection,path,count}`、`image_store:{backend,count,images:[...]}`、`chunk_mapping:[{chunk_id,vector_id,store,collection}]` |

**快照辅助**：`_snapshot_results(results) -> List[dict]`（query 侧通用）：把 `RetrievalResult` 列表转成 `[{chunk_id, score(round 4), text 全文, source(metadata.source_path||source)}]`，专供 trace 存储。

### 6.4 `src/observability/logger.py`（约 165 行）

- `get_logger(name="modular-rag", log_level=None) -> logging.Logger`：`logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s", stream=sys.stderr)`；同时把 `httpx` logger 压到 WARNING（防泄露端点 URL）。
- `JSONFormatter(logging.Formatter)`：`format()` 输出单行 JSON：`{timestamp(UTC ISO), level, logger, message}` + 合并 record 上非内部属性（`_INTERNAL_ATTRS` frozenset 排除 args/created/exc_info/...，附加字段先做 `json.dumps` 可序列化测试，失败则 `str()` 兜底）；有 `exc_info` 时输出 `exception` 全栈。
- `get_trace_logger(traces_path=resolve_path("logs/traces.jsonl"), *, name="modular-rag.trace")`：FileHandler(append, utf-8) + JSONFormatter；重复调用不重复挂 handler（`if not logger.handlers`）；`propagate=False` 不回显控制台。
- `write_trace(trace_dict, traces_path=...)`：不走 logging 框架，直接 `json.dumps(ensure_ascii=False)` 追加一行——输出与 `TraceCollector.collect` 完全一致，供测试直接断言文件内容。

---

## 7. Core 模块函数级规格

> 本节是 `src/core` 的逐函数施工清单（settings/types/trace 已在第 4–6 节）。每一条都按"签名 → 输入 → 输出 → 内部步骤 → Trace → 异常"给出。实现时先抄签名与步骤骨架，再按第 2 节补注释。

### 7.1 `src/core/text_tokenizer.py`（约 118 行）

**存在理由（必须写进文件头注释）**：BM25 只在**索引侧（SparseEncoder）与查询侧（QueryProcessor）分词完全一致**时才有效，任何分歧都会静默摧毁召回。历史上两侧各自实现 `_tokenize` 导致两类缺陷：① 复合词被打碎（`machine-learning` → `machine`+`learning`，`GPT-4` → `gpt`）；② 单字 CJK token 被 `len>=2` 过滤误删。因此抽成共享模块。

- 常量：`DEFAULT_MIN_TERM_LENGTH = 2`（仅约束 ASCII token，**永不约束 CJK**）；`_COMPOUND_TERM = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[._-][A-Za-z0-9]+)*\.?")`（先抽出 ASCII 复合词防 jieba 切碎）；`_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")`；`_PUNCT_ONLY = re.compile(r"[\s\W]+", re.UNICODE)`。
- `_has_cjk(token) -> bool`：token 是否含至少一个 CJK 字符。
- `tokenize(text, min_term_length=DEFAULT_MIN_TERM_LENGTH, lowercase=True) -> list[str]`：
  1. 空文本返回 `[]`；
  2. `_COMPOUND_TERM.findall(text)` 抽出复合词，`sub(" ")` 从原文移除；
  3. 余下文本 `jieba.lcut`；
  4. 逐 token：`strip` → `rstrip(".")`（去句尾点，保留 `v4.1` 内部点）→ 纯标点/空白 fullmatch 丢弃 → 非 CJK 且 `len < min_term_length` 丢弃；
  5. `lowercase=True` 时统一小写；**保留顺序与重复**（词频由调用方统计）。
  - 示例（写进 docstring）：`tokenize("machine-learning 与 GPT-4") == ['machine-learning', '与', 'gpt-4']`。

### 7.2 `src/core/query_engine/query_processor.py`（约 450 行）

**模块内常量**：`CHINESE_STOPWORDS`（约 90 词：疑问词/助词/介词连词/代词/副词/通用动词/量词/中文标点）、`ENGLISH_STOPWORDS`（约 80 词：冠词/介词/连词/代词/助动词/疑问词）、`DEFAULT_STOPWORDS = 两者并集`、`FILTER_PATTERN = re.compile(r"(\w+):([^\s]+)")`。

**`QueryProcessorConfig`（dataclass）**：`stopwords: set[str]`（默认 DEFAULT_STOPWORDS 拷贝）、`min_keyword_length: int = 1`、`max_keywords: int = 20`、`enable_filter_parsing: bool = True`。

**`QueryProcessor`**：

- `__init__(config: QueryProcessorConfig | None = None)`：config 缺省用默认。
- `process(query: str) -> ProcessedQuery`：**输入**原始查询；**输出** `ProcessedQuery`。步骤：
  1. 空查询 → 空 keywords/filters 直接返回；
  2. `_normalize`（`" ".join(query.split())` 折叠空白）；
  3. `_extract_filters(normalized)` → `(filters, query_without_filters)`；
  4. `_tokenize`（**委托 7.1 共享分词器**，`min_term_length=DEFAULT_MIN_TERM_LENGTH, lowercase=False`——保留原始大小写供 BM25 展示，分词一致性靠两侧同参数保证）；
  5. `_filter_keywords`（去停用词、大小写不敏感去重、`max_keywords` 截断）。
- `_extract_filters(query) -> tuple[dict, str]`：`FILTER_PATTERN.findall`；键名归一：`collection/col/c → collection`、`type/doc_type/t → doc_type`、`source/src/s → source_path`、`tag/tags → tags`（逗号拆分成 list）；其余键原样通用过滤；随后 `sub("")` 从查询中删除过滤语法并折叠空白。`enable_filter_parsing=False` 时原样返回。
- `add_stopwords(words) / remove_stopwords(words)`：运行期增删停用词。
- 模块级工厂 `create_query_processor(stopwords=None, min_keyword_length=1, max_keywords=20, enable_filter_parsing=True) -> QueryProcessor`。

### 7.3 `src/core/query_engine/dense_retriever.py`（约 270 行）

**`DenseRetriever`**——稠密语义检索路：

- `__init__(settings: Settings | None = None, embedding_client: BaseEmbedding | None = None, vector_store: BaseVectorStore | None = None, default_top_k: int = 10)`：
  - 三依赖全部**可注入**（测试 mock / 生产工厂）；settings 提供时读 `settings.retrieval.dense_top_k` 覆盖 default_top_k。
- `retrieve(query: str, top_k: int | None = None, filters: dict | None = None, trace=None) -> List[RetrievalResult]`：
  1. `_validate_query`（非 str / 空白 → `ValueError`）+ `_validate_dependencies`（embedding_client 或 vector_store 为 None → `RuntimeError`）；
  2. `query_vectors = self.embedding_client.embed([query], trace=trace)`，取 `[0]`；失败 → `RuntimeError("Failed to embed query: ...")`；
  3. `raw_results = self.vector_store.query(vector=query_vector, top_k=effective_top_k, filters=filters, trace=trace)`；失败 → `RuntimeError("Failed to query vector store: ...")`；
  4. `_transform_results`：raw dict（含 `id/score/text/metadata`）→ `RetrievalResult`；单条转型失败 `logger.warning` 后跳过（不中断整批）。
- 模块级工厂 `create_dense_retriever(settings, embedding_client=None, vector_store=None)`：未注入时惰性 import `EmbeddingFactory` / `VectorStoreFactory` 创建（避免循环依赖，**这个 lazy-import 模式在 7.3–7.7 各工厂函数中反复出现，必须一致**）。

### 7.4 `src/core/query_engine/sparse_retriever.py`（约 325 行）

**`SparseRetriever`**——BM25 关键词检索路：

- `__init__(settings=None, bm25_indexer: BM25Indexer | None = None, vector_store=None, default_top_k=10, default_collection="default")`：settings 提供时读 `settings.retrieval.sparse_top_k`。
- `retrieve(keywords: list[str], top_k=None, collection=None, trace=None) -> List[RetrievalResult]`：**输入是关键词列表**（来自 QueryProcessor，不是原始 query）：
  1. `_validate_keywords`（非 list / 空 → `ValueError`）+ `_validate_dependencies`（bm25_indexer / vector_store 为 None → `RuntimeError`）；
  2. `_ensure_index_loaded(collection)`：**每次查询都重新 load 磁盘**（其他进程如 Dashboard 摄取后立即可见，JSON 单文件读取成本低）——load 失败返回空结果而非抛错；
  3. `bm25_indexer.query(query_terms=keywords, top_k=effective_top_k, trace=trace)` → `[{"chunk_id","score"}]`；无命中早退 `[]`；
  4. `vector_store.get_by_ids(chunk_ids, trace=trace)` 回查文本与 metadata（**BM25 索引里只有 ID+分数，正文在向量库——这是 9.5.2 的 chunk_id 对齐不变量**）；单条记录缺失 warning 跳过；
  5. `_merge_results` 合成 `RetrievalResult`（BM25 分数 + 向量库正文/metadata）。
- 工厂 `create_sparse_retriever(settings, bm25_indexer=None, vector_store=None, index_dir="data/db/bm25")`。

### 7.5 `src/core/query_engine/fusion.py`（约 310 行）

**`RRFFusion`**——倒数排名融合：

- `DEFAULT_K = 60`（原论文推荐值）。
- `__init__(k: int = 60)`：k 非正整数 → `ValueError`。
- `fuse(ranking_lists: list[list[RetrievalResult]], top_k: int | None = None, trace=None) -> list[RetrievalResult]`：
  1. 空列表 → `ValueError`；过滤空子列表；全空 → `[]`；
  2. 对每路每个结果按 1 基排名累加 `1/(k+rank)`；**chunk 文本/metadata 取第一次出现时的内容**；
  3. 构造新 `RetrievalResult`（`score` = RRF 融合分，**不再是原始检索分**）；
  4. 排序：`key=(-score, chunk_id)`——同分按 chunk_id 升序保证**确定性**；
  5. `top_k` 截断。
- `fuse_with_weights(...)`：同上，但每路乘权重 `w * 1/(k+rank)`；weights 长度不匹配/负值 → `ValueError`。
- 模块级 `rrf_score(rank, k=60) -> float`：单点贡献 `1/(k+rank)`，参数校验同上。

### 7.6 `src/core/query_engine/hybrid_search.py`（约 870 行，本模块是查询引擎编排核心）

**模块级辅助**：`_snapshot_results(results) -> list[dict]`（trace 快照，见 6.3）。

**`HybridSearchConfig`（dataclass）**：`dense_top_k=20 / sparse_top_k=20 / fusion_top_k=10 / enable_dense=True / enable_sparse=True / parallel_retrieval=True / metadata_filter_post=True`。

**`HybridSearchResult`（dataclass，`return_details=True` 时的返回）**：`results`（最终结果）+ `dense_results / sparse_results`（两路原始结果）+ `dense_error / sparse_error` + `used_fallback: bool` + `processed_query`。

**`HybridSearch.search(query, top_k=None, filters=None, trace=None, return_details=False)`**——六步编排（内部注释必须逐步写）：

1. 校验 query 非空（`ValueError`）；`effective_top_k = top_k or config.fusion_top_k`；
2. `_process_query(query) -> ProcessedQuery`（QueryProcessor 未注入时降级为 `query.split()` 空格分词）；**trace 埋点 `query_processing`**；
3. `_merge_filters(query_filters, explicit_filters)`：显式 filters **覆盖**查询内解析的 filters；
4. `_run_retrievals(processed_query, filters, trace)`：
   - `run_dense = enable_dense and dense_retriever is not None`；`run_sparse = enable_sparse and sparse_retriever is not None and processed_query.keywords`（**无关键词则 BM25 路不跑**）；
   - 两路都要跑且 `parallel_retrieval=True` → `_run_parallel_retrievals`：`ThreadPoolExecutor(max_workers=2)` 提交两路，`future.result(timeout=30)`，**任何一路异常只标记该路 error，绝不让整个 search 崩**；否则串行；
   - 每路成功后 **trace 埋点 `dense_retrieval` / `sparse_retrieval`**（见 6.3 字段表）；
5. 降级决策：双失败 → `RuntimeError`；单失败 → 用另一路结果并 `used_fallback=True`；双成功但全空 → `fused_results=[]`；双成功 → `_fuse_results`（RRF；**fusion 未注入时降级为 `_interleave_results` 交错合并**，去重按 chunk_id）→ **trace 埋点 `fusion`**；
6. `metadata_filter_post=True` 且有 filters → `_apply_metadata_filters`（融合后兜底过滤：collection 精确匹配（兼容 `source_collection` 键名）、doc_type 精确、tags 集合交集、source_path **子串**匹配、其余键精确）→ 截断 `[:effective_top_k]` → 按 `return_details` 决定返回列表或 HybridSearchResult。

工厂 `create_hybrid_search(settings=None, query_processor=None, dense_retriever=None, sparse_retriever=None, fusion=None)`：fusion 缺省时从 `settings.retrieval.rrf_k` 建 `RRFFusion(k)`。

### 7.7 `src/core/query_engine/reranker.py`（约 400 行）

**`RerankConfig`**：`enabled=True / top_k=5 / timeout=30.0 / fallback_on_error=True`。**`RerankResult`**：`results / used_fallback / fallback_reason / reranker_type("llm"|"cross_encoder"|"none") / original_order`。

**`CoreReranker`**——核心层重排调度器（libs 后端的包装与降层层）：

- `__init__(settings, reranker: BaseReranker | None = None, config=None)`：
  - config 缺省 `_extract_config(settings)`（读 `settings.rerank`，缺配置段时降级为 disabled 默认）；
  - reranker 缺省时：`enabled=False` → `NoneReranker`；`enabled=True` → `RerankerFactory.create(settings)`，**工厂失败也降级 NoneReranker**（只 warning）；
  - `_get_reranker_type()`：按类名含 `LLM`/`CrossEncoder`/`None` 归类。
- `rerank(query, results: List[RetrievalResult], top_k=None, trace=None, **kwargs) -> RerankResult`：
  1. 空/单条结果直接返回（不值得重排）；
  2. disabled 或 NoneReranker → 原序切 `top_k` 返回；
  3. `_results_to_candidates`：RetrievalResult → `{"id","text","score","metadata"}` 字典（libs 后端契约）；
  4. 调 `self._reranker.rerank(query=..., candidates=..., trace=trace)`；`_candidates_to_results` 转回 RetrievalResult——**重排后的新结果 metadata 追加 `original_score` / `rerank_score` / `reranked:True`**（Dashboard 的"Rerank 前后对比"就靠这两个字段）；截断 top_k；**trace 埋点 `rerank`**（6.3 表）；
  5. **降级**：后端抛任何异常且 `fallback_on_error=True` → 返回原序切 top_k，`used_fallback=True`，metadata 追加 `reranked:False, rerank_fallback:True`；`fallback_on_error=False` → 抛 `RerankError`。
- property `reranker_type` / `is_enabled`；工厂 `create_core_reranker(settings, reranker=None)`。

### 7.8 `src/core/response/citation_generator.py`（约 170 行）

- `Citation`（dataclass）：`index`(1 基，渲染成 `[1]`)、`chunk_id`、`source`、`score`、`text_snippet`、`page: int | None`、`metadata`。`to_dict()`：score round 4；page 与 metadata 仅非空时输出。
- `CitationGenerator`：
  - `__init__(snippet_max_length=200, include_metadata_fields=None)`：默认提取 `["title","section","chunk_index","doc_type"]`。
  - `generate(results) -> List[Citation]`：逐条 `_create_citation(idx, result)`；source 取 `metadata.source_path`（缺省 "unknown"）；page 取 `page or page_num` 并尝试 `int()`（失败置 None）；`_generate_snippet`：折叠空白 → 超长时**在词边界截断**（`cleaned[:max].rsplit(" ", 1)[0] + "..."`）。
  - `format_citation_marker(index) -> "[{index}]"`。

### 7.9 `src/core/response/response_builder.py`（约 340 行）

- **`MCPToolResponse`**（dataclass，MCP 工具统一返回结构）：
  - `content: str`（Markdown，含 `[1][2]` 引用标记）、`citations: List[Citation]`、`metadata: dict`、`is_empty: bool`、`image_contents: List[types.ImageContent]`（mcp SDK 类型）。
  - `to_dict()` → `{"content", "structuredContent": {"citations", "metadata", "isEmpty"}}`；
  - `to_mcp_content()` → content blocks 列表：**第一块必为 TextContent（最低兼容性）** → 追加全部 ImageContent → citations/metadata 非空时追加一块 TextContent（`\n---\n**References (JSON):**\n\`\`\`json ...`，JSON 里含 `has_images/image_count`）；
  - property `has_images`。
- **`ResponseBuilder`**：
  - `__init__(citation_generator=None, multimodal_assembler=None, max_results_in_content=5, snippet_max_length=300, enable_multimodal=True)`：multimodal_assembler **惰性创建**（避免循环导入，property 内 import）。
  - `build(results, query, collection=None, include_images=True) -> MCPToolResponse`：
    1. 空结果 → `_build_empty_response`（Markdown：`## 未找到相关结果` + 查询回显 + 三条建议，`is_empty=True`）；
    2. `citation_generator.generate(results)` → `_build_markdown_content`（结构：`## 检索结果` → 每条 `### [n] 结果 n` + 相关度百分比 + 来源 + 页码 + 引用块 snippet → `*...还有 N 条结果未显示*` → `## 引用来源` 列表 `**- [n] \`source\` (p.x)**`）；
    3. `_build_metadata`（query/result_count/collection）；
    4. `enable_multimodal and include_images` → `multimodal_assembler.assemble(results, collection)` 过滤出 ImageContent，metadata 加 `has_images/image_count`。
  - `_truncate_text`：词边界截断 + `...`。

### 7.10 `src/core/response/multimodal_assembler.py`（约 425 行）

**模块级常量**：`MIME_TYPE_MAP`（.png/.jpg/.jpeg/.gif/.webp/.bmp/.svg → mime）；`MAGIC_BYTES`（PNG/JPEG/GIF87a/GIF89a/RIFF/BM 前缀 → mime，扩展名不可靠时兜底）；`IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\[IMAGE:\s*([^\]]+)\]")`。

- `ImageReference`（dataclass）：`image_id / file_path / page / text_offset / text_length / caption`。
- `ImageContent`（dataclass，项目自定义，非 mcp SDK）：`image_id / data(base64) / mime_type / caption`；`to_mcp_content() -> types.ImageContent(type="image", data, mimeType)`。
- **`MultimodalAssembler`**：
  - `__init__(image_storage=None, max_images_per_result=5, include_captions=True)`。
  - `extract_image_refs(result) -> List[ImageReference]`：优先 `metadata["images"]` 结构化列表（截 max_images_per_result）；caption 从 `metadata["image_captions"]`（dict）回填；**无结构化引用时降级解析文本占位符** `[IMAGE: id]`。
  - `resolve_image_path(ref, collection=None)`：三级解析——① `ref.file_path` 存在直接用；② 注入的 ImageStorage `get_image_path(image_id)`；③ 约定路径 `data/images/{collection}/{image_id}{.png|.jpg|.jpeg|.webp}` 逐个尝试；全部失败返回 None。
  - `load_image(file_path) -> ImageContent | None`：读字节（空文件 warning 返回 None）→ `_detect_mime_type`（先扩展名、再 magic bytes、兜底 image/png）→ `base64.b64encode().decode("utf-8")`；任何异常 log 后返回 None（**图片失败绝不破坏文本响应**）。
  - `assemble_for_result(result, collection=None)`：逐图 resolve→load→`to_mcp_content()`；`include_captions=True` 且有 caption 时追加一块 `**Image Caption ({image_id}):** {caption}` TextContent。
  - `assemble(results, collection=None)`：聚合所有结果，**跨结果去重**（对 base64 前 100 字符做 hash）。
  - `has_images(result) / count_images(results)`：判定/计数辅助。

---

## 8. Libs 可插拔抽象层规格

> 分层约定：`Base*` 抽象基类定义**契约**（abstract 方法 + 共享校验器）；各 Provider 实现契约；`*Factory` 按 `settings.yaml` 的 provider 字段路由实现。全部工厂共同模式：`register_provider(name, class)`（子类校验 + name.lower() 入表）→ `create(settings, **override_kwargs)`（配置缺失 → `ValueError` 带修复指引；实例化异常包装 `RuntimeError`）→ `list_providers()`。

### 8.1 LLM 抽象（`src/libs/llm/`，11 文件）

#### 8.1.1 契约：`base_llm.py`

- `Message`（dataclass）：`role: str`（`system|user|assistant`）、`content: str`。
- `ChatResponse`（dataclass）：`content`（生成文本）、`model`、`usage: Optional[Dict[str,int]]`（prompt/completion/total_tokens）、`raw_response`（调试用原始响应）。
- `BaseLLM(ABC).chat(messages: List[Message], trace=None, **kwargs) -> ChatResponse`（abstract）。
- 共享校验 `validate_messages`：非空列表；每项 Message 实例；role 合法；content 非空白——违反抛 `ValueError`。

#### 8.1.2 契约：`base_vision_llm.py`

- `ImageInput`（dataclass）：`path / data(bytes) / base64` **三者必须且只能提供一个**（`__post_init__` 校验），`mime_type="image/png"`。
- `BaseVisionLLM(ABC).chat_with_image(text: str, image: ImageInput, messages=None, trace=None, **kwargs) -> ChatResponse`。
- 共享方法：`validate_text` / `validate_image` / `preprocess_image(image, max_size=None) -> ImageInput`（**扩展点**，默认原样返回）。

#### 8.1.3 文本 LLM 四实现——共同形态

**全部不使用 openai SDK**：方法内**延迟 `import httpx`**、同步 `httpx.Client` 单次 POST、**无重试**；每类专属异常 `<Name>LLMError(RuntimeError)`；统一 `_parse_error_response`（JSON 错误体 `error.message` → `error` → 纯文本 → "Unknown error"）。`chat()` 五步：`validate_messages` → 参数合成（temperature/max_tokens/model 取 `kwargs` 否则实例默认）→ 消息转 `[{"role","content"}]` → `_call_api` → 解析 `choices[0].message.content` + `usage` 构造 `ChatResponse`（`KeyError` → 专属异常 "Unexpected response format"）。

| 实现类 | URL 构造 | 认证 | API Key 解析链 | base_url 来源 | 超时 | 特殊点 |
|--------|----------|------|----------------|----------------|------|--------|
| `OpenAILLM` | `{base_url}/chat/completions`（有 api_version 时加 `?api-version=`） | Azure 兼容模式 `api-key` 头；标准模式 `Authorization: Bearer` | 显式参数 → `settings.llm.api_key` → env `OPENAI_API_KEY` | 显式参数 → Azure 分支（`settings.llm.azure_endpoint` 存在时构造 `{endpoint}/openai/deployments/{deployment}`）→ 默认 `https://api.openai.com/v1` | 60s | **不读 yaml 的 llm.base_url** |
| `AzureLLM` | `{endpoint}/openai/deployments/{deployment}/chat/completions?api-version={v}` | `api-key` 头 | 显式 → `settings.llm.api_key` → env `AZURE_OPENAI_API_KEY` | endpoint：显式 → `settings.llm.azure_endpoint` → env `AZURE_OPENAI_ENDPOINT` | 60s | **payload 不含 model**（deployment 由 URL 路由）；api_version 默认 `2024-02-15-preview` |
| `DeepSeekLLM` | `{base_url}/chat/completions` | Bearer | 显式参数 → env `DEEPSEEK_API_KEY`（**不读 settings.llm.api_key**） | 显式参数 → 固定 `https://api.deepseek.com` | 60s | 与 OpenAI 标准模式同构 |
| `OllamaLLM` | `{base_url}/api/chat` | 无认证 | 无需 | 显式 → env `OLLAMA_BASE_URL` → `http://localhost:11434` | **120s**（本地推理放宽） | payload `{model, messages, stream:False, options:{temperature, num_predict}}`——**max_tokens 映射为 num_predict**；响应解析特化：`message.content` 优先、`response` 回退、`eval_count/prompt_eval_count` 自拼 usage；ConnectError 给"确认 ollama serve 在跑"友好提示 |

#### 8.1.4 Vision LLM 三实现

**图片传递统一形态**：user 消息的 content 为列表 `[{"type":"text","text":...}, {"type":"image_url","image_url":{"url": f"data:{mime};base64,{b64}"}}]`（data URL 内嵌 base64）。

- `OpenAIVisionLLM`：model 解析 `vision_llm.deployment_name → vision_llm.model → settings.llm.model`；**temperature/max_tokens 读 settings.llm**（有意为之：这两个值只从 llm 段读取，vision 段不覆盖）；`max_image_size` 解析链 显式参数 → `vision_llm.max_image_size` → 2048；API Key 四级回退 显式 → `vision_llm.api_key` → `settings.llm.api_key` → env `OPENAI_API_KEY`；Azure 兼容自动检测（先查 vision_llm 段再回退 llm 段的 `azure_endpoint`）。`preprocess_image`：PIL 缺失时静默跳过；宽高均超限才按 `min(max_w/w, max_h/h)` 等比 LANCZOS 缩放，**保留原格式**重编码；`base64` 源跳过预处理。`_get_image_base64`：base64 直用 / data 编码 / path 读盘编码。httpx 60s。
- `AzureVisionLLM`：**全库唯一使用 `requests` 的类**（模块顶部 `import requests`）；URL `{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=`；`api-key` 头；payload 不含 model；`requests.post(..., timeout=60)` + `raise_for_status`；API Key：显式 → `vision_llm.api_key` → env `AZURE_OPENAI_API_KEY`（**不回退 settings.llm.api_key**）；Endpoint：显式 → `vision_llm.azure_endpoint` → env → `settings.llm.azure_endpoint`；api_version 默认 `2024-02-15-preview`。
- `DeepSeekVisionLLM(OpenAIVisionLLM)`：**继承复用，只重写 URL/Key 解析**；总是显式传 base_url（链：显式参数 → `vision_llm.base_url` → `settings.llm.base_url` → `https://api.deepseek.com`），**避免父类误入 Azure 兼容模式**（这个动机必须写进类 docstring）；Key：显式 → `vision_llm.api_key` → env `DEEPSEEK_API_KEY`；`DeepSeekVisionLLMError` 继承 `OpenAIVisionLLMError`。

#### 8.1.5 `llm_factory.py`

- `LLMFactory.create(cls, settings, **override_kwargs) -> BaseLLM`：读 `settings.llm.provider.lower()` → 查 `_PROVIDERS` → 实例化（**实例化异常包装 RuntimeError**——缺 Key 的 ValueError 会变 RuntimeError）。
- `LLMFactory.create_vision_llm(cls, settings, **override_kwargs) -> BaseVisionLLM`：**provider 读 `settings.vision_llm.provider`，回退 `settings.llm.provider`**。
- **注册机制（重要差异）**：文本 provider（openai/azure/deepseek/ollama）在 **`src/libs/llm/__init__.py` 包导入时**注册；vision provider（azure/openai/deepseek）在 **llm_factory 模块尾部自注册**。⚠️ 工厂本身**不检查 `vision_llm.enabled`**——enabled 的开关作用由消费方 `ImageCaptioner.__init__` 实现（见 9.6.4）。
- 辅助：`register_provider / register_vision_provider / list_providers / list_vision_providers`。

### 8.2 Embedding 抽象（`src/libs/embedding/`，5 文件）

- `BaseEmbedding.embed(texts: List[str], trace=None, **kwargs) -> List[List[float]]`（abstract；**外层长度必须等于 len(texts)**）；共享 `validate_texts`（非空列表、每项非空白 str）；`get_dimension()` 基类直接 `NotImplementedError`，**子类必须覆写**。

| 实现 | 客户端 | 请求 | Key/URL 解析 | get_dimension |
|------|--------|------|--------------|---------------|
| `OpenAIEmbedding` | **openai SDK**（延迟 `from openai import OpenAI`；ImportError → RuntimeError 提示 pip install openai） | `client.embeddings.create(input=texts, model=..., [dimensions=...])`；**dimensions 仅当模型名以 `text-embedding-3` 开头才附加**（ada-002 不支持） | 显式 → `settings.embedding.api_key` → env `OPENAI_API_KEY`；base_url：显式 → Azure 兼容（`azure_endpoint` 存在时 `{endpoint}/openai/deployments/{deployment}` + `default_query={"api-version":...}` + `default_headers={"api-key":...}`）→ **`settings.embedding.base_url`** → `https://api.openai.com/v1` | dimensions 配置直返；否则查表 `{text-embedding-3-small:1536, text-embedding-3-large:3072, text-embedding-ada-002:1536}`；未知 None |
| `AzureEmbedding` | openai SDK `AzureOpenAI` | `model=` 传 **deployment 名**；dimensions 仅当 deployment 名含 `text-embedding-3` | Key：显式 → `settings.embedding.api_key` → env `AZURE_OPENAI_API_KEY` → env `OPENAI_API_KEY`；endpoint：显式 → `settings.embedding.azure_endpoint` → env `AZURE_OPENAI_ENDPOINT`；api_version 默认 **`2024-02-01`**（与 LLM 侧不同） | deployment 名**最长优先子串匹配**（`my-...-3-large-prod` 命中 3072） |
| `OllamaEmbedding` | httpx | **逐条串行 POST** `{base_url}/api/embeddings`，payload `{model, prompt: text}`（旧单条接口，无批量）；中途失败**整批终止** | base_url：显式 → env `OLLAMA_BASE_URL` → `http://localhost:11434`；timeout 120s | 直接返回配置的 `settings.embedding.dimensions`（默认 768） |

- `EmbeddingFactory.create(cls, settings, **override_kwargs)`：`settings.embedding.provider.lower()` → 注册表（openai/azure/ollama，**模块尾部自注册**）→ 实例化异常包装 RuntimeError。

### 8.3 Loader 抽象（`src/libs/loader/`，4 文件）

#### 8.3.1 `base_loader.py`

- `BaseLoader(ABC).load(file_path: str | Path) -> Document`（abstract；Document.metadata 必含 source_path）；异常约定：`FileNotFoundError`（不存在）/ `ValueError`（非文件/格式不支持）/ `RuntimeError`（解析致命失败）。
- `_validate_file`（static）：resolve → 存在性 → is_file 校验。

#### 8.3.2 `file_integrity.py`（约 260 行，摄取幂等性的根基）

**`FileIntegrityChecker(ABC)`** 六方法契约：

| 方法 | 输入 → 输出 |
|------|-------------|
| `compute_sha256(file_path) -> str` | 路径 → 64 位 hex；不存在 `FileNotFoundError` |
| `should_skip(file_hash) -> bool` | True=此前已成功处理可跳过 |
| `mark_success(file_hash, file_path, collection=None)` | 写 success 记录（幂等 upsert） |
| `mark_failed(file_hash, file_path, error_msg)` | 写 failed 记录（**失败不阻止重试**） |
| `remove_record(file_hash) -> bool` | True=删除了一条；False=本不存在 |
| `list_processed(collection=None) -> List[Dict]` | 全部 success 记录，键 `file_hash/file_path/collection/processed_at/updated_at`，按 processed_at ASC |

**`SQLiteIntegrityChecker(FileIntegrityChecker)`**：

- 表结构（`_ensure_database` 建库建表，`PRAGMA journal_mode=WAL`，建 `idx_status` 索引）：

```sql
CREATE TABLE IF NOT EXISTS ingestion_history (
    file_hash    TEXT PRIMARY KEY,   -- SHA256，幂等键
    file_path    TEXT NOT NULL,
    status       TEXT NOT NULL,      -- 'success' | 'failed'
    collection   TEXT,
    error_msg    TEXT,               -- 成功时置 NULL
    processed_at TEXT NOT NULL,      -- 首次时间（UPDATE 保留）
    updated_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_status ON ingestion_history(status);
```

- `compute_sha256`：**64KB 分块**读取（`iter(lambda: f.read(65536), b"")`）防大文件占内存；读取异常包装 `IOError`。
- `should_skip`：`SELECT status WHERE file_hash=?` → 仅 `'success'` 才 True（failed 允许重试）。
- `mark_success`：先查 `processed_at` 是否已存在（**保留首建时间**）；存在 → UPDATE（status='success'、error_msg=NULL、updated_at=now）；不存在 → INSERT（processed_at=updated_at=now，UTC ISO）。`mark_failed` 对称（UPDATE 分支**不改 collection**，INSERT 分支 collection=NULL——有意的不对称，按此实现）。
- 其余方法按契约实现；**每次操作新建短生命周期 sqlite3 连接**（try/finally 关闭）；`sqlite3.Error` 统一包装 `RuntimeError`；`close()` + `__del__` 兜底关连接。

#### 8.3.3 `pdf_loader.py`（约 330 行）

- **依赖探测（模块级）**：`MarkItDown`（硬依赖，缺失 → `__init__` 抛 ImportError）；`fitz/PyMuPDF`（软依赖，缺失 → 跳过图片提取只 warning）；`PIL.Image`（直接导入，图片尺寸读取）。
- **`PdfLoader.__init__(extract_images=True, image_storage_dir="data/images")`**。
- **`load(file_path) -> Document`** 八步：
  1. `_validate_file` + 后缀必须 `.pdf`（`ValueError`）；
  2. `doc_hash = _compute_file_hash(path)`（SHA256，8KB 分块）；`doc_id = f"doc_{doc_hash[:16]}"`；
  3. `self._markitdown.convert(str(path))` → `result.text_content`（无该属性退化 `str(result)`）；失败 → `RuntimeError("PDF parsing failed: ...")`（**文本解析失败是致命的**）；
  4. metadata 初始化 `{"source_path", "doc_type":"pdf", "doc_hash"}`；
  5. `_extract_title(text)`：前 20 行内首个 `# ` 一级标题 → 回退前 10 行首个非空行 → 都无则不设 title 键；
  6. `extract_images=True` 时 `_extract_and_process_images(path, text, doc_hash)` → `(text, images_metadata)`；**整个调用包 try/except，任何图片异常仅 warning，继续纯文本**（双保险）；
  7. images_metadata 非空 → `metadata["images"] = images_metadata`；
  8. 返回 `Document(id=doc_id, text=text, metadata=metadata)`。
- **`_extract_and_process_images`**（图片提取完整算法）：
  1. `PYMUPDF_AVAILABLE=False` → warning + 返回原文与空列表；
  2. `image_dir = image_storage_dir / doc_hash`（`data/images/{collection}/{doc_hash}/`，mkdir）；
  3. `fitz.open` → 逐页 `page.get_images(full=True)` → 逐图 `doc.extract_image(xref)` 取 `image/ext`；
  4. `image_id = f"{doc_hash[:8]}_{page_num+1}_{img_index+1}"`（1 基页码/序号）；文件名 `{image_id}.{原始ext}` 落盘（**不转码**）；
  5. PIL 读 `(width, height)`（失败 `(0,0)`）；
  6. **占位符插入（简化实现，必须注释说明）**：`text += f"\n[IMAGE: {image_id}]\n"` **统一追加到全文末尾**（不是按真实页边界插入）；`text_offset = 插入位置+1`，`text_length = len(placeholder)`；
  7. 图片元数据项：`{"id", "path"(相对 cwd 优先，否则绝对), "page"(1 基), "text_offset", "text_length", "position":{width,height,page,index(0 基)}}`；
  8. 单图失败 → warning + continue；整体失败 → 返回**原始** text 与空列表。

### 8.4 Splitter 抽象（`src/libs/splitter/`，4 文件）

- `BaseSplitter(ABC).split_text(text: str, trace=None, **kwargs) -> List[str]`（**返回纯字符串列表，不构造 Chunk 对象**——Chunk 组装是 `DocumentChunker` 的职责，见 9.3）；共享 `validate_text` / `validate_chunks`。
- `RecursiveSplitter(BaseSplitter)`：
  - `DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]`（段落→行→句末→逗号→空格→逐字符，Markdown 感知）；
  - `__init__(settings, chunk_size=None, chunk_overlap=None, separators=None, **kwargs)`：**chunk_size/overlap 解析链：显式参数 → `settings.ingestion.chunk_size/chunk_overlap`**；校验 size 正 int、overlap 非负、`overlap < size`；构造 `RecursiveCharacterTextSplitter(chunk_size, chunk_overlap, separators, length_function=len, is_separator_regex=False)`；
  - `split_text`：校验 → LangChain 切分 → **空返回时回退 `[text]`**（保证至少一个 chunk）→ `validate_chunks` → 异常包装 `RuntimeError`（消息附文本长度/参数上下文）。
- `SplitterFactory`：`settings.ingestion.splitter.lower()` → `"recursive"` → RecursiveSplitter；**模块导入尾部自注册**（langchain 缺失时静默跳过注册）。

### 8.5 VectorStore 抽象（`src/libs/vector_store/`，4 文件）

- `BaseVectorStore(ABC)` 契约：
  - `upsert(records: List[dict], trace=None, **kwargs) -> None`：每条必含 `'id'`(str) 与 `'vector'`(非空 list)，`'metadata'` 可选；**幂等语义**；共享 `validate_records`。
  - `query(vector, top_k=10, filters=None, trace=None, **kwargs) -> List[dict]`：返回相似度降序，每项 `{'id','score','metadata'}`（score 越高越相似）；共享 `validate_query_vector`。
  - 可选方法（基类默认 `NotImplementedError`）：`delete(ids)` / `clear(collection_name)` / `get_by_ids(ids)`（**未命中位置返回 `{}`，顺序与输入一致**——SparseRetriever 依赖此不变量）。
- `ChromaStore(BaseVectorStore)`（约 300 行）：
  - **模块级并发防护（必须实现并写长注释）**：`_CHROMA_CLIENT_LOCK = threading.Lock()` + `_CHROMA_CLIENTS: Dict[str, client]` 路径级共享缓存——ChromaDB 共享 client 非线程安全，同路径多 PersistentClient 会触发 Rust 绑定销毁错误，而 MCP Server 经 `asyncio.to_thread` 并发执行管道。
  - `__init__(settings, **kwargs)`：collection 名解析 `kwargs['collection_name'] → settings.vector_store.collection_name → "knowledge_hub"`；persist 目录经 `resolve_path` + mkdir；**持锁**查缓存/建 `chromadb.PersistentClient(path, settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True))`；`get_or_create_collection(name, metadata={"hnsw:space": "cosine"})`（**度量固定 cosine**）。
  - `upsert`：四列并行组装 ids/embeddings/metadatas/documents；metadata 经 `_sanitize_metadata`（Chroma 只收标量：原生直通、None 跳过、list/tuple → 逗号串、其余 str() 兜底；**清洗后为空填 `{'_placeholder': 'true'}`**）；**documents 列存 `metadata['text']`**（缺失退化 id）；调 `collection.upsert(...)`——**Chroma upsert 按 id 覆盖写，天然幂等**。
  - `query`：filters → `_build_where_clause`（**当前仅精确等值**；值本身是 dict 如 `{'$eq':...}` 则视为操作符格式原样透传）；`collection.query(query_embeddings=[vector], n_results=top_k, where=..., include=["metadatas","distances","documents"])`；嵌套结果取 `[0]` 展平；**分数换算 `score = max(0.0, 1.0 - distance/2.0)`**（cosine 距离 0=相同 → 1 分，2=相反 → 0 分，截断到 [0,1]）；输出 `{'id','score','text','metadata'}`。
  - `delete(ids)`：空列表 `ValueError`；`collection.delete(ids=[str...])`。
  - `delete_by_metadata(filter_dict) -> int`：空过滤 `ValueError`；`collection.get(where=..., include=[])` 只取 ids → `collection.delete(ids=matching)` → **返回删除条数**。
  - `clear(collection_name=None)`：`delete_collection` + 重建同名空 collection（Chroma 最高效清空方式）。
  - `get_by_ids(ids)`：`collection.get(ids=str_ids, include=["metadatas","documents"])` → O(1) 映射 → **按输入顺序输出，未命中位置 `{}`**。
  - `get_collection_stats()`：`{'count','name','metadata'}`。
  - ⚠️ **无 `get_all` / `get_by_metadata` 方法**——全量读走 `collection.get`（由上层 DataService 直接用 `self._chroma.collection.get(where=...)`）。
- `VectorStoreFactory`：`settings.vector_store.provider.lower()` → `"chroma"`；**注册发生在 `vector_store/__init__.py` 包导入时**（工厂文件本身不注册——与 LLM 文本 provider 同模式）。

### 8.6 Reranker 抽象（`src/libs/reranker/`，5 文件）

- `BaseReranker(ABC).rerank(query: str, candidates: List[dict], trace=None, **kwargs) -> List[dict]`（候选是字典格式 `{id,text,score,metadata}`）；共享 `validate_query` / `validate_candidates`。
- `NoneReranker(BaseReranker)`：`rerank` 校验后 `return list(candidates)`——原顺序浅拷贝直通。
- `CrossEncoderReranker`（约 220 行）：
  - `__init__(settings, model=None, timeout=10.0, **kwargs)`：model 非 None 直接注入（测试通道）；否则延迟 `from sentence_transformers import CrossEncoder` → `CrossEncoder(settings.rerank.model)`（如 `cross-encoder/ms-marco-MiniLM-L-6-v2`）；全部异常包装 `CrossEncoderRerankError(RuntimeError)`。⚠️ `timeout` **仅保存为属性、不实现强制超时**——它的语义是暴露给上游的降级提示信号，不是运行期熔断。
  - `rerank`：`top_k = kwargs.get("top_k", len(candidates))`；`_prepare_pairs`（候选文本兼容 `text`/`content` 键）；`_score_pairs`：**`model.predict(pairs)` 一次性批量打分**（numpy → tolist）；`_attach_scores_and_sort`：浅拷贝候选 + 写 `rerank_score` + 按 rerank_score 降序 + 切 top_k；**失败抛 `CrossEncoderRerankError`，不做内部降级**——降级决策交上游 CoreReranker（7.7）。
- `LLMReranker`（约 280 行）：
  - `__init__(settings, prompt_path=None, llm=None, **kwargs)`：**prompt 路径 `config/prompts/rerank.txt`**（经 resolve_path）；llm 缺省 `LLMFactory.create(settings)`；模板缺失包装 `LLMRerankError`。
  - `rerank`：校验 → **单候选短路直接返回** → `_build_rerank_prompt`（模板 + `Query: {query}` + `Passages:` 编号列表（无 id 候选用 `passage_{i}` 兜底）+ 硬编码追加"输出 JSON 数组"指令）→ `[Message(role="user", content=prompt)]` → `llm.chat` → `_parse_llm_response` → `_map_results_to_candidates`。
  - `_parse_llm_response`：strip → **剥 Markdown 代码围栏**（```json/```）→ `json.loads`（失败 `LLMRerankError` 附响应前 200 字符）→ **必须是数组**，逐项 dict 且含 `passage_id` + 数值型 `score`（否则 `LLMRerankError`）。
  - `_map_results_to_candidates`：按 passage_id 匹配浅拷贝并写 `rerank_score`；**未知 passage_id 静默丢弃**；结果按 rerank_score 降序。
  - 失败统一抛 `LLMRerankError`，不做内部降级。
- `RerankerFactory.create(settings, **override_kwargs)`：**懒注册** llm/cross_encoder；`enabled=False 或 provider=="none"` → 直接 `NoneReranker`；未命中注册表 `ValueError` 列可用项；实例化异常包装 `RuntimeError`。

### 8.7 Evaluator 抽象（`src/libs/evaluator/`，4 文件）

- `BaseEvaluator(ABC).evaluate(query, retrieved_chunks, generated_answer=None, ground_truth=None, trace=None, **kwargs) -> Dict[str, float]`（**指标名 → float**）；共享 `validate_query` / `validate_retrieved_chunks`（空列表 → ValueError）。
- `NoneEvaluator`：仅校验，返回 `{}`。
- `CustomEvaluator`：`SUPPORTED_METRICS = {"hit_rate","mrr"}`；`_ID_FIELDS = ("id","chunk_id","document_id","doc_id")` 按序探测。
  - `__init__(settings=None, metrics=None, **kwargs)`：metrics 缺省读 `settings.evaluation.metrics`；空 → 默认 `["hit_rate","mrr"]`；含不支持项 → `ValueError`。
  - `evaluate`：提取 retrieved_ids（`_extract_ids`：str 直收 / dict 按序探测 ID 字段 / 有 `.id` 属性对象；否则 `ValueError`）；ground_truth 多形态适配（None→[]；str→[值]；dict 含 `"ids"` 键→按 id 列表；list→列表提取；其他 `ValueError`）。
  - `_compute_hit_rate`：二值——retrieved 与 ground_truth 有任一交集 → 1.0 否则 0.0（gt 空 → 0.0）。
  - `_compute_mrr`：1 基排名找首个命中 → `1.0/rank`；全不命中 0.0（gt 空 → 0.0）。
- `EvaluatorFactory`：`_PROVIDERS = {"custom": CustomEvaluator}` 即时注册 + `_LAZY_PROVIDERS = {"ragas": ..., "composite": ...}`（**懒导入**避免硬依赖：ragas → `src.observability.evaluation.ragas_evaluator`，composite → `...composite_evaluator`）；`create` 兼容**双形态 settings**（有 `.evaluation` 属性的完整 Settings，或裸 EvaluationSettings）；`enabled=False 或 provider ∈ {none, disabled}` → `NoneEvaluator`；懒导入 ImportError → 包装 `ValueError` 提示缺依赖。

### 8.8 各工厂 provider 路由总表（实现核对表）

| 工厂 | 配置键 | 值 → 实现类 |
|------|--------|-------------|
| `LLMFactory` | `llm.provider` | openai→OpenAILLM / azure→AzureLLM / deepseek→DeepSeekLLM / ollama→OllamaLLM（**包 __init__ 注册**） |
| `LLMFactory` vision | `vision_llm.provider`（回退 `llm.provider`） | azure→AzureVisionLLM / openai→OpenAIVisionLLM / deepseek→DeepSeekVisionLLM（**工厂模块自注册**） |
| `EmbeddingFactory` | `embedding.provider` | openai→OpenAIEmbedding / azure→AzureEmbedding / ollama→OllamaEmbedding（**工厂模块自注册**） |
| `SplitterFactory` | `ingestion.splitter` | recursive→RecursiveSplitter（**工厂模块自注册**） |
| `VectorStoreFactory` | `vector_store.provider` | chroma→ChromaStore（**包 __init__ 注册**） |
| `RerankerFactory` | `rerank.provider` + `rerank.enabled` | none/禁用→NoneReranker / cross_encoder→CrossEncoderReranker / llm→LLMReranker（**懒注册**） |
| `EvaluatorFactory` | `evaluation.provider` + `.enabled` | none/disabled/禁用→NoneEvaluator / custom→CustomEvaluator / ragas→RagasEvaluator / composite→CompositeEvaluator（**懒导入**） |

### 8.9 工程注意事项与既定行为（按规格实现，禁止"顺手优化"）

以下行为是**规格的一部分**（有意的设计取舍或边界行为），实现时照做，不得擅自"改进"：

1. `OpenAIVisionLLM` 的 temperature/max_tokens 只从 `settings.llm` 读取，vision 段不覆盖。
2. `AzureVisionLLM` 构造中 deployment_name 存在两级赋值，以最终一级为准。
3. 文本 LLM provider 注册在包 `__init__`，vision/embedding/splitter 注册在工厂模块自身——保持各注册位置不变。
4. 图片压缩后沿用入参 mime_type，不做二次探测。
5. `CrossEncoderReranker.timeout` 仅保存为属性，不实现强制超时（语义见 8.6）。
6. 两个 reranker 后端均不做内部降级（抛专用错误，由 CoreReranker 统一决策回退）。
7. `mark_failed` 的 UPDATE 分支不清除旧 collection 值。
8. `ChromaStore` 不提供 `get_all`/`get_by_metadata`——对应能力由 `collection.get` 与 `delete_by_metadata` 覆盖。
9. 两处 SHA256 分块大小不同（64KB / 8KB），均为全文哈希、结果一致，不必统一。
10. 图片 ID 的页码/序号使用 1 基。

---

## 9. Ingestion 摄取流水线规格

> 离线链路。一次 `run()` = 六阶段串行；三重幂等（文件 SHA256 / 确定性 chunk ID / upsert 语义）；处处降级（LLM 失败→规则，Vision 失败→跳过，图片失败→纯文本）；全程 trace。

### 9.1 `PipelineResult` 与 `IngestionPipeline.__init__`

**`PipelineResult`**：`success / file_path / doc_id(=文件SHA256全量) / chunk_count / image_count / vector_ids(None→[]) / error / stages(None→{})`；`to_dict()` 中 vector_ids 输出为 `vector_ids_count`（数量而非列表）。

**`IngestionPipeline.__init__(settings, collection="default", force=False)`** 按序实例化 12 个组件（全部存实例属性）：

| # | 组件 | 构造参数 / 路径 |
|---|------|-----------------|
| 1 | `SQLiteIntegrityChecker` | `db_path=resolve_path("data/db/ingestion_history.db")` |
| 2 | `PdfLoader` | `extract_images=True, image_storage_dir=resolve_path(f"data/images/{collection}")` |
| 3 | `DocumentChunker(settings)` | 内部 `SplitterFactory.create(settings)` |
| 4–6 | `ChunkRefiner / MetadataEnricher / ImageCaptioner` | 各 `(settings)` |
| 7 | `DenseEncoder(EmbeddingFactory.create(settings), batch_size=settings.ingestion.batch_size 或 100)` | |
| 8 | `SparseEncoder()` | 无参（min_term_length=2, lowercase=True） |
| 9 | `BatchProcessor(dense_encoder, sparse_encoder, batch_size)` | |
| 10 | `VectorUpserter(settings, collection_name=collection)` | 内部 `VectorStoreFactory.create(settings, collection_name=...)` |
| 11 | `BM25Indexer(index_dir=resolve_path(f"data/db/bm25/{collection}"))` | 索引文件 `data/db/bm25/{collection}/{collection}_bm25.json` |
| 12 | `ImageStorage(db_path=resolve_path("data/db/image_index.db"), images_root=resolve_path("data/images"))` | |

`close()` 只关 `image_storage`。模块级便捷函数 `run_pipeline(file_path, settings_path=None, collection="default", force=False) -> PipelineResult`。

### 9.2 `run()` 六阶段（`on_progress: Callable[[str, int, int], None] | None`，`total=6`，**每阶段开始时**触发：`(integrity,1)→(load,2)→(split,3)→(transform,4)→(embed,5)→(upsert,6)`）

**Stage 1 — integrity（前置去重）**：`file_hash = integrity_checker.compute_sha256(file_path)`（此即 doc_id）；`not force and should_skip(file_hash)`（仅 status='success' 命中）→ **直接返回** `PipelineResult(success=True, stages={"integrity": {"skipped": True, "reason": "already_processed"}})`，后续全部跳过（**零成本增量更新**）；未跳过 → `stages["integrity"] = {"file_hash", "skipped": False}`。此阶段无 trace 埋点。

**Stage 2 — load**：`loader.load(file_path)` → `Document(id="doc_{hash16}", text=Markdown+图片占位符, metadata含 images)`；trace 埋点 `load`：`{method:"markitdown", doc_id, text_length, image_count, text_preview=全文}`。

**Stage 3 — split**：`chunker.split_document(document)` → `List[Chunk]`；trace 埋点 `split`：`{method:"recursive", chunk_count, avg_chunk_size(整除), chunks:[{chunk_id,text,char_len,chunk_index}]}`。

**Stage 4 — transform（4a→4b→4c 串行，后者吃前者输出）**：
1. 快照 `_pre_refine_texts = {c.id: c.text}`（供 trace 前后对比）；
2. `chunks = chunk_refiner.transform(chunks, trace)`；统计 `refined_by_llm / refined_by_rule`（按 `metadata["refined_by"]`）；
3. `chunks = metadata_enricher.transform(chunks, trace)`；统计 `enriched_by_llm / enriched_by_rule`；
4. `chunks = image_captioner.transform(chunks, trace)`；统计 `captioned_chunks`（有 `metadata["image_captions"]` 的 chunk 数）；
5. trace 埋点 `transform`（**整段计时**）：`{method:"refine+enrich+caption", refined_by_llm, refined_by_rule, enriched_by_llm, enriched_by_rule, captioned_chunks, chunks:[{chunk_id, text_before, text_after, char_len, refined_by, enriched_by, title, tags, summary}]}`。

**Stage 5 — embed**：`batch_result = batch_processor.process(chunks, trace)` → `dense_vectors`（与 chunks 对齐）+ `sparse_stats`；trace 埋点 `embed`：`{method:"batch_processor", dense_vector_count, dense_dimension, sparse_doc_count, chunks:[{chunk_id, char_len, dense_dim, doc_length, unique_terms, top_terms:[{term,freq} 词频Top-10]}]}`。

**Stage 6 — upsert（6a→6b→6c）**：
1. `vector_ids = vector_upserter.upsert(chunks, dense_vectors, trace)`——**向量库 ID 与 chunk.id 是两套**（见 9.5.1）；
2. **ID 对齐（关键不变量）**：`for stat, vid in zip(sparse_stats, vector_ids): stat["chunk_id"] = vid`——把 BM25 的 chunk_id 覆写为 Chroma 向量 ID，SparseRetriever 命中后才能用 `get_by_ids` 回查正文；
3. `bm25_indexer.add_documents(sparse_stats, collection, doc_id=document.id, trace=trace)`；
4. 图片索引登记：对 `document.metadata["images"]` 中文件存在的每张 `image_storage.register_image(image_id, file_path, collection, doc_hash=file_hash, page_num)`（**图片文件本身已在 Stage 2 落盘，此处仅登记 SQLite 索引**）；
5. trace 埋点 `upsert`：`{dense_store:{backend:"ChromaDB",collection,count,path:"data/db/chroma/"}, sparse_store:{backend:"BM25",collection,count,path}, image_store:{backend:"ImageStorage (JSON index)", count, images:[{image_id,file_path,page,doc_hash}]}, chunk_mapping:[{chunk_id,vector_id,collection,store:"ChromaDB"}]}`。

**收尾**：成功 → `mark_success(file_hash, file_path, collection)`（闭环：前置查 + 后置写）；异常 → `mark_failed(file_hash, file_path, str(e))` 并返回失败 PipelineResult（**失败不写 success，允许重试**）。

### 9.3 `chunking/document_chunker.py`

- `__init__(settings)`：`self._splitter = SplitterFactory.create(settings)`。
- `split_document(document: Document) -> List[Chunk]`：空文本 `ValueError`；`splitter.split_text(document.text)` 得字符串列表（空 → `ValueError`）；逐片段构造 `Chunk(id=_generate_chunk_id(...), text, metadata=_inherit_metadata(...))`。
- **`_generate_chunk_id(doc_id, index, text)`（chunk.id 精确算法）**：

```
content_hash = sha256(text.encode("utf-8")).hexdigest()[:8]
chunk_id = f"{doc_id}_{index:04d}_{content_hash}"        # 例：doc_1234..._0003_c0535e4b
```

- `_inherit_metadata(document, chunk_index, chunk_text)`：`document.metadata.copy()` → **pop 掉文档级 "images"** → 加 `chunk_index`(0 基)、`source_ref=document.id` → 正则 `\[IMAGE:\s*([^\]]+)\]` 从 chunk 文本提 `image_refs` → 引用非空且文档有 images 时，把**被引用图片的完整元数据**放进 `chunk_metadata["images"]`（供 ImageCaptioner 取 path），并设 `page_num = 首张被引用图的 page`。

### 9.4 Transform 层（`transform/`）

#### 9.4.0 `BaseTransform(ABC)`

唯一抽象方法 `transform(chunks: List[Chunk], trace=None) -> List[Chunk]`；契约：输出与输入**等长且保序**；单个 chunk 失败不得中断其他 chunk（兜底返回原 chunk / 最小 metadata）。

#### 9.4.1 `ChunkRefiner`（chunk_refiner.py）

- 配置：`ingestion.chunk_refiner.use_llm`（默认 False）、`ingestion.chunk_refiner.prompt_path`（默认 `config/prompts/chunk_refinement.txt`）。
- `llm` property 懒加载：`LLMFactory.create(settings)`，**失败 → use_llm=False 仅规则**。
- `transform`：`use_llm and llm` → **并行**（`ThreadPoolExecutor(max_workers=min(5, len(chunks)))`，结果按索引回填保序）；否则串行。
- 单 chunk 流程：**永远先 `_rule_based_refine`** → 启用 LLM 时 `_llm_refine` 成功则用 LLM 文本（`metadata["refined_by"]="llm"`），失败/空则用规则文本（`refined_by="rule"`，串行路径另写 `refine_fallback_reason="llm_failed"`）；异常 → 返回原 chunk（`refined_by="error"`）。**新建 Chunk 对象**（保留原 id/metadata，追加 refined_by）。
- **`_rule_based_refine` 规则清洗顺序（7 步，必须一致）**：① 提取 ```…``` 代码块替换为 `__CODE_BLOCK_{i}__` 占位；② 删页眉页脚块（正则 `─{10,}.*?(?:Page \d+|Footer|Section \d+|©|Confidential).*?─{10,}`，IGNORECASE|DOTALL）+ 残余 `─{10,}` 分隔线；③ 删 HTML 注释 `<!--.*?-->`；④ 删 HTML 标签 `<[^>]+>`（保留内容）；⑤ 多空格折叠、3+ 换行折叠为 2、逐行 rstrip；⑥ 还原代码块；⑦ 整体 strip。
- `_llm_refine`：prompt = `template.replace('{text}', text)`（**str.replace 而非 format**——chunk 文本含 `{` 也安全；模板缺 `{text}` 占位返回 None）；`[Message(role="user")]` → `llm.chat(messages, trace=trace)` → 取 `.content`。
- trace：`record_stage("chunk_refiner", {total_chunks, success_count, llm_enhanced_count, fallback_count, use_llm, parallel, [max_workers]})`。

#### 9.4.2 `MetadataEnricher`（metadata_enricher.py）

- 配置：`ingestion.metadata_enricher.use_llm` / `prompt_path`（默认 `config/prompts/metadata_enrichment.txt`）；构造兼容 dataclass 与 dict 两种 ingestion 配置形态。
- transform：同 Refiner 的并行/串行双路径；每 chunk：**永远先 `_rule_based_enrich`** → 可选 `_llm_enrich` 成功用 LLM 结果（`enriched_by="llm"`），失败回退规则结果（`enriched_by="rule"` + `enrich_fallback_reason`）；最终 metadata = `{**原, **enriched, "enriched_by": ...}`。
- 规则提取三件套：
  - `_extract_title`：优先 Markdown 标题 `^#{1,6}\s+(.+)$`（MULTILINE）→ 首行（≤100 字符且不以 `./,/;` 结尾）→ 首句（≤150）→ 前 100 字符兜底；空文本 `"Untitled"`。
  - `_extract_summary(text, max_sentences=3)`：`(?<=[.!?])\s+` 切句取前 3，>500 截 497+"..."。
  - `_extract_tags(text, max_tags=10)`：大写词组前 5 + camelCase/snake_case 标识符前 5 + Markdown 强调关键词前 5，合并去重排序截 10。
- `_llm_enrich`：`template.replace("{chunk_text}", text[:2000])`（**截断 2000 字符**）→ `llm.chat`（**无 trace 透传**——有意为之）→ `_parse_llm_response`。
- `_parse_llm_response`（对应 9.7.2 模板的固定三行格式）：正则 `Title:\s*(.+?)(?:\n|$)`、`Summary:\s*(.+?)(?:\n(?:Tags:|$))`（DOTALL）、`Tags:\s*(.+?)(?:\n|$)`（逗号拆分）；title 空 → `'Untitled'`；summary 空 → 响应前 500 字符兜底。
- 异常兜底：最小 metadata `{**原, title:'Untitled', summary:前100+'...', tags:[], enriched_by:'error', enrich_error}`。
- `_load_prompt`：文件不存在**直接抛 FileNotFoundError**（与 Refiner 返回 None 不同）。
- trace：`record_stage("metadata_enricher", {...同 Refiner 形态})`；`_llm_enrich` 内部另有 `record_stage("llm_enrich", {success, response_length|error})`。

#### 9.4.3 `ImageCaptioner`（image_captioner.py）

- `IMAGE_PLACEHOLDER_PATTERN = re.compile(r'\[IMAGE:\s*([^\]]+)\]')`；`DEFAULT_MAX_WORKERS = 3`（Vision 并发低于文本 LLM）。
- 构造/降级：仅 `settings.vision_llm and settings.vision_llm.enabled` 时尝试 `LLMFactory.create_vision_llm(settings)`；**初始化异常只 log error 不抛出** → `self.llm=None`，本 transform 整体 no-op（Vision 不可用绝不阻塞摄取）；未配置/禁用时 log warning。caption 缓存 `_caption_cache: Dict[str,str]` + `threading.Lock`。
- `_load_prompt()`：读 `config/prompts/image_captioning.txt`，缺失回退硬编码 `"Describe this image in detail for indexing purposes."`（**无变量占位符**——图片走多模态消息）。
- `transform(chunks, trace)` 六步：
  1. `self.llm is None` → 原样返回（no-op）；
  2. 从全部 chunk 的 `metadata["images"]` 建 `image_lookup`（首个出现者胜）；
  3. **清空 caption 缓存**（新文档开始）；
  4. 第一遍扫描：每 chunk 用正则找 `[IMAGE: id]` 引用，收集**唯一待打标图片**（有 path 的才收）；
  5. 并行 `_generate_captions_parallel`（max_workers=min(3,N)）逐图 `_get_caption`，单图失败仅 log；
  6. 第二遍应用：把文本中 `[IMAGE: {img_id}]` **替换为 `[IMAGE: {img_id}]\n(Description: {caption})`**；`metadata["image_captions"].extend([{"id", "caption"}])`。⚠️ **就地修改 chunk.text（直接赋值不新建 Chunk）**——与 Refiner/Enricher 新建对象不同，有意为之。
- `_get_caption`：缓存命中直返；路径不存在 → None；`llm.chat_with_image(text=self.prompt, image=ImageInput(path=img_path), trace=trace)` → `.content` → 写缓存；异常 → log + None。
- 本模块**自身不调 trace.record_stage**（统计只在日志）。

### 9.5 Embedding 层

#### 9.5.1 `DenseEncoder`（dense_encoder.py）

- `__init__(embedding: BaseEmbedding, batch_size=100)`（≤0 → ValueError）。
- `encode(chunks, trace=None) -> List[List[float]]`：空列表/任一空文本 → `ValueError`（带 index 与 chunk.id）；按 batch_size 分批 `embedding.embed(texts=batch_texts, trace=trace)`；批返回数量不符 → `RuntimeError`；批失败包装 `RuntimeError(f"Failed to encode batch {start}-{end}")`；末尾校验**总数一致 + 全部向量同维**（以第一条为准）。返回与输入对齐。

#### 9.5.2 `SparseEncoder`（sparse_encoder.py）

- `__init__(min_term_length=2, lowercase=True)`；`_tokenize` **委托共享分词器** `src.core.text_tokenizer.tokenize`（索引/查询一致性根基，文件头注释必须写明）。
- `encode(chunks, trace=None) -> List[Dict]`：每 chunk 输出 `{"chunk_id": chunk.id, "term_frequencies": Dict[str,int], "doc_length": int, "unique_terms": int}`（顺序对齐）。
- `get_corpus_stats(encoded) -> {"num_docs", "avg_doc_length", "document_frequency": Dict[str,int]}`（**pipeline 实际不调用它**——DF/IDF 由 BM25Indexer.build 自算；保留作独立工具方法）。

#### 9.5.3 `BatchProcessor`（batch_processor.py）

- `BatchResult`（dataclass）：`dense_vectors / sparse_stats / batch_count / total_time(秒) / successful_chunks / failed_chunks`。
- `process(chunks, trace=None)`：空 → `ValueError`；`_create_batches` 按 batch_size 切片；每批**先 dense 后 sparse（串行执行，非并行——有意为之）**；批内任一失败 → 整批计 failed 并继续后续批；trace 埋点（**动态 stage 名**）：失败批 `record_stage(f"batch_{i}_error", {error, batch_size})`；每批 `record_stage(f"batch_{i}", {batch_size, duration_seconds, chunks_processed})`；总计 `record_stage("batch_processing", {total_chunks, batch_count, batch_size, successful_chunks, failed_chunks, total_time_seconds})`。

### 9.6 Storage 层

#### 9.6.1 `VectorUpserter`（vector_upserter.py）

- **存储 ID 精确算法（与 9.3 的 chunk.id 不同源，必须区分并注释）**：

```
source_hash  = sha256(chunk.metadata["source_path"].encode())[:8]
content_hash = sha256(chunk.text.encode())[:8]          # 注意：基于 transform 之后的文本
vector_id    = f"{source_hash}_{chunk_index:04d}_{content_hash}"
```

（Refiner 改文 → content_hash 变 → 新 ID → **自然版本化**；同 ID 重复 upsert 幂等。）
- `upsert(chunks, vectors, trace=None) -> List[str]`：长度不等/空 → `ValueError`；metadata 缺 `source_path/chunk_index` → `ValueError`；每条记录 `{"id", "vector", "metadata": {**chunk.metadata, "text": chunk.text, "chunk_id": vector_id}}`（**正文与 chunk_id 冗余进 metadata** 便于检索回显）；底层 `vector_store.upsert` 异常包装 `RuntimeError`；返回 vector_id 列表（与输入对齐）。
- `upsert_batch(batches)`：展平后单次 upsert（减 round trip）。

#### 9.6.2 `BM25Indexer`（bm25_indexer.py，约 350 行）

- `__init__(index_dir="data/db/bm25", k1=1.5, b=0.75)`（k1≤0 / b∉[0,1] → ValueError）。
- **持久化**：**JSON 文件**（非 pickle/SQLite）：`{index_dir}/{collection}_bm25.json`；**原子写**：先写 `.tmp` 再 `temp_path.replace(index_path)`，失败清理 tmp 并抛错；`json.dump(..., indent=2, ensure_ascii=False)`。
- **文件结构**：`{"metadata": {"num_docs", "avg_doc_length", "total_terms", "collection"}, "index": {term: {"idf": float, "df": int, "postings": [{"chunk_id", "tf", "doc_length"}]}}}`。
- **公式（必须逐字实现并注释）**：`IDF = log((N - df + 0.5) / (df + 0.5))`（自然对数，常见词可为负）；`score = IDF * tf*(k1+1) / (tf + k1*(1 - b + b*doc_length/avg_doc_length))`（avg=0 时置 1.0 防除零）。
- `build(term_stats, collection="default", trace=None)`：校验每条含 `chunk_id/term_frequencies(dict)/doc_length(非负int)` → 统计 N/avg/DF → 逐 term 算 IDF、收 postings（tf>0）→ 存内存 → `_save`。
- **`add_documents(term_stats, collection="default", doc_id=None, trace=None)`（pipeline 实际入口）**：① 空输入直接返回；② 内存无索引则 `load`（文件缺失从零开始）；③ **传了 doc_id 则先 `remove_document(doc_id)`** 移除 `chunk_id.startswith(doc_id)` 的旧 postings（注意：pipeline 传 `doc_` 前缀的 document.id，而 BM25 chunk_id 已对齐为 Chroma vector_id 前缀，该前缀过滤在此调用形态下不命中——无害，按此实现）；④ 从现有 postings 逆向重建 existing_stats；⑤ `combined = existing + new` → `build(combined)` **全量重算 IDF** → 原子落盘。
- `remove_document(doc_id, collection="default") -> bool`：遍历所有 term postings 过滤 `chunk_id.startswith(doc_id)`；空 postings 的 term 删除；有删除则重算 num_docs/avg/各 IDF 并保存；返回是否删过。
- `query(query_terms, top_k=10, trace=None) -> [{"chunk_id", "score"}]`：未加载 → `ValueError`；terms 统一小写；逐 term 累加各 posting BM25 分；降序取 top_k。
- `load(collection) -> bool`：文件不存在返回 False。`rebuild(...)` = build 别名（`scripts/rebuild_bm25_index.py` 使用）。
- 本模块不调 trace.record_stage（trace 参数仅保留接口）。

#### 9.6.3 `ImageStorage`（image_storage.py）

- **目录结构**：`{images_root}/{collection|"default"}/{image_id}.{extension}`（实际图片由 PdfLoader 存到 `data/images/{collection}/{doc_hash全量64hex}/` 多一层子目录——ImageStorage 只登记不搬移，不强制归一）。
- **`image_index.db` 表结构**（SQLite，建库时开 WAL，`idx_collection`/`idx_doc_hash` 两索引）：

```sql
CREATE TABLE IF NOT EXISTS image_index (
    image_id   TEXT PRIMARY KEY,
    file_path  TEXT NOT NULL,     -- resolve() 后的绝对路径
    collection TEXT,
    doc_hash   TEXT,
    page_num   INTEGER,
    created_at TEXT NOT NULL      -- UTC ISO-8601
);
```

- `save_image(image_id, image_data: bytes|Path|str, collection, doc_hash, page_num, extension="png") -> str`：image_id 空 → ValueError；bytes 直写、Path/str 源文件 `shutil.copy2`（源缺失 FileNotFoundError→IOError）；DB `INSERT OR REPLACE`（幂等）；sqlite 错误 → RuntimeError；返回绝对路径。
- `register_image(image_id, file_path, ...) -> str`：**不复制文件**，验证存在后 INSERT OR REPLACE 登记绝对路径（pipeline Stage 6c 用它）。
- `get_image_path(image_id) -> str | None` / `image_exists(image_id) -> bool`。
- `list_images(collection=None, doc_hash=None) -> List[Dict]`：动态 WHERE（仅对非 None 参数过滤），`ORDER BY created_at ASC`，返回 `{image_id, file_path, collection, doc_hash, page_num, created_at}`。
- `delete_image(image_id, remove_file=True) -> bool`：先查路径 → DELETE 行 → `Path(file_path).unlink(missing_ok=True)`（文件删失败静默）。
- `get_collection_stats(collection) -> {"total_images", "total_size_bytes"}`（逐文件 stat 累加）。
- 连接策略：每次操作新建短连接后关闭；`close()`/`__del__` 兜底。

### 9.7 `DocumentManager`（document_manager.py，Dashboard 数据层的后盾）

**四个结果 dataclass**：`DocumentInfo(source_path, source_hash, collection=None, chunk_count=0, image_count=0, processed_at=None)`；`DocumentDetail(DocumentInfo)` + `chunk_ids/image_ids: List[str]`；`DeleteResult(success, chunks_deleted=0, bm25_removed=False, images_deleted=0, integrity_removed=False, errors=[])`；`CollectionStats(collection=None, document_count=0, chunk_count=0, image_count=0)`。

`__init__(chroma_store, bm25_indexer, image_storage, file_integrity)`——**四存储实例全部构造注入**（Dashboard 的 DataService 负责组装）。

- `list_documents(collection=None) -> List[DocumentInfo]`：`integrity.list_processed(collection)` 逐条 → `_count_chunks`（`chroma.collection.get(where={"doc_hash": source_hash}, include=[])` 的 ids 长度）+ `_count_images`（`images.list_images(doc_hash=...)` 长度）；**只读不改**。
- `get_document_detail(doc_id) -> DocumentDetail | None`：`list_processed()` **全量拉取后内存线性匹配** `file_hash == doc_id`（无 SQL 下推，有意为之）；chunk_ids/image_ids 由 Chroma where 查询与 list_images 提取。
- **`delete_document(source_path, collection="default", source_hash=None) -> DeleteResult`——跨 4 存储删除的精确顺序（每步独立 try/except，失败只记 errors 不中断）**：
  1. hash 解析（前置）：优先入参 `source_hash` → 否则 `integrity.compute_sha256(source_path)`（需源文件在）→ 文件已删则从 integrity 记录按路径反查 → 仍无 → `success=False, errors=["Cannot identify document: ..."]` 返回；
  2. **Chroma**：`chroma.delete_by_metadata({"doc_hash": hash})` → `chunks_deleted`；
  3. **BM25**：`bm25.remove_document(hash, collection)` → `bm25_removed`；
  4. **ImageStorage**：`list_images(doc_hash=hash)` 逐张 `delete_image`（默认连文件删）→ `images_deleted`；
  5. **FileIntegrity**：`integrity.remove_record(hash)` → `integrity_removed`（删记录使文件可重新摄取）。
  任一步 errors → 最终 `success=False`。
- `get_collection_stats(collection=None) -> CollectionStats`：`list_documents` 聚合求和。

### 9.8 `scripts/ingest.py`（CLI 摄取入口）

- CLI：`--path/-p`（必填，文件或目录）、`--collection/-c`（default "default"）、`--force/-f`、`--config`、`--verbose/-v`（全局日志 DEBUG）、`--dry-run`。
- **退出码**：0=全部成功（含 0 文件）；1=部分失败；2=全部失败或配置/路径错误。
- `discover_files(path, extensions=[".pdf"])`：单文件校验后缀；目录对每个 ext 同时 `rglob(f"*{ext}")` 与 `rglob(f"*{ext.upper()}")`，`sorted(set())` 去重。
- `main` 流程：加载配置（失败→2）→ 发现文件（路径错→2；空→0）→ dry-run 提前返回 → 构造 `IngestionPipeline(settings, collection, force)` → 逐文件：`trace = TraceContext(trace_type="ingestion")`、`trace.metadata["source_path"]`、`pipeline.run(str(f), trace=trace)`、`TraceCollector().collect(trace)`；skip 判定读 `result.stages["integrity"]["skipped"]`；单文件意外异常构造失败 result 并**继续处理后续文件** → `print_summary` → 退出码。
- Windows：开头重包 stdout/stderr UTF-8 TextIOWrapper；自行插入 repo 根到 sys.path。

### 9.9 Prompt 模板（`config/prompts/`，4 个文件全文落地要求）

#### 9.9.1 `chunk_refinement.txt`（ChunkRefiner，占位符 `{text}`，str.replace 填充）

核心内容要求（可扩展但以下约束必须保留）：
- 职责：清洗/修复文档抽取的原始 chunk，**禁止改写语义**，长度与原文相当；
- **必须保留 `[IMAGE: id]` 图片占位符原样**（"PRESERVE all image placeholders ... exactly as they appear"）；
- **禁止任何 Markdown 语法**（headings/bold/italic/水平线/列表）；输出纯文本；
- 模板尾部结构：`---\n\nOriginal text:\n{text}\n\nRefined text:`。

#### 9.9.2 `metadata_enrichment.txt`（MetadataEnricher，占位符 `{chunk_text}`，填充前截断 2000 字符）

- 要求 LLM 产出：Title（≤150 字符）/ Summary（2–3 句 ≤500 字符）/ Tags（3–10 个）；
- **输出格式（解析器依赖，逐字固定）**：

```
Title: <your generated title>
Summary: <your generated summary>
Tags: <tag1>, <tag2>, <tag3>, ...
```

#### 9.9.3 `image_captioning.txt`（ImageCaptioner，**无占位符**，整段作为 chat_with_image 的 text，图片走多模态消息）

- 核心指令："READ AND EXTRACT the actual content from the image, not just describe its visual appearance"；
- 分三类引导：文档截图/文字图 → 提取实际文字内容；流程/架构图 → 描述结构与逻辑关系；数据图表 → 提取关键数据点与结论；
- 禁止只回答"This is a screenshot of a document"；输出与图片内容**同语言**的纯文本。

#### 9.9.4 `rerank.txt`（LLMReranker，**无显式占位符**——query 与 passages 由代码追加）

- 评分标准 0–3：3=Highly Relevant（直接回答问题）/ 2=Partially / 1=Marginally / 0=Not Relevant；
- 输出格式：每个 passage 一个 JSON 对象 `{"passage_id", "score"(0-3), "reasoning"}`（解析器 8.6 依赖此格式）。

---

## 10. MCP Server 规格

### 10.1 `main.py`（进程入口，约 60 行）

- `main() -> int`：`load_settings(config/settings.yaml)`（`SettingsError` / `FileNotFoundError` → stderr 友好信息 + 返回 1）；**然后**才 lazy import `src.mcp_server.server.run_stdio_server` 并委托——配置错误不付 chromadb/mcp 的导入成本。
- 文件头注释必须解释"为什么 main 只做委托"：日志重定向 stderr + 重模块主线程预导入必须在协议循环开始前完成，集中一处避免两套启动序列分叉。

### 10.2 `src/mcp_server/server.py`（约 175 行）

常量：`SERVER_NAME = "modular-rag-mcp-server"`、`SERVER_VERSION = "0.1.0"`。

- **`_redirect_all_loggers_to_stderr()`**：root logger 移除全部非 FileHandler 的 StreamHandler（遍历 `root.handlers[:]` 拷贝），挂 stderr StreamHandler（格式 `%(asctime)s %(levelname)s %(name)s %(message)s`）。**注释必须解释**：stdio 传输的 stdout 是 JSON-RPC 专线，一条杂散 print 就会破坏协议流；子 logger 默认继承 root handler。
- **`_preload_heavy_imports()`**：主线程预导入 `chromadb / chromadb.config` + 全部 query_engine/bm25_indexer/factory 模块（ImportError 静默）。**注释必须完整解释导入锁死锁**：MCP SDK 用 anyio 后台线程做 stdio IO；工具 handler 里 `asyncio.to_thread(fn)` 的工作线程若此时才 import chromadb，会与 stdin 读线程争抢 Python 全局导入锁而死锁；预导入后 `sys.modules` 命中即返回。（这一段 20 行注释是全项目注释密度标杆，见第 2.3 节。）
- `run_stdio_server_async() -> int`：重定向日志 → 预导入 → `logger = get_logger("INFO")` → `server = create_mcp_server(SERVER_NAME, SERVER_VERSION)` → `async with mcp.server.stdio.stdio_server() as (read_stream, write_stream): await server.run(read_stream, write_stream, server.create_initialization_options())` → 返回 0。
- `run_stdio_server() -> int`：`asyncio.run(...)` 同步封装。`main()` 委托它。

### 10.3 `src/mcp_server/protocol_handler.py`（约 280 行）

- `JSONRPCErrorCodes`：PARSE_ERROR=-32700 / INVALID_REQUEST=-32600 / METHOD_NOT_FOUND=-32601 / INVALID_PARAMS=-32602 / INTERNAL_ERROR=-32603（完整列出，供错误码映射参考）。
- `ToolDefinition`（dataclass）：`name / description / input_schema(JSON Schema dict) / handler`。
- `ProtocolHandler`（dataclass）：
  - `register_tool(name, description, input_schema, handler)`：重名 → `ValueError`；
  - `get_tool_schemas() -> List[types.Tool]`（tools/list 响应体）；
  - `async execute_tool(name, arguments) -> types.CallToolResult`：未注册 → isError=True 的 TextContent；handler 返回值兼容四种形态：CallToolResult 直返 / str → 单 TextContent / list → content 列表 / 其他 → `str()`；`TypeError` → "Invalid parameters" + isError；其余异常 → "Internal server error"（**不泄露堆栈**）；
  - `get_capabilities()`：`{"tools": {}}`。
- `_register_default_tools(protocol_handler)`：依次 import 并注册三个 tools 的 `register_tool`。
- `create_mcp_server(server_name, server_version, protocol_handler=None, register_tools=True) -> mcp.server.lowlevel.Server`：建 ProtocolHandler（缺省）→ 注册默认工具 → `Server(server_name)` → `@server.list_tools()` 与 `@server.call_tool()` 两个装饰器 handler 委托 protocol_handler → 把 handler 存到 `server._protocol_handler`（`get_protocol_handler(server)` 取回）。

### 10.4 工具 1：`tools/query_knowledge_hub.py`（约 520 行，主检索工具）

- 常量：`TOOL_NAME / TOOL_DESCRIPTION`（说明混合检索+引用返回）；`TOOL_INPUT_SCHEMA`：`query`(string, required)、`top_k`(int, default 5, min 1, max 20)、`collection`(string)。
- `QueryKnowledgeHubConfig`：`default_top_k=5 / max_top_k=20 / default_collection="default" / enable_rerank=True`。
- `QueryKnowledgeHubTool.execute(query, top_k=None, collection=None) -> MCPToolResponse`（async）：
  1. 空 query → `ValueError`；`effective_top_k = min(top_k or 5, 20)`；`effective_collection = collection or "default"`；
  2. `trace = TraceContext(trace_type="query")`；metadata 写 `{query(截200), top_k, collection, source:"mcp"}`；
  3. `await asyncio.to_thread(self._ensure_initialized, collection)`——**阻塞 I/O 全部丢线程池，防卡死 async 事件循环/stdio 传输**；trace 埋点 `initialization`（cold_start = 耗时>500ms）；
  4. `await asyncio.to_thread(self._perform_search, ...)`：`initial_top_k = top_k*2 if enable_rerank else top_k`（**为重排预留更大候选池**）→ `hybrid_search.search(...)`（内部埋点 query_processing/dense/sparse/fusion）；
  5. `enable_rerank` 且有结果 → `await asyncio.to_thread(self._apply_rerank, ...)`（内部走 CoreReranker，失败降级原序）；
  6. `response_builder.build(results, query, collection)`（Markdown + 引用 + 图片 base64）；
  7. trace.metadata 写 `final_results`（Dashboard 最终结果表）；`TraceCollector().collect(trace)`（**成功与失败路径都要 collect**）；返回 response；
  8. 异常 → `_build_error_response`（Markdown "## 查询失败" + 排查建议）。
- **`_ensure_initialized(collection)`（组件缓存策略，注释必须完整解释三层）**：① **全缓存**（无状态不过期）：embedding_client、reranker；② **换集合才重建**：vector_store（ChromaDB PersistentClient 底层 SQLite，跨进程提交可见）、dense_retriever、hybrid_search；③ **每次查询自动刷新**：BM25 索引（SparseRetriever 每查必 load 磁盘，Dashboard 摄取后立即可见，无需重启 Server）。
- `query_knowledge_hub_handler(query, top_k=5, collection=None) -> types.CallToolResult`（async，模块级注册 handler）：`get_tool_instance()` 单例 → execute → `response.to_mcp_content()`（TextContent + ImageContent + References JSON 块）→ `CallToolResult(content=blocks, isError=响应含错误时)`；ValueError/其余异常分别返回参数错误/内部错误块。
- `register_tool(protocol_handler)`：把 handler 注册进 ProtocolHandler。模块级单例 `_tool_instance` + `get_tool_instance(settings=None)`。

### 10.5 工具 2：`tools/list_collections.py`（约 340 行）

- `TOOL_INPUT_SCHEMA`：`include_stats`(bool, default true)。
- `ListCollectionsTool`：`_get_chroma_client()`（PersistentClient，anonymized_telemetry=False, allow_reset=True；目录缺失则 mkdir）；`list_collections(include_stats)` → `List[CollectionInfo(name, count?, metadata?)]`（count 失败置 None 不中断）；`format_response`：`## Available Collections (N total)` + 每行 `N. **name** - count documents (metadata=...)`，**过滤 `_` 与 `hnsw:` 开头的内部 metadata 键**；`async execute` 把 ChromaDB I/O 丢 `asyncio.to_thread`。空列表 → "No collections found..."。
- `register_tool`：闭包 handler 接 `include_stats`。

### 10.6 工具 3：`tools/get_document_summary.py`（约 640 行）

- `TOOL_INPUT_SCHEMA`：`doc_id`(string, required)、`collection`(string)。
- `DocumentSummary`（dataclass）：`doc_id/title/summary/tags/source_path/chunk_count/metadata`。
- `GetDocumentSummaryTool.get_document_summary(doc_id, collection=None) -> DocumentSummary`：
  1. `_find_document_chunks`（两级策略）：**策略 1** `collection.get(where={"source_ref": doc_id})`；未命中 → **策略 2** 全量 `collection.get` 后按 `chunk_id.startswith(doc_id) or doc_id in chunk_id` 前缀匹配；
  2. 找不到 → `DocumentNotFoundError`（含 doc_id 与 collection 的友好消息）；
  3. 按 `metadata.chunk_index` 排序 → 首 chunk metadata 提取：
     - `_extract_title` 四级优先：`metadata['title']` → 前 10 行首个 `# ` 标题 → source_path 文件名转 Title Case → "Untitled Document"；
     - `_extract_summary`：任一 chunk 的 `metadata['summary']` → 否则首 chunk 跳过标题行的前 N 字符预览（`summary_max_length=500`）；
     - `_extract_tags`：`metadata['tags']`（list 或逗号串）+ `doc_type` 大写作附加 tag；
     - `_filter_metadata`：剔除内部字段（source_ref/chunk_index/offsets/text/title/summary/tags/source_path/source 及 `_` 开头键）。
  4. `format_response`：Markdown `## Document: {title}` + Document ID/Source/Chunks/Tags + `### Summary` + `### Additional Metadata`。
  - `async execute`：ChromaDB I/O 丢 `asyncio.to_thread`；`DocumentNotFoundError` → "## Document Not Found" + isError。
- ChromaDB client 惰性缓存（`self._chroma_client`）。

---

## 11. 可视化面板（Streamlit Dashboard）规格

> 对应验收 V7/V8/V9。零外部依赖：页面数据全部来自 traces.jsonl、ChromaDB、SQLite 与 Settings；**动态渲染**——页面读 trace 的 `method/provider` 字段显示标签，换组件后 Dashboard 自动适配，不改代码。

### 11.1 `dashboard/app.py`（入口，约 70 行）

- 六个 `_page_*()` 包装函数各自**函数内 import** 页面模块的 `render`（保持入口轻量）；
- `pages = [st.Page(...)]` 顺序：`Overview(📊, default=True) → Data Browser(🔍) → Ingestion Manager(📥) → Ingestion Traces(🔬) → Query Traces(🔎) → Evaluation Panel(📏)`；
- `main()`：`st.set_page_config(page_title="Modular RAG Dashboard", page_icon="📊", layout="wide")` → `st.navigation(pages).run()`；
- 模块同时兼容 `streamlit run app.py`（`else: main()` 兜底）。

### 11.2 Services 层（三个只读服务）

**`TraceService`（trace_service.py）**：
- `__init__(traces_path=None)`：缺省 `resolve_path("logs/traces.jsonl")`；
- `list_traces(trace_type=None, limit=100)`：全量解析 → 按 `trace_type` 过滤 → **`started_at` 倒序**（最新在前）→ 截 limit；
- `get_trace(trace_id)`：线性查找返回单条；
- `get_stage_timings(trace) -> List[{"stage_name", "elapsed_ms", "data"}]`：按记录顺序提取（`data` 取内层 dict，非 dict 置 `{}`）；
- `_load_all()`：逐行 `json.loads`，**坏行静默跳过**（debug 日志），文件不存在返回 `[]`。

**`ConfigService`（config_service.py）**：`ComponentInfo(name, provider, model, extra)` + `get_component_cards() -> List[ComponentInfo]`：读 Settings 构建卡片——LLM / Embedding / Vector Store / Retrieval("hybrid", "dense + sparse + RRF") / Reranker（enabled 才显示 provider/model，否则 "disabled"/"-"）/ Vision LLM（`vision_llm.enabled` 才有卡片）/ Ingestion（splitter + chunk_size/overlap/batch_size）。`reload()` 清缓存强制重读。

**`DataService`（data_service.py）**：Dashboard 的统一数据门面，**惰性实例化重型存储**（导入零成本）：
- `_ensure_stores(collection)`：collection 变化才重建四件套（`VectorStoreFactory.create(settings, collection_name)` + `BM25Indexer(data/db/bm25/{collection})` + `ImageStorage(image_index.db, data/images)` + `SQLiteIntegrityChecker(ingestion_history.db)`）→ 组装 `DocumentManager`；
- `list_collections()`：PersistentClient 枚举排序（失败回退 `["default"]`）；
- `list_documents/get_document_detail`：DocumentManager 结果 `asdict` 化（UI 友好）；
- `get_chunks(source_hash, collection)`：**直接 `chroma.collection.get(where={"doc_hash": source_hash})`**；
- `get_images(source_hash)`：`ImageStorage.list_images(doc_hash=...)`；
- `delete_document(source_path, collection, source_hash)`：委托 DocumentManager；
- `get_collection_stats(collection)`；
- **`reset_all()`（Danger Zone 后端）**：① 删全部 Chroma collections；② `shutil.rmtree(data/db/bm25)` 重建空目录；③ 删 image_index.db + `rmtree(data/images)` 重建；④ 删 ingestion_history.db；⑤ 删 logs/traces.jsonl；⑥ 重置内部缓存。返回 summary dict（collections_deleted / *_cleared / errors）。

### 11.3 页面 1：`pages/overview.py`

1. `## 📊 System Overview` → `ConfigService.get_component_cards()` 渲染 3 列卡片（`st.markdown` 组件名 + caption Provider/Model + expander Details 逐键 text）；加载失败 `st.error` 终止本页。
2. `📁 Collection Statistics`：`_safe_collection_stats()`（PersistentClient 逐 collection `count()`，异常返回 `{}`）→ 4 列 `st.metric`，count==0 加 "⚠️ Empty"；无数据 → warning 引导去 Ingestion Manager。
3. `📈 Trace Statistics`：数 traces.jsonl 行数 → `st.metric("Total traces", n)`；无文件/空 → info 提示先跑一次 query 或 ingestion。

### 11.4 页面 2：`pages/data_browser.py`

1. Collection 下拉选择（`list_collections()`，"default" 恒在首位）；
2. **⚠️ Danger Zone（折叠 expander）**：Clear All Data 按钮 → session_state 二次确认（"Are you sure?"）→ `svc.reset_all()` → 展示 errors 或成功统计 → `st.rerun()`；
3. 文档列表：`list_documents(coll)` 为空 → info 引导；非空 → 每文档一个 expander（标题 `📑 文件名 — N chunks · M images`，唯一文档默认展开）：
   - 3 列 metric（Chunks/Images/Collection）+ caption（Source 全路径 / Hash 前 16 位 / 处理时间）；
   - **Chunk 卡片**：`get_chunks(source_hash)` 逐 chunk `st.container(border=True)`——标题（metadata.title 或前 60 字符）+ chunk_id 后 16 位 + 字符数 → `st.text_area` 只读滚动区（高度随文本长度自适应 120–600px）→ expander `st.json(metadata)`；
   - **图片预览**：`get_images` → 4 列 `st.image(width=200, caption=image_id)`，文件缺失显示 caption。
4. 全程异常安全（每段 try/except → st.error，页面不崩）。

### 11.5 页面 3：`pages/ingestion_manager.py`

1. **上传区**：`st.file_uploader(type=["pdf","txt","md","docx"])` + Collection 文本框（default）→ 🚀 Start Ingestion 按钮。
2. **`_run_ingestion(uploaded_file, collection, progress_bar, status_text)`**：
   - 上传文件写 `NamedTemporaryFile`（保留原后缀）；
   - `_STAGE_LABELS`：integrity→`🔍 Checking file integrity…`、load→`📄 Loading document…`、split→`✂️ Chunking…`、transform→`🔄 Transforming chunks (LLM refine + enrich)…`、embed→`🔢 Encoding vectors…`、upsert→`💾 Storing to database…`；
   - `on_progress(stage, current, total)` → `frac = (current-1)/total` 驱动 `progress_bar.progress(frac, text=f"[{current}/{total}] {label}")`——**Pipeline 同步阻塞执行，Streamlit rerun 机制天然支持进度条原地刷新**（注释写明）；
   - `trace = TraceContext(trace_type="ingestion")`，metadata 写 source_path/collection/`source:"dashboard"`；`IngestionPipeline(settings, collection).run(tmp_path, trace, on_progress)`；
   - 成功 → progress 1.0 + success 提示；失败 → error 提示；**finally 必做**：`TraceCollector().collect(trace)` + 删除临时文件。
3. **文档管理区**：`list_documents()` 逐行 4:1 双列——信息列（路径/collection/chunks/images）+ Delete 按钮 → `svc.delete_document(...)` → success（chunks_deleted/images_deleted）/partial warning → `st.rerun()` 刷新列表。

### 11.6 页面 4：`pages/ingestion_traces.py`（摄取追踪）

- `TraceService().list_traces(trace_type="ingestion")` 倒序；空 → info。
- 每条 trace 一个 expander（标题 `📄 **文件名** · 总耗时 · 开始时间`，首条默认展开）：
  1. **Pipeline Overview** 5 列 metric：Doc Length（load.text_length）/ Chunks（split.chunk_count）/ Images（load.image_count）/ Vectors（upsert.vector_count）/ Total Time；
  2. **⏱️ Stage Timings**：过滤五主阶段（load/split/transform/embed/upsert）→ `st.bar_chart(horizontal=True)` 横向瀑布图 + 精确耗时表；
  3. **诊断提示 `_render_ingestion_diagnostics`**：缺失阶段（load 缺失 → error "文档可能损坏"；其余 → warning）；load 空文本 / split 0 块 / embed 0 向量 / upsert 0 向量 → 各自 warning；transform 全 0 → info；任一 stage data 有 `error` 字段 → st.error（阶段名 Title 化）；
  4. **🔍 Stage Details 标签页**（按存在的阶段动态生成）：
     - `📄 Load`：doc_id(前16)/text_length/image_count + `text_preview` 只读滚动区；
     - `✂️ Split`：chunk_count/avg_size + 逐 chunk expander（chunk_id 前 20 位 + 字符数 + 全文）；
     - `🔄 Transform`：3 列 metric（Refined LLM/Rule、Enriched LLM/Rule、Captioned）+ 逐 chunk expander：**text_before / text_after 双列对比**（等高 text_area）+ Enriched Metadata（title/tags/summary 三列）+ refined_by/enriched_by 徽章；
     - `🔢 Embed`：4 列 metric（Dense Vectors/Dimension/Sparse Docs/Method）+ 双标签 Dense/Sparse 表格（Dense：字符数、估算 tokens=chars//3、维度；Sparse：doc_length、unique_terms、逐 chunk Top Terms expander 表格 term/freq）；
     - `💾 Upsert`：3 列 metric + Dense Store/Sparse Store/Image Storage 三个展开详情（backend/collection/path/count；图片表格 image_id/page/file/doc_hash前16）+ **Chunk → Vector Mapping 表格**（chunk_id/vector_id/store/collection）+ 旧格式 vector_ids 兜底显示。

### 11.7 页面 5：`pages/query_traces.py`（查询追踪，约 600 行，最重的页面）

- 关键词过滤（匹配 metadata 与 stages 的字符串包含，大小写不敏感）→ `📋 Query History`。
- 每条 trace expander（标题 `🔍 "查询前40字…" · 总耗时 · 开始时间`）：
  1. **💬 Query**：查询原文 + 右侧 Source（mcp→🤖 / 其他→📡）+ Top-K + Collection；
  2. **五列 metric**：Dense Hits / Sparse Hits / Fused（fusion 缺失时显示 dense+sparse 之和）/ After Rerank（无 rerank 显示 "—"）/ Total Time；
  3. **诊断 `_render_diagnostics`**：dense/sparse 各自 error → st.error、0 结果 → warning（附排查指引："collection 是否有数据 / BM25 索引是否构建"）；fusion 缺失 → info（解释"需要两路都有结果才融合"）；rerank 缺失 → info（提示 settings.yaml 开启）；全 0 → warning 引导先摄取数据；
  4. **⏱️ Stage Timings**：五主阶段横向 bar_chart + 表格；
  5. **🔍 Stage Details 标签页**（动态）：`🔤 Query Processing`（原查询/方法/关键词 `·` 拼接）；`🟦 Dense / 🟨 Sparse Retrieval`（method/provider-or-keywords/results + top_k + chunk 列表）；`🟩 Fusion`（method/input_lists/result_count）；`🟪 Rerank`（method/provider/input/output）；
     - **`_render_chunk_list`（核心组件）**：逐 chunk expander，头部 `🟢/🟡/🔴`（score ≥0.8/≥0.5/其余）+ `#序号 — Score:0.4f` + title；内部 chunk_id/source caption + 只读 text_area（高度 80–400px）；
  6. **📏 Ragas Evaluation 区**：说明文字（RAGAS 需要 Query+Context+**Answer** 三要素，日志只有前两者）→ 回答输入 `st.text_area`（不填则按钮禁用 + warning）→ Ragas Evaluate 按钮 → `_evaluate_single_trace`：`dataclasses.replace` 强制 `EvaluationSettings(provider="ragas", metrics=[faithfulness, answer_relevancy, context_precision])` → `EvaluatorFactory.create` → `_retrieve_chunks`（重建 HybridSearch + Rerank 重跑检索）→ `evaluator.evaluate(query, chunks, answer)` → session_state 缓存结果 → `_display_eval_metrics`（4 列 metric，值 .4f）。

### 11.8 页面 6：`pages/evaluation_panel.py`

- 常量：`DEFAULT_GOLDEN_SET = tests/fixtures/golden_test_set.json`、`EVAL_HISTORY_PATH = logs/eval_history.jsonl`。
- **配置区** 3 列：Evaluator Backend 下拉（custom/ragas/composite，选 custom/composite 显示 🚧 info "需填 expected_chunk_ids，建议用 ragas"）；Top-K 数字框；Collection 文本框；Golden Test Set Path 文本框（不存在 → warning 附格式说明）。
- **✏️ 回答输入区（ragas 后端时）**：逐 test case `text_area`（默认填 `reference_answer`）+ 填写进度（未填全 → warning "未填写的用例将用检索片段拼接充当回答"）。
- **▶️ Run Evaluation** → `_execute_evaluation`：`dc_replace` 覆盖 evaluation provider 为 UI 选择 → `EvaluatorFactory.create` → `_try_create_hybrid_search`（失败返回 None 继续跑）→ 可选 CoreReranker → `EvalRunner(settings, hybrid_search, evaluator, answer_overrides, reranker).run(...)` → `report.to_dict()`。
- **结果区**：`_render_aggregate_metrics`（4 列 metric + caption evaluator/queries/耗时）；`_render_query_details`（逐 query expander：metrics + Retrieved Chunks code 块 + Generated Answer）；`_save_to_history`（JSONL 追加 logs/eval_history.jsonl，含 timestamp）。
- **📈 Evaluation History**：读最后 10 次运行 → `st.dataframe`（timestamp/evaluator/queries/time + 各指标列）。

---

## 12. 评估体系规格

### 12.1 `observability/evaluation/eval_runner.py`（约 410 行）

- `GoldenTestCase`：`query / expected_chunk_ids / expected_sources / reference_answer`；`from_dict` 容忍缺字段。
- `QueryResult`：`query / retrieved_chunk_ids / generated_answer / metrics: Dict[str,float] / elapsed_ms`。
- `EvalReport`：`query_results / aggregate_metrics / total_elapsed_ms / evaluator_name / test_set_path`；`to_dict()` 各分值 round 4。
- `load_test_set(path) -> List[GoldenTestCase]`：`{"test_cases": [...]}` 格式（缺键 → `ValueError`）。
- **`EvalRunner.__init__(settings, hybrid_search=None, evaluator=None, answer_generator=None, answer_overrides: Dict[int,str]|None=None, reranker=None)`**：
- `run(test_set_path, top_k=10, collection=None) -> EvalReport`：evaluator 缺失 → `ValueError`；空测试集 → `ValueError`；逐 case `_evaluate_single`（有 reranker 时**先取 top_k*2 候选再精排到 top_k**）→ `_aggregate_metrics`（跨 query 逐指标平均）。
- `_evaluate_single`：检索 → 答案三级（**answer_override 优先 → answer_generator callable → 前 5 chunk 文本拼接兜底**）→ ground_truth `{"ids": expected}` → `evaluator.evaluate(query, retrieved_chunks, generated_answer, ground_truth)`；评估单点失败仅 warning，metrics 置空。
- `_get_chunk_id(chunk)`：str 直收 / dict 按 id/chunk_id / 有 `.chunk_id`/`.id` 属性——多形态适配。

### 12.2 `observability/evaluation/ragas_evaluator.py`（约 370 行）

- 常量：`SUPPORTED_METRICS = {faithfulness, answer_relevancy, context_precision}`；`_PROVIDER_ENV_KEYS`（openai→OPENAI_API_KEY / deepseek→DEEPSEEK_API_KEY / azure→AZURE_OPENAI_API_KEY 或 OPENAI_API_KEY / ollama→()）；`_PROVIDER_DEFAULT_BASE_URLS`（openai/deepseek 各自官方端点）。
- `_import_ragas()`：先跑 `_ragas_compat.ensure_ragas_importable()`（见 12.4）再 import ragas，失败抛**可操作**的 ImportError（12.4 的 `ragas_import_error_message`）。
- `RagasEvaluator(BaseEvaluator)`：
  - `__init__(settings=None, metrics=None)`：先 `_import_ragas()`；metrics 缺省读 `settings.evaluation.metrics` 过滤出支持项，空则全支持项；含不支持项 → `ValueError`。
  - `evaluate(query, retrieved_chunks, generated_answer=None, ground_truth=None, ...)`：`generated_answer` **必填**（LLM-as-Judge 需要 Answer；缺失 → `ValueError`）；`_extract_texts`（str/dict(text/content/page_content)/`.text` 对象三形态）；`_run_ragas` 失败包装 `RuntimeError`。
  - `_run_ragas`：使用 **Ragas 0.4+ collections API**（逐指标 `score()` 而非旧 `evaluate()` 管道）：`Faithfulness(llm=llm).score(user_input, response, retrieved_contexts)`、`AnswerRelevancy(llm=llm, embeddings=embeddings).score(user_input, response)`、`ContextPrecisionWithoutReference(llm=llm).score(user_input, response, retrieved_contexts)`；`result.value` 为 None 时记 0.0。
  - `_build_wrappers()`：**从项目 settings 组装 Ragas 的 LLM/Embedding 包装**——`AsyncAzureOpenAI`（provider=="azure" 或 openai+azure_endpoint 时）/ `AsyncOpenAI`（其余，base_url 从配置或默认表）→ `ragas.llms.llm_factory(model, client, max_tokens=8192)` + `ragas.embeddings.OpenAIEmbeddings(model, client)`；API key 解析 `_resolve_api_key`（settings 优先，后环境变量，无则 ValueError 附指引）。

### 12.3 `observability/evaluation/composite_evaluator.py`（约 230 行）

- `CompositeEvaluator(BaseEvaluator)`：组合模式，`evaluate` 依序跑全部子评估器并**合并指标字典**（同名键后者覆盖前者 + warning）；**部分失败容忍**（单个失败 log 继续）；**全部失败才抛 RuntimeError**（附各错误）。
- `_build_from_settings(settings)`：读 `evaluation.backends` 列表（yaml 配置驱动组合）；跳过 `composite/none/disabled` 防递归；逐 backend 用 MagicMock 包装的子 settings 走 `EvaluatorFactory.create`。

### 12.4 `observability/evaluation/_ragas_compat.py`（约 130 行，兼容 shim）

- **问题**（文件头必须完整注释）：ragas 0.4.x 无条件 `from langchain_community.chat_models.vertexai import ChatVertexAI`，而 langchain-community 0.4.x 已移除该模块（上游 issue #2741），导致现代栈上 `import ragas` 直接 ModuleNotFoundError。
- **解法**：`ensure_ragas_importable()`（幂等）——该模块可导入则返回；否则注册替身模块进 `sys.modules["langchain_community.chat_models.vertexai"]`：装了 `langchain-google-vertexai` 就重导出真类；没装则用占位类（仅当真正实例化 Vertex 模型时才抛"安装 optional extra"的 ImportError，保持 import 图可用）。
- `ragas_import_error_message(exc)`：生成**指向真实原因**的多行错误信息（区别于笼统的"没装 ragas"），含诊断命令 `python -c "import ragas"` 与 vertexai extra 安装提示。

---

## 13. 脚本与 CLI 入口规格

### 13.1 `scripts/query.py`（CLI 查询，约 280 行）

- CLI：`--query/-q`（必填）、`--collection/-c`（default）、`--top-k`（default 10）、`--config`、`--no-rerank`、`--verbose`。退出码 0/1/2。
- `_build_components(settings, collection)`：与 10.4 相同的四件套组装（VectorStoreFactory→EmbeddingFactory→dense/sparse retriever→BM25Indexer(注意 default_collection=collection)→QueryProcessor→create_hybrid_search→create_core_reranker）。
- `_run_query`：`TraceContext(trace_type="query")` + metadata（query/top_k）→ `hybrid_search.search(..., return_details=verbose)` → verbose 时打印 ProcessedQuery keywords/filters、used_fallback 警告、**DENSE/SPARSE/FUSION 三段 `_print_results`**（每条：`#序号 score=四位 id=… source_path/chunk_index/page_num/text前200`）→ 可选 rerank（fallback 时 `[WARN]`）→ 最终 `_print_results` → `TraceCollector().collect(trace)`。空结果打印"请先运行 ingest.py 摄取数据"。

### 13.2 `scripts/evaluate.py`（CLI 评估，约 215 行）

- CLI：`--test-set`（default `tests/fixtures/golden_test_set.json`）、`--collection`、`--top-k`（default 10）、`--json`、`--no-search`（跳过检索，用 mock chunk 测评估器本身）。退出码 0/1/2。
- main：`load_settings` → `EvaluatorFactory.create(settings)` → `--no-search` 之外组装 HybridSearch（失败仅 warning 继续）→ `EvalRunner(...).run(...)` → `--json` 输出 `report.to_dict()`，否则 `_print_report`（含 **指标条形图**：`█`*int(v*20)+`░` 补齐 20 格）。

### 13.3 `scripts/rebuild_bm25_index.py`（约 250 行）

- **存在理由（文件头注释）**：BM25 索引是派生数据；分词器变更后旧索引与查询侧不一致必须重建；重新摄取太浪费（重解析+重调 Embedding API），而 chunk 文本已持久化在 ChromaDB，本地离线即可重建。**关键不变量**：摄取管线把 BM25 的 chunk_id 对齐为 Chroma 向量 ID（9.2 Step 2），本脚本必须维持该不变量。
- CLI：`--collection`（default settings 值）、`--all`（全部集合）、`--dry-run`、`--batch-size`（Chroma 读取批 500）。退出码 0/1/2。
- `read_chunks_from_chroma(collection, batch_size)`：`collection.get(limit, offset, include=["documents","metadatas"])` 分页读取 `(vector_id, text, metadata)` 三元组；空集合 → RuntimeError。
- `rebuild_collection`：构造 `Chunk(id=vector_id, text, metadata)`（source_path 缺失补 "unknown"）→ **复用生产路径** `SparseEncoder().encode` → `BM25Indexer(resolve_path(f"data/db/bm25/{collection}")).rebuild(sparse_stats, collection)`（**整体替换**旧索引）。
- `--all`：枚举 `client.list_collections()` 逐个重建，单集合失败计数继续。

### 13.4 `scripts/start_dashboard.py`（约 40 行）

- `--port`（8501）/`--host`（localhost）→ `subprocess.run([sys.executable, "-m", "streamlit", "run", <app.py 绝对路径>, "--server.port", ..., "--server.address", ...])`。

---

## 14. 存储布局与文件产物

```
data/
├── db/
│   ├── chroma/                    # ChromaDB 持久化目录（persist_directory）
│   ├── bm25/{collection}/{collection}_bm25.json   # BM25 倒排索引（JSON，原子写）
│   ├── ingestion_history.db       # SQLite+WAL：文件 SHA256 去重表 ingestion_history
│   └── image_index.db             # SQLite+WAL：图片索引表 image_index
├── images/{collection}/{doc_hash(64hex)}/
│       {hash8}_{page}_{seq}.{原PDF扩展名}          # PdfLoader 落盘的原始图片
logs/
├── traces.jsonl                   # TraceCollector 追加写（一行一 trace）
└── eval_history.jsonl             # 评估面板追加写（一行一次运行报告）
cache/                             # 预留（embeddings/captions/processing）
```

**SQLite 三库共性**（统一约定）：建库时 `PRAGMA journal_mode=WAL`（跨进程并发读写）；每次操作短连接 + try/finally 关闭；`sqlite3.Error` 统一包装 RuntimeError；时间戳一律 UTC ISO-8601。

---

## 15. 测试体系规格

### 15.1 结构与配置

`tests/conftest.py`：插入项目根到 sys.path + fixtures：`project_root / sample_documents_dir(tests/fixtures/sample_documents) / config_dir`。pytest markers 见 3.1（unit/integration/e2e/llm/slow）；**单元测试必须 mock 掉全部外部服务（无 API Key 可跑，验收 V11）**。

### 15.2 测试文件清单（63 个，逐个对应实现；命名即契约）

**unit/**（48）：`test_azure_vision_llm / test_batch_processor / test_bm25_indexer_roundtrip / test_chunk_refiner / test_composite_evaluator / test_config_loading / test_core_types / test_cross_encoder_reranker / test_custom_evaluator / test_dashboard_config / test_dense_encoder / test_dense_retriever / test_document_chunker / test_document_manager / test_embedding_factory / test_embedding_providers_smoke / test_eval_runner / test_evaluation_panel / test_file_integrity / test_fusion_rrf / test_get_document_summary / test_image_storage / test_jsonl_logger / test_list_collections / test_llm_factory / test_llm_providers_smoke / test_llm_reranker / test_loader_pdf_contract / test_metadata_enricher_contract / test_multimodal_assembler / test_ollama_embedding / test_ollama_llm / test_pipeline_progress / test_protocol_handler / test_query_processor / test_ragas_evaluator / test_recursive_splitter_lib / test_reranker_factory / test_reranker_fallback / test_response_builder / test_smoke_imports / test_sparse_encoder / test_sparse_retriever / test_splitter_factory / test_text_tokenizer / test_trace_context / test_trace_service / test_vector_store_contract / test_vector_upserter_idempotency / test_vision_llm_factory`

**integration/**（11）：`test_chroma_store_roundtrip / test_chunk_refiner_llm / test_dense_encoder_azure / test_hybrid_search / test_ingestion_pipeline / test_ingestion_trace / test_mcp_server / test_metadata_enricher_llm / test_pdf_loader_integration / test_query_trace / test_reranker_llm / test_vision_llm_integration`

**e2e/**（5）：`test_data_ingestion / test_recall / test_mcp_client / test_dashboard_smoke / test_main_entrypoint`

**fixtures/**：`generate_blogger_intro_pdf.py / generate_complex_pdf.py / generate_qa_test_pdfs.py / sample_documents/generate_pdfs.py`（脚本生成测试 PDF，含文本+图片多元素）+ `golden_test_set.json`。

### 15.3 关键测试模式（每类都必须有对应测试覆盖）

- **契约测试**：`test_vector_store_contract` / `test_loader_pdf_contract` / `test_metadata_enricher_contract`——验证实现类满足 Base* 抽象契约（可用 mock 子类对拍）。
- **幂等测试**：`test_vector_upserter_idempotency`（同输入两次 upsert → Chroma 计数不变）；`test_file_integrity`（mark_success 两次 → 单行且 processed_at 保留）；重复摄取 → should_skip=True。
- **降级测试**：`test_reranker_fallback`（后端抛错 → CoreReranker 返回原序 + used_fallback）；ChunkRefiner LLM 失败 → 规则结果 + fallback_reason；Vision 禁用 → no-op。
- **Trace 断言**：`test_query_trace / test_ingestion_trace`——跑完链路后解析 traces.jsonl，断言 stage 名序列与关键字段（method/result_count/chunks）。
- **进度回调测试**：`test_pipeline_progress`——传收集型 on_progress，断言六次触发的 (stage, current) 序列。
- **JSONL logger 测试**：`test_jsonl_logger`——`write_trace` 后逐行 json.loads 断言字段。
- **E2E 召回回归**：`test_recall`——golden set 上算 hit_rate/MRR 与阈值比较（阈值保守设 0.0，数据就绪后上调）。
- **MCP 协议测试**：`test_mcp_client`——以子进程拉起 stdio Server，发 `initialize → tools/list → tools/call` JSON-RPC 序列，断言响应结构。

---

## 16. 构建顺序（阶段 A–I）

> 按依赖拓扑排序；每阶段完成即补测试。各阶段括号内是对应规格章节。

- **A 工程骨架**：pyproject(uv) + 目录树 + `main.py` 壳 + conftest + ruff/mypy 配置（3、15.1）
- **B Libs 可插拔层**：B1 LLM 抽象+工厂（8.1）→ B2 Embedding（8.2）→ B3 Splitter（8.4）→ B4 VectorStore 契约+ChromaStore（8.5）→ B5 Reranker+None 回退（8.6）→ B6 Evaluator+Custom（8.7）→ B7 各默认实现（8.1–8.7 各 Provider）→ B8/B9 Vision LLM（8.1.4）
- **C Ingestion MVP**：C1 types 契约（5）→ C2 FileIntegrity（8.3.2）→ C3 BaseLoader+PdfLoader（8.3.3）→ C4 DocumentChunker（9.3）→ C5 ChunkRefiner（9.4.1）→ C6 MetadataEnricher（9.4.2）→ C7 ImageCaptioner（9.4.3）→ C8 DenseEncoder（9.5.1）→ C9 SparseEncoder（9.5.2）→ C10 BatchProcessor（9.5.3）→ C11 BM25Indexer（9.6.2）→ C12 VectorUpserter（9.6.1）→ C13 ImageStorage（9.6.3）→ C14 IngestionPipeline 编排（9.1–9.2）→ C15 ingest.py CLI（9.8）
- **D Retrieval MVP**：D1 QueryProcessor（7.2）→ D2 DenseRetriever（7.3）→ D3 SparseRetriever（7.4）→ D4 RRFFusion（7.5）→ D5 HybridSearch（7.6）→ D6 CoreReranker（7.7）→ D7 query.py CLI（13.1）
- **E MCP Server**：E1 server+stdio 约束（10.2）→ E2 ProtocolHandler（10.3）→ E3 query_knowledge_hub（10.4）→ E4 list_collections（10.5）→ E5 get_document_summary（10.6）→ E6 Response/Citation/Multimodal（7.8–7.10）
- **F Trace 基建**：F1 TraceContext（6.1）→ F2 JSONL logger（6.4）→ F3 Query 链路打点（6.3 表）→ F4 Ingestion 链路打点 → F5 on_progress 回调（9.2）
- **G Dashboard**：G1 app+Overview（11.1/11.3）→ G2 DocumentManager（9.7）→ G3 Data Browser（11.4）→ G4 Ingestion Manager（11.5）→ G5 Ingestion Traces（11.6）→ G6 Query Traces（11.7）
- **H 评估体系**：H1 RagasEvaluator+compat shim（12.2/12.4）→ H2 CompositeEvaluator（12.3）→ H3 EvalRunner+golden set（12.1）→ H4 Evaluation Panel（11.8）→ H5 召回回归 E2E（15.3）
- **I 端到端验收**：I1 MCP Client 模拟 E2E → I2 Dashboard 冒烟 → I3 README → I4 契约测试补齐 → I5 全链路验收（17.2 清单）

---

## 17. 构建操作手册与验收清单

### 17.1 操作序列（构建完成后引导最终用户）

```bash
# 0) 环境
uv sync --extra dev
cp .env.example .env && $EDITOR .env        # 填至少一组密钥（见 3.3）

# 1) 摄取
uv run python scripts/ingest.py --path documents/demo.pdf --collection default
#   → data/db/*、data/images/*、logs/traces.jsonl 生成；再跑一次应显示 [SKIP]

# 2) 查询（CLI 验证）
uv run python scripts/query.py --query "demo 问题" --verbose

# 3) 面板
uv run python scripts/start_dashboard.py     # http://localhost:8501

# 4) MCP 接入（Copilot/Claude 的 mcpServers 配置示例）
# { "mcpServers": { "modular-rag": {
#     "command": "uv", "args": ["run", "python", "main.py"],
#     "cwd": "<项目根>" } } }

# 5) 评估
uv run python scripts/evaluate.py --json
uv run pytest tests/unit -q && uv run pytest -m "not llm" -q
```

### 17.2 交付前自查清单（对照 0.2 的 V1–V12 逐项打勾）

1. [ ] `uv sync` 无手工干预即可运行（V1）
2. [ ] 摄取 → 重复摄取 SKIP → 四类产物落盘（V2）
3. [ ] CLI 查询四段结果 + traces.jsonl 追加（V3）
4. [ ] stdio Server：stdout 纯协议、日志全 stderr（V4）
5. [ ] `tools/list` 三工具 + `query_knowledge_hub` 返回引用/图片（V5/V6）
6. [ ] Dashboard 六页面 + 进度条六阶段 + 瀑布图/两路对比/重排对比（V7/V8/V9）
7. [ ] 注释抽查 10 函数全达标（V10——第 2 节四项规范）
8. [ ] 单元测试零外部依赖全绿（V11）
9. [ ] 改 settings.yaml provider 零改码切换（V12）
10. [ ] 全部源文件头含模块 docstring；全部函数含前置 docstring（Args/Returns/Raises）+ 内部分步注释

---

*规格书完。任何与本文档冲突的实现直觉，以本文档为准；本文档未覆盖的边角行为，参照"最小惊讶原则"自行补齐并在注释中标注"规格未覆盖，按 X 理由实现"。*

