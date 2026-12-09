# Modular RAG MCP Server

> 本地优先（Local-First）、全链路可插拔、全链路可观测的 **RAG 知识库服务**，通过 **MCP（Model Context Protocol）**
> 以 stdio JSON-RPC 对外暴露 3 个工具，供 GitHub Copilot / Claude Desktop 等 MCP Client 直接调用；
> 同时提供 **Streamlit 六页面可视化管理面板** 与 **Ragas / Custom 双评估体系**。

## 1. 它是什么

一句话数据流：

```
PDF ──摄取──> Loader(MarkItDown) → Splitter(递归切分) → Transform(LLM 润色/元数据/图片打标)
        → Embedding(稠密+稀疏双路) → 存储(Chroma + BM25 + 图片库 + SQLite 哈希表)

用户查询 ──检索──> QueryProcessor(关键词/过滤解析) → Dense(向量) ∥ Sparse(BM25) 并行召回
        → Fusion(RRF 融合) → Rerank(可选精排) → ResponseBuilder(引用+多模态) → MCP 返回
```

两条链路（摄取、查询）全程打 Trace，逐阶段 JSONL 落盘，Dashboard 直接读取可视化。

## 2. 顶层架构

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

## 3. 目录结构

```
modular_rag_mcp_server/
├── main.py                      # MCP Server 进程入口
├── pyproject.toml               # uv / 依赖 / 工具链
├── PROJECT_SPEC.md              # 完整开发规格书（实现的唯一事实来源）
├── CONFIGURATION.md             # 配置总览：所有字段、环境变量、三套配方、错误对照
├── config/
│   ├── settings.yaml            # 主配置（provider 驱动的零改码切换）
│   └── prompts/                 # 4 个 LLM Prompt 模板
├── scripts/                     # ingest / query / evaluate / rebuild_bm25_index /
│                                # start_dashboard / acceptance_check / check_config
├── src/
│   ├── core/                    # 配置、契约类型、分词器、查询引擎、响应、trace
│   ├── ingestion/               # 六阶段摄取流水线 + 四存储写入 + 文档生命周期
│   ├── libs/                    # 可插拔抽象层（llm/embedding/loader/splitter/vector_store/reranker/evaluator）
│   ├── mcp_server/              # stdio Server、协议处理、3 个工具
│   └── observability/           # 日志、Streamlit Dashboard、评估体系
├── tests/                       # unit / integration / e2e / fixtures
├── data/                        # 运行时生成（gitignore）
└── logs/                        # traces.jsonl / eval_history.jsonl（gitignore）
```

## 4. 快速开始（uv）

> **配置只需要改两处**：项目根 `.env`（密钥）与 `config/settings.yaml`（provider/模型）。
> 每个字段、每个环境变量、三套开箱配方（默认云端 / 全 Azure / 全本地 Ollama）与常见
> 报错对照，全部集中在 **[CONFIGURATION.md](CONFIGURATION.md)**。

```bash
# 0) 环境
uv sync --extra dev
cp .env.example .env        # 填至少一组密钥（见 CONFIGURATION.md 第 2 节）

# 0.5) 配置自检：一条命令告诉你还缺什么（只构造组件，不发请求）
uv run python scripts/check_config.py

# 1) 摄取（重复执行同一文件会自动 SKIP：SHA256 去重）
uv run python scripts/ingest.py --path documents/demo.pdf --collection default
#   走代理很慢？加 --no-proxy 只让本进程直连（系统代理/其它应用不受影响）
uv run python scripts/ingest.py --path documents --collection default --no-proxy
#   每个阶段都会打日志，并落盘到 logs/YYYY-MM-DD/ingest.log：
#   Get-Content logs\2026-12-04\ingest.log -Wait -Tail 20    # 实时跟进度

# 2) 查询（CLI 验证：Dense / Sparse / Fusion / Rerank 四段结果）
uv run python scripts/query.py --query "demo 问题" --verbose

# 3) 可视化面板（六页面）
uv run python scripts/start_dashboard.py     # http://localhost:8501

# 4) stdio MCP Server
uv run python main.py

# 5) 评估 + 测试
uv run python scripts/evaluate.py --json
uv run pytest tests/unit -q
uv run pytest -m "not llm" -q
uv run ruff check src tests
uv run mypy src

# 6) 一条命令跑完离线验收（V1–V12 可判定部分，约 70 秒）
uv run python scripts/acceptance_check.py
```

### 运行日志（按日期落盘）

所有 CLI（ingest / query / evaluate / rebuild_bm25）都会把运行档案写到

```
logs/YYYY-MM-DD/ingest.log        # 每个文件的 START / 六阶段 / 完成 / 失败
logs/YYYY-MM-DD/query.log
logs/YYYY-MM-DD/evaluate.log
logs/YYYY-MM-DD/rebuild_bm25.log
```

每个阶段一行，长任务（图片打标、chunk 精修/增强）每约 10% 再打一行进度：

```
2026-12-04 13:19:24,101 INFO src.ingestion.pipeline [10.动态规划.pdf] START | collection=default
2026-12-04 13:19:30,882 INFO src.ingestion.pipeline [10.动态规划.pdf] load done | text=... | images=97 | 6.7s
2026-12-04 13:19:35,003 INFO src.ingestion.pipeline [10.动态规划.pdf] split done | chunks=186 | 4.1s
2026-12-04 13:19:52,117 INFO src.ingestion.transform.image_captioner ImageCaptioner: captioning 97 image(s) with 3 worker(s)
2026-12-04 13:22:40,551 INFO src.ingestion.transform.image_captioner [progress] captioning 10/97 (10%) | ok=10 failed=0
...
2026-12-04 13:38:12,008 INFO src.ingestion.pipeline [10.动态规划.pdf] upsert done | vectors=186 | images=97 | 2.1s
```

实时跟进度 / 事后回看：

```powershell
Get-Content logs\2026-12-04\ingest.log -Wait -Tail 20     # 实时
Get-Content logs\2026-12-04\ingest.log | Select-String "\[progress\]|done|FAIL"
```

文件之间有一行 `------------` 分隔；每个文件的真实 token 用量另存
`logs/YYYY-MM-DD/usage.jsonl`，用下面的命令出费用表：

```powershell
uv run python scripts/cost_report.py            # 按文件/按服务（refine/enrich/vision/embedding）
uv run python scripts/cost_report.py --all --json
```

### 删除已摄取的数据（测试用，源 PDF 不动）

```powershell
# 看某个 collection 里有哪些文档
uv run python scripts/delete_documents.py --list --collection default

# 删一篇（四存储级联；加 --rebuild-bm25 顺带清掉 BM25 残留 postings）
uv run python scripts/delete_documents.py --path "documents/10.动态规划（V3.0）.pdf" `
    --collection default --yes --rebuild-bm25

# 清空整个 collection（想干净重跑时用）
uv run python scripts/delete_documents.py --purge-collection --collection default --yes
```
不加 `--yes` 只打印将要删除什么，不会真的删。

### 检索质量基准（recall@k / MRR / nDCG@k + 消融）

```powershell
# 50 条合成 query，四组配置对比（约 5–8 分钟，成本 < ¥1）
uv run python scripts/benchmark_retrieval.py --limit 50 --no-proxy
# 不测精排（省 LLM 调用）
uv run python scripts/benchmark_retrieval.py --limit 50 --skip-rerank
```

输出 `docs/benchmark.md`（表格报告）与 `data/benchmark/results_*.json`（原始指标）。

> **合成标注集**：问题由 LLM 从 chunk 反向生成，与原文措辞相近，指标偏乐观；
> 它适合做**配置间的相对比较**，不代表绝对检索质量。对外引用时请如实标注。

本仓库实测（650 chunk / 13 篇文档 / 50 条 query）：

| 配置 | recall@5 | MRR | nDCG@10 | P50 | P95 |
|---|---|---|---|---|---|
| dense-only | 62.0% | 0.413 | 0.501 | 125 ms | 156 ms |
| sparse-only (BM25) | 72.0% | 0.462 | 0.548 | 125 ms | 141 ms |
| hybrid (RRF) | 74.0% | 0.481 | 0.568 | 140 ms | 250 ms |
| hybrid + LLM 精排 | 80.0% | 0.571 | 0.638 | 2.6 s | 3.0 s |

结论：双路 + RRF 相比纯稠密 recall@5 **+12.0pt**；精排再 **+6.0pt**，但延迟高一个数量级——
**精排应作为可选开关，而不是默认链路**。

### 上下文感知分块（默认关闭）

给每个 chunk 前置一句"它在文档中的位置/主题"再向量化，是一种常见优化。本仓库实现并
做了 A/B 对照（见 [docs/contextual_retrieval.md](docs/contextual_retrieval.md)）：

| 模式 | 稠密路 recall@5 | 混合检索 recall@5 |
|---|---|---|
| 不开（基线） | 62.0% | **74.0%** |
| 模板前缀（rule） | 58.0% | 58.0% |
| LLM 前缀（llm） | **68.0%** | 68.0% |

结论：单路有效（稠密 +6pt），但**混合检索反而下降**——两路排序相关性上升、互补性下降，
RRF 失去纠错空间。因此**默认关闭**，配置项保留以便换语料后重跑实验。

### 多查询检索（默认关闭）

把问题改写成多个说法分别检索再融合（RAG-Fusion），详见
[docs/multi_query.md](docs/multi_query.md)：

| 配置 | recall@5 | MRR | nDCG@10 | P95 |
|---|---|---|---|---|
| hybrid（基线） | 74.0% | 0.493 | 0.585 | 219 ms |
| **hybrid + multi(rule)** | **78.0%** | **0.509** | **0.594** | 375 ms |
| hybrid + multi(llm) | 76.0% | 0.483 | 0.571 | 2,297 ms |

反直觉的结论：**零成本的规则改写打赢了 LLM 改写**（+4.0pt vs +2.0pt，且 MRR/nDCG 更好）。
合成评估集天然偏向词面匹配，这一结论需要用人工标注集复核，因此默认关闭。




MCP Client（Claude Desktop / Copilot）配置示例：
```json
{ "mcpServers": { "modular-rag": {
    "command": "uv", "args": ["run", "python", "main.py"],
    "cwd": "<项目根>" } } }
```

## 5. 设计原则

| 原则 | 落地方式 |
|------|----------|
| 可插拔 | 每类组件 `Base*` 抽象 + `*Factory` 按 `settings.yaml` 的 provider 字段路由；换实现零改码 |
| 优雅降级 | LLM 润色失败 → 规则法；Vision 失败 → 跳过打标；Rerank 失败 → 原序返回；Dense/Sparse 单路失败 → 另一路兜底 |
| 幂等 | 文件级 SHA256 去重 + 确定性 chunk/vector ID + Chroma upsert 语义，重复摄取零重复数据 |
| 可观测 | 显式 `trace.record_stage()` 打点，一行一 JSONL，Dashboard 动态渲染（读 `method`/`provider` 字段，换组件不改页面代码） |
| 本地优先 | Chroma 嵌入式 PersistentClient、BM25 用 JSON 落盘、SQLite WAL，无需任何外部 DB 服务 |

## 6. 验收清单

见 `PROJECT_SPEC.md` 第 17.2 节（V1–V12）。其中：

- `uv sync` 一键装齐依赖；
- `uv run pytest tests/unit -q` 全部通过且**不需要任何 API Key**（外部服务全部 mock）；
- `main.py` 的 stdout 只允许 JSON-RPC 报文，所有日志走 stderr。

**一条命令验收**（推荐）：

```bash
uv run python scripts/acceptance_check.py            # 全套离线检查（约 40s）
uv run python scripts/acceptance_check.py --fast     # 提交前快检（约 10s）
uv run python scripts/acceptance_check.py --with-llm # 额外跑真实 LLM/Vision 用例（需密钥）
uv run python scripts/acceptance_check.py --json     # 追加机器可读结果，便于 CI
```

脚本会依次执行：锁一致性 → ruff → mypy → 单元测试 → 全量离线套件 → CLI 冒烟 →
注释审计，最后打印 V1–V12 打勾清单；退出码 `0` 表示已执行检查全部通过。
需要真实密钥的 V2/V3 会被如实标记为"跳过"，不会伪装成通过。

## 7. 交付自检（本仓库本地实测结果）

单条命令的输出形如：

```text
[1/7] ✅ 依赖锁一致性（V1）  uv.lock 与 pyproject.toml 一致
[2/7] ✅ Lint（ruff）        零告警
[3/7] ✅ 类型检查（mypy）    103 个源文件零错误
[4/7] ✅ 单元测试（V11）     812 passed
[5/7] ✅ 全量离线套件        828 passed, 2 skipped
[6/7] ✅ CLI 入口冒烟        5/5 通过
[7/7] ✅ 注释完整性（V10）   841 个类/函数，缺失 0 处
结论：✅ 已执行的检查全部通过
```

等价的手工命令：

```text
uv sync --extra dev                           # 229 packages, 0 error
uv run ruff check src tests main.py scripts   # All checks passed!
uv run mypy src                               # Success: no issues found in 103 source files
uv run pytest -m "not llm" -q                  # 859 passed, 1 skipped, 5 deselected
uv run pytest tests/unit -q                    # 812 passed（零外部依赖，无需 API Key）
```

代码规模：`src/` 103 个模块约 24,000 行；`tests/` 77 个文件约 13,200 行；`scripts/` 5 个
CLI 约 1,500 行。

测试分布：`tests/unit` 50 个文件、`tests/integration` 12 个文件（真实 PDF 解析 / 真实
Chroma / 真实 BM25 / 真实 SQLite / 真实 MCP 处理器）、`tests/e2e` 5 个文件（真实
stdio MCP 子进程、`main.py` 启动、Streamlit HTTP 200、CLI 摄取、召回回归）。

标注 `llm` 的用例（真实 LLM / Vision / Azure Embedding / Ragas 打分）在未配置密钥时
自动 skip / deselect，因此 `pytest -m "not llm"` 在任何机器上都应全绿。

注释规范自检：对 `src/` 全部 841 个类与函数做 AST 扫描，**模块 docstring、函数
docstring、Args/Returns/Raises 四段缺失数均为 0**。

已知边界（需真实密钥才能真正跑通的路径）：

- `scripts/ingest.py` 的真实 Embedding 调用、`scripts/query.py` 的稠密召回、Vision 打标、
  Ragas 打分：未配置 `.env` 时按设计降级（规则法 / 单路检索 / 跳过打标 / NoneEvaluator）。
- `tests/fixtures/golden_test_set.json` 目前只含 query 与 reference_answer，
  `expected_chunk_ids` 为空，因此召回回归用例在标注补齐前 skip（阈值按规格保守设 0.0）。

## 8. 许可

MIT
