# 配置总览（唯一入口文档）

> 本文件把 Modular RAG MCP Server 需要配置的**全部内容**集中在一处：两个配置文件、
> 所有字段、所有环境变量、三套开箱配方、常见错误对照，以及一条自检命令。
> 项目代码里任何一个配置项都应能在这里找到解释；找不到就是文档缺陷，请补在这里。

---

## 1. 你要改的只有两样东西

| 文件 | 作用 | 是否入库 | 你需要做什么 |
|---|---|---|---|
| `.env`（复制自 `.env.example`） | **密钥**：API Key、端点等私密信息 | 否（已 gitignore） | 填**至少一组** provider 的密钥 |
| `config/settings.yaml` | **行为**：选哪个 provider、模型、检索参数、路径 | 是 | 大多数情况**不用改**（默认 DeepSeek + SiliconFlow BGE-M3） |

其他东西（Prompt 模板、数据目录、trace 路径）都有默认值，只有要定制时才动。

```powershell
copy .env.example .env
notepad .env
```

`.env` 由 `python-dotenv` 在导入 `src.core.settings` 时自动加载，且**不覆盖**已存在的
环境变量——所以 CI / 容器里注入的同名变量优先级更高。

---

## 2. 环境变量（`.env`）全表

| 变量 | 被谁读取 | 用途 | 何时必需 |
|---|---|---|---|
| `DEEPSEEK_API_KEY` | `DeepSeekLLM`、`DeepSeekVisionLLM` | DeepSeek 文本 / 视觉 | `llm.provider: deepseek` 或 `vision_llm.provider: deepseek` 时 |
| `OPENAI_API_KEY` | `OpenAILLM`、`OpenAIVisionLLM`、`OpenAIEmbedding`、`AzureEmbedding` 的兜底、Ragas Judge | OpenAI 官方或**任何 OpenAI 兼容网关**（SiliconFlow 等） | `llm/embedding/vision_llm.provider: openai` 时；跑 Ragas 评估时也用它 |
| `AZURE_OPENAI_API_KEY` | `AzureLLM`、`AzureVisionLLM`、`AzureEmbedding` | Azure OpenAI 密钥 | 任一 provider 为 `azure` 时 |
| `AZURE_OPENAI_ENDPOINT` | `AzureLLM`、`AzureVisionLLM`、`AzureEmbedding` | 形如 `https://<资源名>.openai.azure.com/` | 同上 |
| `OLLAMA_BASE_URL` | `OllamaLLM`、`OllamaEmbedding` | 默认 `http://localhost:11434` | 用 ollama 且非默认端口时 |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | **仅测试** `tests/integration/test_dense_encoder_azure.py` | Azure 编码集成测试跳过与否 | 只跑 `pytest -m llm` 时才需要 |

> 密钥**不要**写进 `config/settings.yaml`。yaml 里的 `api_key` 字段是占位，留空即可；
> 真要写也只能写非敏感的本地占位值。

---

## 3. `config/settings.yaml` 逐字段说明

### 3.1 `llm`（文本 LLM，必需段）

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `provider` | str | `deepseek` | `openai` / `azure` / `deepseek` / `ollama` |
| `model` | str | `deepseek-flash` | 模型名；Azure 下可被 `deployment_name` 覆盖 |
| `api_key` | str | `""` | 留空 → 走环境变量链（见下） |
| `temperature` | float | `0.0` | 采样温度 |
| `max_tokens` | int | `4096` | 生成上限；Ollama 映射为 `num_predict` |
| `base_url` | str? | 缺省 | **注意**：`OpenAILLM` 与 `DeepSeekLLM` 都**不读**这个字段（见 3.9 的坑） |
| `azure_endpoint` | str? | 缺省 | Azure 端点；`provider: openai` 时填了它就会切到 "Azure 兼容路由" |
| `deployment_name` | str? | 缺省 | Azure 部署名（决定 URL 里的 `deployments/{name}`） |
| `api_version` | str? | 缺省 | Azure API 版本，LLM 侧默认 `2024-02-15-preview` |
| `thinking` | str? | `disabled` | 推理模式：`enabled`/`disabled`/`auto`。**DeepSeek-V4.1 默认会"思考"**，思考 token 按输出计费，且可能占满 `max_tokens` 导致正文为空；清洗/元数据/图片打标应保持 `disabled`。 |

**Key 解析链**：`api_key`（构造参数，代码路径） → yaml 的 `llm.api_key`（**仅** openai/azure 读）→ 环境变量：

- `openai` → `OPENAI_API_KEY`
- `azure` → `AZURE_OPENAI_API_KEY`
- `deepseek` → `DEEPSEEK_API_KEY`（**有意不读** yaml 的 `llm.api_key`）
- `ollama` → 无需 Key

### 3.2 `embedding`（向量化，必需段）

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `provider` | str | `openai` | `openai`（含兼容网关）/ `azure` / `ollama` |
| `model` | str | `BAAI/bge-m3` | 模型名 |
| `dimensions` | int | `1024` | **必须与模型真实维度一致**，否则 Chroma 会维度不匹配 |
| `base_url` | str? | `https://api.siliconflow.cn/v1` | OpenAI 兼容网关地址（**这个字段会被读取**） |
| `api_key` | str? | `""` | 留空 → 环境变量 |
| `azure_endpoint` / `deployment_name` / `api_version` | str? | 缺省 | Azure 用；`api_version` 默认 `2024-02-01` |

**Key 解析链**：显式 → `embedding.api_key` → `OPENAI_API_KEY`（azure 时优先 `AZURE_OPENAI_API_KEY`，再退 `OPENAI_API_KEY`）。

### 3.3 `vision_llm`（图片打标，**整段可缺省**）

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `enabled` | bool | 段存在时**必填** | false = 不打标（ImageCaptioner 直接 no-op） |
| `provider` | str | `deepseek` | `deepseek` / `openai` / `azure`（**不支持 ollama**，见 3.9） |
| `model` | str | `deepseek-flash` | 模型名 |
| `max_image_size` | int | `2048` | 送模型前等比压缩的最大边长 |
| `base_url` | str? | `https://api.deepseek.com` | 只有 `DeepSeekVisionLLM` 读它 |
| `api_key` | str? | `""` | 留空 → 环境变量 |
| `azure_endpoint` / `deployment_name` / `api_version` | str? | 缺省 | Azure 用 |

> **整段删掉**即等于"不做图片打标"，比写 `enabled: false` 更省事。`temperature` /
> `max_tokens` 固定读 `llm` 段，vision 段不覆盖（规格 8.9-1）。

### 3.4 `vector_store`（必需段）

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `provider` | str | `chroma` | 当前仅实现 chroma |
| `persist_directory` | str | `./data/db/chroma` | 相对路径按**仓库根**解析 |
| `collection_name` | str | `knowledge_hub` | 默认集合名；工具调用时可传参覆盖 |

### 3.5 `retrieval`

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `dense_top_k` | int | `20` | 稠密召回候选数 |
| `sparse_top_k` | int | `20` | BM25 召回候选数 |
| `fusion_top_k` | int | `10` | RRF 融合后保留数 |
| `rrf_k` | int | `60` | RRF 平滑常数，必须 > 0 |

### 3.6 `rerank`

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `enabled` | bool | `false` | 总开关 |
| `provider` | str | `none` | `none` / `llm` / `cross_encoder` |
| `model` | str | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 仅 `cross_encoder` 使用 |
| `top_k` | int | `5` | 精排后保留数 |

> `cross_encoder` 需要额外安装 `sentence-transformers`（默认依赖里没有，体积大）。
> 未安装时构造函数抛错，`CoreReranker` 捕获后**降级为 NoneReranker**（只 warning），
> 查询仍可用。要用就 `uv add sentence-transformers`。

### 3.7 `evaluation`

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `enabled` | bool | `false` | false → `NoneEvaluator`（CLI `evaluate.py` 指标为空） |
| `provider` | str | `custom` | `custom` / `ragas` / `composite` |
| `metrics` | list | `["hit_rate","mrr","faithfulness"]` | 各评估器只取自己支持的子集 |

> `ragas` 会用到 `llm` 段与 `embedding` 段的密钥作为 Judge，不需要额外配置。
> `composite` 读取可选的 `evaluation.backends` 列表（该字段当前未被 Settings 建模，
> 通过 `getattr` 读取；yaml 里写了也不会报错，但会被 `from_dict` 忽略）。

### 3.8 `observability` 与 `ingestion`

| 段.字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `observability.log_level` | str | `INFO` | DEBUG/INFO/WARNING/ERROR |
| `observability.trace_enabled` | bool | `true` | 是否落 trace |
| `observability.trace_file` | str | `./logs/traces.jsonl` | 相对路径按仓库根解析 |
| `observability.structured_logging` | bool | `true` | 是否用 JSON 单行日志 |
| `ingestion.chunk_size` | int | `1000` | 切分长度（字符） |
| `ingestion.chunk_overlap` | int | `200` | 必须 < chunk_size |
| `ingestion.splitter` | str | `recursive` | 当前仅 recursive |
| `ingestion.max_images_per_chunk` | int | `6` | **单块最多几张图**。图片描述会放大 chunk，超出后按占位符边界再拆；6 张 × 约 324 字符 + 正文 ≈ 3000 字符，稳在 embedding 上限内 |
| `ingestion.chunk_refiner.use_llm` | bool | `true` | 关掉可省 LLM 调用（失败自动回退规则法） |
| `ingestion.chunk_refiner.prompt_path` | str? | `config/prompts/chunk_refinement.txt` | 自定义模板路径 |
| `ingestion.metadata_enricher.use_llm` | bool | `true` | 同上 |
| `ingestion.metadata_enricher.prompt_path` | str? | `config/prompts/metadata_enrichment.txt` | 同上 |

> `ingestion` 整段可缺省（此时 `Settings.ingestion is None`），但摄取流水线需要它，
> 建议保留。Prompt 模板另外两个（`image_captioning.txt`、`rerank.txt`）路径固定，
> 不可配置。

### 3.9 四个必须知道的坑（前三个是规格既定行为，第四个是 DeepSeek 计费特性）

1. **文本 LLM 不读 `llm.base_url`**：`OpenAILLM` 的端点解析是"显式参数 → `llm.azure_endpoint`
   的 Azure 兼容路由 → 官方默认"，`DeepSeekLLM` 固定 `https://api.deepseek.com`。
   因此**想用第三方 OpenAI 兼容网关做文本 LLM**，正确写法是：
   ```yaml
   llm:
     provider: "openai"
     azure_endpoint: "https://your-gateway.example.com"   # 会拼成 .../openai/deployments/<model>
     deployment_name: "your-model"
     api_version: "2024-02-15-preview"
   ```
   或者干脆用 `deepseek` / `ollama`。Embedding 侧没有这个限制，`embedding.base_url` 正常生效。
2. **Vision 不支持 ollama**：工厂只注册 `openai` / `azure` / `deepseek` 三个视觉 provider。
   写 `vision_llm.provider: ollama` 会在 ImageCaptioner 初始化时失败并**静默降级为不打标**
   （只记 error 日志）。全本地部署请把 `vision_llm` 整段删掉。
3. **`dimensions` 必须与模型真实维度一致**：Ollama 直接用配置值当返回值，OpenAI/Azure
   只对 `text-embedding-3*` 发 `dimensions` 参数；填错不会报错，但之后 Chroma 查询会
   维度不匹配。BGE-M3 = 1024，3-small = 1536，3-large = 3072，ada-002 = 1536。
4. **`llm.thinking` 别轻易打开**：DeepSeek-V4.1 默认会生成"思考 token"，它们按**输出**
   计费。实测同一个 chunk：默认模式烧满 4096 个 completion token 且正文为空（白花钱）；
   `thinking: "disabled"` 时只用 401 个 token、正常输出 667 字符。默认配置已设为
   `disabled`；只有确实需要复杂推理的场景才建议打开。

---

### 3.10 网络与代理（只让 RAG 直连，不影响其它应用）

代理客户端（Clash / v2ray / 公司 VPN）通常会把 `HTTP_PROXY` / `HTTPS_PROXY` 注入到新开的
终端里。RAG 的固定开销不大，但走代理会让 Vision/LLM 请求变慢（实测单张图 1.7s →
20s+）。**不需要关闭系统代理**，只要让 RAG 进程自己直连即可——环境变量是进程私有的。

三种开启方式（任选其一）：

```powershell
# 方式 A：命令行开关（只影响这次运行）
uv run python scripts/ingest.py --path documents --collection default --no-proxy
uv run python scripts/query.py --query "xxx" --no-proxy
uv run python scripts/start_dashboard.py --no-proxy

# 方式 B：只在当前终端会话设置环境变量（该终端里跑的 RAG 全部直连）
$env:MODULAR_RAG_DISABLE_PROXY = "1"
uv run python scripts/ingest.py --path documents --collection default

# 方式 C：MCP Client 配置里给这个 server 单独加 env（其它 MCP server 不受影响）
{
  "mcpServers": {
    "modular-rag": {
      "command": "uv", "args": ["run", "python", "main.py"],
      "cwd": "<项目根>",
      "env": { "MODULAR_RAG_DISABLE_PROXY": "1" }
    }
  }
}
```

行为说明：

- 进程启动早期把 `HTTP_PROXY / HTTPS_PROXY / ALL_PROXY`（含小写）从 **本进程** 的
  `os.environ` 摘掉，并设 `NO_PROXY=*`；httpx / openai SDK 在创建客户端时读的就是它；
- **系统代理（WinINET）与其它进程完全不动**，Edge、IDE、其它 MCP server 照常走代理；
- CLI 日志会写一行证据：`network | proxy disabled for this process (removed: HTTPS_PROXY)`；
- 退出后无需恢复（改动只在进程内存里）。

> 如果所在网络**必须**经代理才能出网（例如公司内网白名单），不要开这个开关。

## 4. 三套开箱配方

### 配方 A：默认（云端，最省事）

```dotenv
# .env
DEEPSEEK_API_KEY=sk-xxxxxxxx
OPENAI_API_KEY=sk-xxxxxxxx        # SiliconFlow 的 key，用于 BGE-M3 embedding
```
`config/settings.yaml` 保持仓库默认即可（`llm=deepseek` / `embedding=openai+SiliconFlow`）。
视觉打标也走 DeepSeek（默认 `vision_llm.provider: deepseek`，与 LLM 共用同一个 key）。

### 配方 B：全 Azure

```dotenv
# .env
AZURE_OPENAI_API_KEY=xxxxxxxx
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
```

```yaml
llm:
  provider: "azure"
  model: "gpt-4o"
  deployment_name: "gpt-4o"
  api_version: "2024-02-15-preview"
  temperature: 0.0
  max_tokens: 4096
embedding:
  provider: "azure"
  model: "text-embedding-3-large"
  deployment_name: "text-embedding-3-large"
  api_version: "2024-02-01"
  dimensions: 3072
vision_llm:
  enabled: true
  provider: "azure"
  model: "gpt-4o"
  deployment_name: "gpt-4o"
  max_image_size: 2048
```

### 配方 C：全本地（Ollama，无任何密钥）

```powershell
ollama serve
ollama pull qwen2.5:7b
ollama pull bge-m3
```

```yaml
llm:
  provider: "ollama"
  model: "qwen2.5:7b"
  temperature: 0.0
  max_tokens: 4096
embedding:
  provider: "ollama"
  model: "bge-m3"
  dimensions: 1024
# vision_llm 整段删掉：Ollama 视觉未实现
```

```dotenv
# .env 可留空；非默认端口才需要
OLLAMA_BASE_URL=http://localhost:11434
```

---

## 5. 路径与产物（一般不用改）

| 路径 | 来源 | 说明 |
|---|---|---|
| `data/db/chroma/` | `vector_store.persist_directory` | Chroma 持久化目录 |
| `data/db/bm25/{collection}/` | **固定** | BM25 JSON 索引（原子写） |
| `data/db/ingestion_history.db` | **固定** | SHA256 去重表（SQLite WAL） |
| `data/db/image_index.db` | **固定** | 图片索引（SQLite WAL） |
| `data/images/{collection}/` | **固定** | 图片原文件 |
| `logs/traces.jsonl` | `observability.trace_file` | 一行一 trace |
| `logs/YYYY-MM-DD/ingest.log` | **固定**（CLI 自动按日期分目录） | 摄取运行档案：每文件 START / 六阶段 / 进度 / 失败原因（文件之间用 `------------` 分隔） |
| `logs/YYYY-MM-DD/usage.jsonl` | **固定** | 每个文件的真实 token 用量（prompt/completion），费用报表的数据源 |
| `logs/YYYY-MM-DD/query.log`、`evaluate.log`、`rebuild_bm25.log` | **固定** | 其它 CLI 的运行档案 |
| `logs/eval_history.jsonl` | **固定** | 评估面板历史 |

所有相对路径都经 `resolve_path()` 锚定**仓库根**，与当前工作目录无关。

---

## 6. 常见错误对照表

| 现象 | 原因 | 处理 |
|---|---|---|
| `Failed to initialize LLM provider ... api key not found` | 对应 provider 的密钥没配 | 按第 2 节补 `.env`，或把 `llm.provider` 改成已配置的那家 |
| `Failed to initialize embedding provider 'openai': ... API key not found` | 缺 `OPENAI_API_KEY` | embedding 默认走 SiliconFlow，需要 `OPENAI_API_KEY` |
| 摄取/查询时 dense 报错、只剩 BM25 结果（有 `[WARN] 检索已降级为单路`） | Embedding 不可用，触发了单路降级 | 修 embedding 配置；这条警告本身是降级设计 |
| `vision_llm` 配了 ollama，但图片一直没 caption | 视觉工厂不支持 ollama，初始化失败后 no-op | 删掉 `vision_llm` 段，或换 openai/azure/deepseek |
| `rerank.provider: cross_encoder` 启动后没效果 | 未安装 `sentence-transformers`，降级成 NoneReranker | `uv add sentence-transformers`，或改 `provider: llm` / `none` |
| 查询结果为空，但摄取显示成功 | collection 不一致 | `scripts/query.py --collection <摄取时用的>`，或检查 `vector_store.collection_name` |
| Chroma 报维度不匹配 | `embedding.dimensions` 与模型真实维度不符 | 按 3.9-3 改正，然后清库重摄 |
| `SettingsError: Missing required field: llm.provider` | yaml 缺字段/写错层级 | 对照第 3 节补齐；字段名拼写即报错信息里的全路径 |
| 改了 `llm.base_url` 但请求仍打到官方端点 | 文本 LLM 不读该字段（3.9-1） | 用 `azure_endpoint` 兼容路由，或换 deepseek/ollama |

---

## 7. 配完怎么确认：一条命令

```powershell
uv run python scripts/check_config.py
```

它会逐项检查并给出 `OK / WARN / FAIL`：

- `config/settings.yaml` 能否加载、`.env` 是否存在；
- LLM / Embedding / Vision / Splitter / Reranker / Evaluator 能否按当前配置**构造成功**
  （只构造、不发网络请求），密钥是否解析到、"来自哪里"；
- 密钥**是不是占位符**：直接复制 `.env.example` 得到 `sk-xxxx` 时，结构能通过、但真实调用
  必然 401，脚本会标 ⚠️ 并让退出码变成 1；
- Chroma / BM25 / 图片 / trace 目录是否可写；
- 四个 Prompt 模板是否齐全；
- 最后给出"可以开始摄取/查询"或"还缺什么"的结论。

退出码：`0` 必需组件就绪（可能有 WARN）；`1` 有必需组件失败**或密钥仍是占位符**；
`2` 配置文件本身无法加载。

> 它**不会**把密钥打印出来，只报告"已解析 / 来自哪个环境变量 / 长度"。
> 想连真实链路一起验，再跑 `uv run python scripts/acceptance_check.py --with-llm`。

### 7.1 花了多少钱：`scripts/cost_report.py`

摄取时每个文件的真实 token 用量会写到 `logs/YYYY-MM-DD/usage.jsonl`，直接出费用表：

```powershell
uv run python scripts/cost_report.py              # 最新一天
uv run python scripts/cost_report.py --all        # 全部日期
uv run python scripts/cost_report.py --date 2026-12-04 --json
```

输出按文件、按服务（refine / enrich / vision / embedding）拆分，并按 DeepSeek 的
高峰/空闲时段自动套用不同单价；最贵的文件会单独点出来。图片按 token 计费
（deepseek-flash 原生多模态，单图最多 384 token），不按张数。

---

## 8. 安全与提交注意事项

- `.env`、`config/test_credentials.yaml`、`data/`、`logs/` 已在 `.gitignore` 中，**不要**强行 `git add -f`。
- 日志里不会打印密钥；`httpx` 的 INFO 日志已被压到 WARNING（防止端点 URL 泄露）。
- 团队共享时传 `.env.example`（骨架）而不是 `.env`；CI 用环境变量注入。
