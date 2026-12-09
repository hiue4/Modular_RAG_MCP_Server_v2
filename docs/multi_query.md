# 多查询检索（RAG-Fusion）：A/B 实验报告

## 1. 要验证什么

把一个问题改写成多个说法，分别检索再用 RRF 融合，能否提升召回？

这是 RAG-Fusion 的常见做法。本仓库实现了它：

- `src/core/query_engine/query_rewriter.py`：查询改写（`rule` / `llm` 两种模式，带缓存）
- `src/core/query_engine/multi_query.py`：多变体检索 + 跨变体 RRF 融合

## 2. 实验设置

| 项 | 值 |
|---|---|
| 语料 | 14 篇技术书 / 913 chunk / `default` collection |
| 评估集 | 50 条合成 query（与前几次实验**共用同一份缓存**） |
| 变体数 | 额外 3 个（共 4 条 query） |
| 对照组 | `hybrid`（双路召回 + RRF，单查询） |
| 实验组 | `hybrid + multi(rule)` / `hybrid + multi(llm)` |

## 3. 结果

| 配置 | recall@5 | MRR | nDCG@10 | P50 | P95 |
|---|---|---|---|---|---|
| hybrid（基线） | 74.0% | 0.493 | 0.585 | 156 ms | 219 ms |
| **hybrid + multi(rule)** | **78.0%** | **0.509** | **0.594** | 281 ms | 375 ms |
| hybrid + multi(llm) | 76.0% | 0.483 | 0.571 | 1,953 ms | 2,297 ms |

## 4. 结论

1. **规则模式是赢家**：recall@5 **+4.0 pt**、MRR **+0.016**、nDCG@10 **+0.009**，
   延迟只涨 1.7 倍（P95 219 → 375 ms）。
2. **LLM 模式反而更差**：recall +2.0 pt，但 MRR / nDCG **下降**，延迟涨约 10 倍。
   生成的"同义问法"引入了与原文不同的措辞，把正确答案在列表中的位置冲淡了。
3. 因此若要在服务路径里启用，应选 **`mode: rule`**，而不是直觉上"更强"的 LLM 模式。

### 为什么规则模式反而更好（重要）

规则变体是"关键词串"，它与 BM25 天然契合——多一种词序组合就多一次词面命中的机会；
而跨变体 RRF 融合恰恰奖励"被多个变体同时命中"的块。LLM 变体虽然语义更丰富，
但它会把不同变体引向不同的候选集，融合后反而互相稀释。

### 必须说明的偏差

评估集是**合成 query**（由 chunk 反向生成），天然偏向词面匹配，这**对规则模式有利、
对 LLM 模式不利**。换成人工标注的真实用户问法后，结论可能反转。
因此配置默认保持 `enabled: false`，等有真实标注集后再决定。

## 5. 接入状态

| 入口 | 是否接入 |
|---|---|
| `scripts/benchmark_retrieval.py` | ✅ 作为一组消融配置 |
| `scripts/query.py`（CLI） | ✅ 配置启用时自动包装；`--verbose` 的"两路详情"会退化为不显示（已知取舍） |
| MCP 工具 `query_knowledge_hub` | ❌ 未接入：该工具依赖 `HybridSearchResult` 的降级标记做告警，包装后会丢失诊断信息。接的话需要扩展详情契约 |

## 6. 复现

```powershell
# 规则模式（零 LLM 成本）
uv run python scripts/benchmark_retrieval.py --skip-rerank --multi-query-mode rule `
    --query-cache data/benchmark/queries_ab.json --no-proxy

# LLM 模式（改写结果有缓存，重复查询不重复付费）
uv run python scripts/benchmark_retrieval.py --skip-rerank --multi-query-mode llm `
    --query-cache data/benchmark/queries_ab.json --no-proxy
```

在 `config/settings.yaml` 里启用：

```yaml
retrieval:
  multi_query:
    enabled: true
    mode: "rule"
    max_variants: 3
```
