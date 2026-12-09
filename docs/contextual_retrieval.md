# 上下文感知分块（Contextual Retrieval）：A/B 实验报告

## 1. 要验证什么

给每个 chunk 前置一句"它在文档中的位置/主题"，再送去向量化与建索引，是否能提升召回？

这是 Anthropic 在 2024 年提出的 Contextual Retrieval 做法。本仓库实现了它
（`src/ingestion/transform/contextualizer.py`），并在**同一份语料、同一批问题**上做了对照实验。

## 2. 实验设置

| 项 | 值 |
|---|---|
| 语料 | 14 篇技术书 / 913 chunk / 119 张图 |
| 前缀模式 | `llm`（每个 chunk 一次调用，平均前缀 **31 字符**） |
| 对照组 | `default`（原始 chunk） |
| 实验组 | `ctx_default`（chunk = 前缀 + 原文，**chunk id 保持不变**） |
| 评估集 | 50 条合成 query，两组**共用同一份缓存**，问的是同一批问题 |
| 消除的变量 | 未重跑 refine / enrich / caption，仅重新向量化 + 重建 BM25 |

前缀样例（真实输出）：

```
数组理论基础部分通过C++与Java示例讲解二维数组内存地址是否连续。
二分查找题解中左闭右闭区间的代码实现，属数组理论基础部分的算法讲解。
```

## 3. 结果

| 配置 | 基线 recall@5 | 上下文 recall@5 | Δ | 基线 MRR | 上下文 MRR | Δ |
|---|---|---|---|---|---|---|
| dense-only | 62.0% | **68.0%** | **+6.0 pt** | 0.490 | 0.476 | -0.014 |
| sparse-only | 66.0% | 68.0% | +2.0 pt | 0.448 | 0.476 | +0.028 |
| **hybrid (RRF)** | **74.0%** | **68.0%** | **-6.0 pt** | 0.493 | 0.495 | +0.002 |

nDCG@10：dense 0.554 → 0.541，sparse 0.528 → 0.558，hybrid 0.585 → 0.587。

### 附：`rule` 模式（模板前缀）更差

用模板前缀（`文档《X》第 12/913 块，主题：…`，平均 57 字符）时，dense-only 从
62.0% **降到 58.0%**，hybrid 也从 74.0% 降到 58.0%。

原因很直接：模板里"第 N/M 块"这类**所有 chunk 共有**的样板文字，
既不提供区分度、又稀释了正文的语义信号。**结论：模板式前缀有害，要么用 LLM 生成
有信息量的前缀，要么不开这个功能。**

## 4. 结论：单路有效，融合失效

1. **稠密路明显受益（+6.0pt）**：前缀把"这段属于哪一章、讲什么"编码进向量，
   语义匹配确实更容易命中。
2. **稀疏路小幅受益（+2.0pt）**：前缀里的术语扩大了词面命中面。
3. **但混合检索倒退 6.0pt**，回到两路的单路水平——**融合没有增量了**。

对第 3 点最可能的解释：RRF 的收益来自两路**排序互补**。加上统一风格的前缀后，
两路看到的是同一份"章节主题描述"，排序相关性上升、互补性下降，融合不再能纠错；
同时前缀带来大量**跨 chunk 重复的主题词**，这些词对很多 query 都"看起来相关"，
把真正的答案挤出了前 5。

## 5. 为什么和公开结论不一致

Anthropic 的实验里，chunk 小（几百 token）、文档长且主题分散，上下文提供的
**区分度**很大。本仓库的情况相反：

- chunk 本身已有 700–900 字符，通常完整覆盖一个小节；
- 14 篇文档各自主题单一（一本讲动态规划、一本讲二叉树），前缀能补充的区分信息有限；
- 合成 query 由 chunk 原文生成，前缀引入的"通用主题词"反而成了干扰项。

**同一技术在另一份语料上仍可能有效**——所以这个功能保留在代码里，但**默认关闭**，
并且提供 `rule` / `llm` 两档模式与缓存，方便换语料后重跑本实验。

## 6. 复现方式

```powershell
# 1) 构建实验组（rule 零成本；llm 每块一次调用，结果有缓存）
uv run python scripts/experiment_contextual.py --mode llm --no-proxy

# 2) 两组用同一批问题各跑一次（必须共用 --query-cache）
uv run python scripts/benchmark_retrieval.py --collection default     --query-cache data/benchmark/queries_ab.json --skip-rerank
uv run python scripts/benchmark_retrieval.py --collection ctx_default --query-cache data/benchmark/queries_ab.json --skip-rerank

# 3) 清理实验数据
uv run python scripts/delete_documents.py --purge-collection --collection ctx_default --yes
```

> 评估集为 LLM 反向生成的**合成** query，指标偏乐观，只适合配置间的相对比较。

## 7. 结论怎么用

- 生产配置保持 `contextual_retrieval.enabled: false`；
- 若换成"长文档、多主题、小 chunk"的语料（如法规、论文合集），建议先跑本实验再决定；
- 这个实验本身是方法论示范：**新技术先用对照实验验证，再决定是否默认开启。**
