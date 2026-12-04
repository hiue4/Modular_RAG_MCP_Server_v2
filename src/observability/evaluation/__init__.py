"""评估体系包：EvalRunner、Ragas/Composite 评估器与 Ragas 导入兼容 shim。

为什么存在这个包
----------------
评估是检索质量与生成质量的"观测闭环"：EvalRunner 负责编排一次完整 run，RagasEvaluator
与 CompositeEvaluator 负责把外部评估框架/多后端组合适配成项目统一的
``BaseEvaluator.evaluate(...) -> Dict[str, float]`` 契约，``_ragas_compat`` 负责在
现代 langchain 栈上修补 ragas 0.4.x 的导入断点。三者共同支撑 CLI ``scripts/evaluate.py``、
Streamlit 评估面板与召回回归 E2E。

它在流水线中的位置
------------------
    tests/fixtures/golden_test_set.json
        └─> EvalRunner ──> HybridSearch/Reranker ──> BaseEvaluator
                                                     ├─ CustomEvaluator（custom）
                                                     ├─ RagasEvaluator（ragas）
                                                     └─ CompositeEvaluator（composite）

设计原则：
- **惰性重依赖**：包 ``__init__`` 不 import 任何子模块，尤其不 import ragas；调用方按需
  显式 ``from src.observability.evaluation.eval_runner import EvalRunner``。
- **单一契约**：所有评估器对外都只暴露 ``evaluate`` 指标字典，便于工厂路由与报告合并。
- **可诊断**：导入/配置/密钥失败都必须给出可操作的错误信息（见 ``_ragas_compat``）。

注意事项：
- ``__all__`` 列的是**子模块名**而不是类名：包初始化时不做任何 import，避免
  ``import src.observability.evaluation`` 意外拖入 ragas 的重依赖。
- 需要类时请从对应子模块显式导入，例如
  ``from src.observability.evaluation.ragas_evaluator import RagasEvaluator``。
"""

from __future__ import annotations

# 只声明公开子模块；真正的类由调用方从子模块显式导入（保持包的惰性）。
__all__ = [
    "composite_evaluator",
    "eval_runner",
    "ragas_evaluator",
]
