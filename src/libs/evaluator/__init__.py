"""评估层包入口：导出契约、空实现、Custom 评估器与工厂。

为什么存在这个模块
------------------
评估的调用方（``EvalRunner``、Evaluation Panel、CLI 脚本）只需要知道"给我一个
BaseEvaluator，我调 evaluate"。具体是 custom（hit_rate/mrr）、ragas 还是 composite，
由 ``EvaluatorFactory`` 按配置决定。包入口把这套导出面收敛到一处。

它在流水线中的位置
------------------
    EvalRunner / Dashboard → EvaluatorFactory.create(settings) → BaseEvaluator.evaluate

设计原则：
- **导出完备**：基类 + ``NoneEvaluator`` + ``CustomEvaluator`` + 工厂。
- **不预加载重依赖**：``ragas`` / ``composite`` 的模块不在这里 import（它们由工厂懒导入），
  因此 import 本包永远不会拖入 ragas / datasets。

注意事项：
- ``NoneEvaluator`` 定义在 ``base_evaluator`` 中（与 ``NoneReranker`` 同一设计：空实现
  和契约放一起，避免为"什么都不做"单开文件）。
"""

from __future__ import annotations

from src.libs.evaluator.base_evaluator import BaseEvaluator, NoneEvaluator
from src.libs.evaluator.custom_evaluator import CustomEvaluator
from src.libs.evaluator.evaluator_factory import EvaluatorFactory

__all__ = [
    "BaseEvaluator",
    "NoneEvaluator",
    "CustomEvaluator",
    "EvaluatorFactory",
]
