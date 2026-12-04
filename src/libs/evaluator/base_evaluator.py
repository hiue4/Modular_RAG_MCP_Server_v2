"""Evaluator 抽象契约：评估后端必须实现的 ``evaluate`` 语义 + 空实现 ``NoneEvaluator``。

为什么存在这个模块
------------------
评估有两种来源：RAGAS（LLM-as-Judge，依赖重、成本高）与 Custom（hit_rate / mrr 这类
纯检索指标，零依赖）。它们的入参一致（query + 检索到的 chunks + 可选答案/标准答案），
输出一致（``{指标名: float}``），因此可以共用同一份抽象，让 EvalRunner / Dashboard
用同一套代码驱动任意评估器。

``NoneEvaluator`` 与基类同文件：它是"评估关闭"的合法实现（返回空指标字典），
让调用方不必到处写 ``if evaluator is None``。

它在流水线中的位置
------------------
    EvalRunner / Evaluation Panel → EvaluatorFactory.create(settings) → BaseEvaluator.evaluate
                                        ├─ NoneEvaluator（enabled=False）
                                        ├─ CustomEvaluator（hit_rate / mrr）
                                        └─ RagasEvaluator / CompositeEvaluator（懒导入）

设计原则：
- **统一返回结构**：指标名 → float。不返回 dataclass、不返回对象，方便直接落
  ``logs/eval_history.jsonl`` 与 Dashboard 展示。
- **共享校验**：``validate_query`` / ``validate_retrieved_chunks`` 在基类，
  所有评估器对"空 query / 空候选"的反应一致（空列表是 ValueError，规格 8.7）。
- **延迟依赖**：本模块零第三方依赖，RAGAS 之类的重依赖只在对应实现里懒导入。

注意事项：
- ``generated_answer`` 与 ``ground_truth`` 是**可选**参数：hit_rate/mrr 不需要答案，
  faithfulness 之类的指标则需要。各实现必须自行决定"缺失时是报错还是跳过"。
- 评估器不应修改传入的 chunks 列表或其元素——它是只读观测者。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from src.observability.logger import get_logger

logger = get_logger("modular-rag.evaluator")


class BaseEvaluator(ABC):
    """评估后端的抽象基类。

    职责：
        定义"给定查询与检索结果，产出指标字典"的统一契约。

    设计原则：
        - 只抽象 ``evaluate``：指标如何计算完全由实现决定。
        - 校验下放基类：保证所有评估器在非法入参上抛同样的 ``ValueError``。

    Attributes:
        无实例属性：评估器状态（LLM 客户端、指标列表）由子类自行持有。

    Example:
        >>> class CountEvaluator(BaseEvaluator):
        ...     def evaluate(self, query, retrieved_chunks, generated_answer=None,
        ...                  ground_truth=None, trace=None, **kwargs):
        ...         self.validate_query(query)
        ...         self.validate_retrieved_chunks(retrieved_chunks)
        ...         return {"chunk_count": float(len(retrieved_chunks))}
        >>> CountEvaluator().evaluate("q", [{"id": "a"}])
        {'chunk_count': 1.0}

    Note:
        返回值里的指标名是**自由字符串**：不同评估器的指标集合不同，
        合并（CompositeEvaluator）时同名键后者覆盖前者（规格 12.3）。
    """

    @abstractmethod
    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[dict[str, Any]],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """评估一次检索（可选地评估生成答案）。

        Args:
            query: 用户查询文本（非空）。
            retrieved_chunks: 检索结果列表；每项可以是 ``RetrievalResult``、dict、
                或带 ``chunk_id``/``id`` 属性的对象（具体取值规则由实现决定）。
            generated_answer: 可选生成答案；LLM-as-Judge 类指标需要，检索类指标忽略。
            ground_truth: 可选标准答案/标准 ID 集合；形态由实现适配。
            trace: 可选 ``TraceContext``；本层不埋点（评估耗时由 EvalRunner 记录）。
            **kwargs: 实现私有参数。

        Returns:
            ``{指标名: float}``；无可用指标时返回空 dict。

        Raises:
            ValueError: query 为空、retrieved_chunks 为空列表/非列表时。
            NotImplementedError: 子类未实现时。

        Note:
            实现**不得**吞掉"指标计算失败"：要么抛异常（由 EvalRunner 决定是否继续），
            要么在返回值里省略该指标。静默返回 0.0 会让评估面板显示虚假的退化。
        """
        # 抽象方法显式抛错，避免漏实现时返回空 dict 被误读为"没有指标可算"。
        raise NotImplementedError

    def validate_query(self, query: Any) -> None:
        """校验查询文本非空。

        Args:
            query: 待校验的查询。

        Returns:
            None（校验通过即返回）。

        Raises:
            ValueError: ``query`` 不是字符串或 strip 后为空时。

        Note:
            与 reranker 层同一套语义，便于统一错误处理；评估对空 query 无任何意义。
        """
        # 非字符串 query 会在指标计算或 LLM 调用处变成难定位的错误，提前拦住。
        if not isinstance(query, str):
            raise ValueError(f"query must be a string, got {type(query).__name__}")
        # 空白 query 无法对齐任何 ground truth，直接报错。
        if not query.strip():
            raise ValueError("query must be a non-empty string")

    def validate_retrieved_chunks(self, retrieved_chunks: Any) -> None:
        """校验检索结果列表非空且形态可用。

        Args:
            retrieved_chunks: 待校验的检索结果序列。

        Returns:
            None（校验通过即返回）。

        Raises:
            ValueError: 不是 list/tuple，或为空列表时（规格 8.7 明确要求空列表报错）。

        Note:
            空列表在这里是**错误**而不是"0 命中"：评估需要至少一条结果才能判断命中率；
            如果确实一次都没召回，那是检索链路的异常，应当在 EvalRunner 层单独记录，
            而不是让评估器返回一组看似正常的 0.0 指标。
            tuple 也接受：observability 层的评估器把入参标注为 ``Sequence``，
            这里放宽半档避免"同一个列表换成 tuple 就报错"的隐性不兼容。
        """
        # Step 1: 容器类型校验（str 也是可迭代的，必须排除；tuple 按 Sequence 语义接受）。
        if not isinstance(retrieved_chunks, (list, tuple)):
            raise ValueError(
                f"retrieved_chunks must be a list, "
                f"got {type(retrieved_chunks).__name__}"
            )
        # Step 2: 空列表 → ValueError（见 docstring 的 Note）。
        if not retrieved_chunks:
            raise ValueError("retrieved_chunks must not be empty")

        # Step 3: 逐项形态校验：允许 str / mapping / 带 id 属性的对象三种（与 _extract_ids 对齐）。
        for index, chunk in enumerate(retrieved_chunks):
            if isinstance(chunk, str) or isinstance(chunk, Mapping):
                continue
            # 对象形态：只要有 id / chunk_id 任一属性就认为可提取。
            if hasattr(chunk, "id") or hasattr(chunk, "chunk_id"):
                continue
            raise ValueError(
                f"retrieved_chunks[{index}] must be a str, a mapping, or an object "
                f"with an 'id'/'chunk_id' attribute, got {type(chunk).__name__}"
            )


class NoneEvaluator(BaseEvaluator):
    """空评估器：只做入参校验，恒返回空指标字典（评估关闭时的实现）。

    职责：
        让"不评估"成为合法的评估器，调用方无需写 ``if evaluator is None``。

    设计原则：
        - 零依赖、零计算：不构造任何模型客户端。
        - 仍然校验：即使在关闭状态下，非法入参也应尽早暴露（避免上游带着 bug 上线）。

    Attributes:
        无实例属性。

    Example:
        >>> NoneEvaluator().evaluate("q", [{"id": "a"}])
        {}

    Note:
        返回新的空 dict（而不是共享常量）：调用方若往里写指标，不会污染下一次调用。
    """

    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[dict[str, Any]],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """校验入参后返回空指标字典。

        Args:
            query: 用户查询文本（非空）。
            retrieved_chunks: 检索结果列表（非空）。
            generated_answer: 忽略。
            ground_truth: 忽略。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            空字典 ``{}``。

        Raises:
            ValueError: query 为空或 retrieved_chunks 为空/非法时。
        """
        # Step 1: 即便不产出指标，也要校验——关闭评估不该掩盖上游的非法调用。
        self.validate_query(query)
        self.validate_retrieved_chunks(retrieved_chunks)

        # Step 2: 返回全新的空 dict，避免调用方写入后影响后续调用。
        return {}
