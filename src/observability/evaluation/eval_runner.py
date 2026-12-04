"""Golden-set 评估执行器：一次 run 串起检索 → 生成回答 → 打分 → 聚合报告。

为什么存在这个模块
------------------
评估不是"调用一下 evaluator"这么简单：要读 golden test set、按每个 query 跑检索、
为 RAGAS 这类需要 Answer 的指标准备答案（面板填的 / 生成器给的 / 检索片段兜底）、
在检索后可选精排、把每个 query 的指标聚合成全局均值、最后落成可 JSON 化的报告。
这些编排逻辑如果散落在 CLI 与 Dashboard 里，两条入口必然分叉。EvalRunner 是**唯一**
的编排点：CLI（scripts/evaluate.py）与 Streamlit 评估面板都只构造它并调用 ``run``。

它在流水线中的位置
------------------
    tests/fixtures/golden_test_set.json
        └─> EvalRunner.run(test_set_path, top_k, collection)
              ├─> HybridSearch.search(...) ──> (可选) CoreReranker.rerank(...)
              ├─> 三级答案回退（override / generator / chunk 拼接）
              ├─> BaseEvaluator.evaluate(...)  # custom / ragas / composite
              └─> EvalReport（每 query 明细 + 跨 query 聚合）

设计原则：
- **依赖注入**：hybrid_search / evaluator / answer_generator / reranker 全部从构造器注入，
  没有隐式全局状态；测试可只注入假 evaluator 验证编排本身。
- **逐点容错**：单条 query 的检索或评估失败只 warning + 空指标，不中断整轮 run——
  否则一条脏数据会让整个评估报告不可用。
- **CWD 无关**：test set 等相对路径一律经 ``resolve_path`` 锚定仓库根（规格 2.4）。
- **报告可序列化**：``to_dict`` 输出纯 JSON 类型，分值统一 round 4，直接进
  ``logs/eval_history.jsonl`` 与 Dashboard。

注意事项：
- ``ground_truth`` 固定传 ``{"ids": expected_chunk_ids}``：这是 CustomEvaluator
  （hit_rate / mrr）认得的形态（规格 8.7/12.1）；RAGAS 的 reference-free 指标会忽略它。
- 有 reranker 时先取 ``top_k * 2`` 候选再精排回 ``top_k``；没有 reranker 时不额外召回，
  避免"评估口径"与线上口径不一致。
- 本模块不 import ragas / chromadb 等重依赖，只依赖标准库与项目内轻量模块。
"""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.core.settings import resolve_path
from src.observability.logger import get_logger

logger = get_logger("modular-rag.evaluation.eval_runner")

# 答案兜底时最多拼接的 chunk 数（规格 12.1：前 5 chunk 文本拼接）。
_MAX_FALLBACK_CHUNKS = 5

# chunk_id 的候选字段/属性名，按优先级探测（与 CustomEvaluator._ID_FIELDS 对齐）。
_CHUNK_ID_FIELDS: tuple[str, ...] = ("id", "chunk_id", "document_id", "doc_id")

# chunk 文本的候选字段/属性名（dict 与对象两套形态共用）。
_CHUNK_TEXT_FIELDS: tuple[str, ...] = ("text", "content", "page_content")


def _coerce_str_list(value: Any) -> list[str]:
    """把 golden case 的 ID/source 字段归一成字符串列表。

    Args:
        value: 原始值；可能是 None、单个字符串、列表/元组或其它类型。

    Returns:
        字符串列表；None/无法识别的类型返回 ``[]``，单字符串包成单元素列表。

    Raises:
        无。容忍缺字段与轻微格式偏差是 ``from_dict`` 的明确契约。

    Note:
        手工维护的 golden set 经常把单元素写成字符串而不是列表；这里统一吸收，
        避免一条格式瑕疵让整份测试集无法加载。
    """
    # Step 1: 缺失/None 直接视为空列表。
    if value is None:
        return []
    # Step 2: 单字符串是常见简写，包成单元素列表。
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    # Step 3: 列表/元组逐项转字符串，过滤 None 与空白。
    if isinstance(value, (list, tuple)):
        return [
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        ]
    # Step 4: 其它类型不猜，按空列表处理。
    return []


@dataclass
class GoldenTestCase:
    """golden test set 中的一条评估样本。

    职责：
        承载一条"查询 → 期望 chunk / 来源 / 参考答案"的静态测试数据，作为 EvalRunner
        与评估器之间的输入契约。

    设计原则：
        - **容错加载**：四个字段中只有 query 是语义必需，其余缺失都落成空值，避免手工
          维护的 JSON 因一个字段写漏而整份测试集不可用。
        - **不可变消费**：EvalRunner 只读本对象，不会原地修改 expected 列表。

    Attributes:
        query: 用户查询文本。
        expected_chunk_ids: 期望命中的 chunk ID 列表；CustomEvaluator 用它算
            hit_rate / mrr。允许为空（此时检索类指标恒为 0）。
        expected_sources: 期望来源文件列表；当前仅作报告/人工核对用，不参与打分。
        reference_answer: 参考答案；RAGAS 的 reference-free 指标不消费它，但面板会用它
            预填"人工回答"输入框。

    Example:
        >>> case = GoldenTestCase.from_dict({"query": "什么是 RRF？"})
        >>> case.expected_chunk_ids
        []

    Note:
        ``from_dict`` 刻意容忍缺字段：golden set 由人手维护，一条用例只写 query 也应该
        能被加载（只是检索类指标拿不到 ground truth）。
    """

    query: str
    expected_chunk_ids: list[str] = field(default_factory=list)
    expected_sources: list[str] = field(default_factory=list)
    reference_answer: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GoldenTestCase:
        """从 JSON dict 构造用例（缺字段用默认值补齐）。

        Args:
            data: 单条用例的 mapping，至少应含 ``query``。

        Returns:
            构造完成的 GoldenTestCase。

        Raises:
            ValueError: ``data`` 不是 mapping 时。

        Note:
            ``query`` 缺失时落成空串而不是抛错：加载阶段保持宽松，真正的"空 query 无法
            评估"由 EvalRunner 在逐点评估时 warning 并跳过。
        """
        # Step 1: 契约要求输入是 mapping（JSON object）。
        if not isinstance(data, Mapping):
            raise ValueError(
                f"Golden test case must be a mapping, got {type(data).__name__}"
            )

        # Step 2: query 缺失/None 落成空串，其余字段走统一的列表/字符串归一。
        raw_query = data.get("query")
        query = raw_query.strip() if isinstance(raw_query, str) else ""
        raw_reference = data.get("reference_answer")
        reference_answer = (
            raw_reference.strip() if isinstance(raw_reference, str) else ""
        )
        return cls(
            query=query,
            expected_chunk_ids=_coerce_str_list(data.get("expected_chunk_ids")),
            expected_sources=_coerce_str_list(data.get("expected_sources")),
            reference_answer=reference_answer,
        )

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 友好的 dict。

        Args:
            无。

        Returns:
            含四个字段的 dict（与 golden set 的磁盘格式一致）。

        Raises:
            无。
        """
        # 列表做浅拷贝，避免调用方修改返回值污染用例对象。
        return {
            "query": self.query,
            "expected_chunk_ids": list(self.expected_chunk_ids),
            "expected_sources": list(self.expected_sources),
            "reference_answer": self.reference_answer,
        }


@dataclass
class QueryResult:
    """单条 query 的评估结果。

    职责：
        固化"这条 query 检索到了什么、回答是什么、各指标多少、耗时多少"，供报告明细
        与 Dashboard 逐条 expander 展示。

    设计原则：
        - **纯数据**：只做字段容器，不持有检索器/评估器引用，便于 JSON 序列化。
        - **精度控制**：分值与耗时只在 ``to_dict`` 边界 round，内存值保持原精度。

    Attributes:
        query: 用户查询文本。
        retrieved_chunk_ids: 检索到的 chunk ID 列表（按最终排序）。
        generated_answer: 实际送进评估器的回答（override / generator / 兜底拼接）。
        metrics: 该 query 的指标字典；评估失败时为空 dict。
        elapsed_ms: 该 query 端到端耗时（毫秒），含检索、精排、回答构造与打分。

    Example:
        >>> QueryResult(query="q", retrieved_chunk_ids=["a"], generated_answer="A",
        ...             metrics={"hit_rate": 1.0}, elapsed_ms=12.5).to_dict()["metrics"]
        {'hit_rate': 1.0}
    """

    query: str
    retrieved_chunk_ids: list[str]
    generated_answer: str
    metrics: dict[str, float]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 友好的 dict（分值 round 4，耗时 round 2）。

        Args:
            无。

        Returns:
            含五个字段的 dict。

        Raises:
            无。
        """
        # 指标统一 round 4：JSONL 里保留 4 位小数足够比较，也避免浮点噪声刷屏。
        return {
            "query": self.query,
            "retrieved_chunk_ids": list(self.retrieved_chunk_ids),
            "generated_answer": self.generated_answer,
            "metrics": {
                name: round(float(value), 4) for name, value in self.metrics.items()
            },
            "elapsed_ms": round(float(self.elapsed_ms), 2),
        }


@dataclass
class EvalReport:
    """一次完整评估的汇总报告。

    职责：
        把逐 query 明细与跨 query 聚合指标封装成一个可 JSON 化、可落历史记录的只读
        结果对象，是 CLI / Dashboard / E2E 测试的共同输出契约。

    设计原则：
        - **可序列化**：``to_dict`` 只产出 JSON 原生类型，不泄漏 Path / dataclass。
        - **分值统一精度**：所有指标在序列化时 round 4，保证不同轮次可直接对比。

    Attributes:
        query_results: 每条 query 的明细结果（顺序与测试集一致）。
        aggregate_metrics: 跨 query 的逐指标平均值；某指标只在部分 query 上出现时，
            按"出现的 query"取平均（不是除以总 query 数）。
        total_elapsed_ms: 整轮评估耗时（毫秒）。
        evaluator_name: 实际使用的评估器类名（如 ``CustomEvaluator``）。
        test_set_path: 测试集绝对路径（便于历史记录追溯）。

    Example:
        >>> report = EvalReport(query_results=[], aggregate_metrics={"hit_rate": 0.5},
        ...                     total_elapsed_ms=1.0, evaluator_name="CustomEvaluator",
        ...                     test_set_path="/tmp/golden.json")
        >>> report.to_dict()["aggregate_metrics"]
        {'hit_rate': 0.5}
    """

    query_results: list[QueryResult]
    aggregate_metrics: dict[str, float]
    total_elapsed_ms: float
    evaluator_name: str
    test_set_path: str

    def to_dict(self) -> dict[str, Any]:
        """序列化为可直接 ``json.dumps`` 的 dict（分值统一 round 4）。

        Args:
            无。

        Returns:
            ``query_results`` / ``aggregate_metrics`` / ``total_elapsed_ms`` /
            ``evaluator_name`` / ``test_set_path`` 五个键。

        Raises:
            无。

        Note:
            Dashboard 的 ``_save_to_history`` 会直接把这个 dict 追加到 JSONL，
            因此这里不允许出现 dataclass / Path / numpy 等不可序列化对象。
        """
        # Step 1: 先对聚合指标做 round 4，保证报告主视图与明细精度一致。
        aggregate = {
            name: round(float(value), 4) for name, value in self.aggregate_metrics.items()
        }
        # Step 2: 明细逐条调用各自的 to_dict（内部已处理 round）。
        return {
            "query_results": [result.to_dict() for result in self.query_results],
            "aggregate_metrics": aggregate,
            "total_elapsed_ms": round(float(self.total_elapsed_ms), 2),
            "evaluator_name": self.evaluator_name,
            "test_set_path": self.test_set_path,
        }


def load_test_set(path: str | Path) -> list[GoldenTestCase]:
    """加载 golden test set。

    Args:
        path: JSON 文件路径；相对路径经 :func:`resolve_path` 锚定仓库根。

    Returns:
        GoldenTestCase 列表；文件内 ``test_cases`` 为空时返回 ``[]``。

    Raises:
        FileNotFoundError: 文件不存在时。
        ValueError: JSON 语法错误、根节点不是 object、缺 ``test_cases`` 键、
            ``test_cases`` 不是列表，或某条用例不是 object 时。

    Note:
        格式契约（规格 12.1/15.2）::

            {"test_cases": [{"query": "...", "expected_chunk_ids": [...],
                             "expected_sources": [...], "reference_answer": "..."}]}

        缺 ``test_cases`` 是**硬错误**，不能当成空集：否则配置路径写错时会静默跑 0 条。
    """
    # Step 1: 解析路径并检查存在性（错误信息带绝对路径，便于用户改配置）。
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Golden test set not found: {resolved}")

    # Step 2: 读 JSON；编码固定 utf-8，避免 Windows 默认 GBK 把中文 query 读坏。
    try:
        raw_text = resolved.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in golden test set '{resolved}': {exc}") from exc

    # Step 3: 根节点必须是 object，且必须显式提供 test_cases。
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Golden test set root must be a JSON object, got {type(payload).__name__}"
        )
    if "test_cases" not in payload:
        raise ValueError(
            f"Golden test set '{resolved}' must contain a 'test_cases' key."
        )
    raw_cases = payload["test_cases"]
    if not isinstance(raw_cases, list):
        raise ValueError(
            f"'test_cases' must be a list in '{resolved}', got {type(raw_cases).__name__}"
        )

    # Step 4: 逐条构造；带上 index 的错误信息能直接定位是哪条用例写坏了。
    cases: list[GoldenTestCase] = []
    for index, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, Mapping):
            raise ValueError(
                f"test_cases[{index}] must be an object in '{resolved}', "
                f"got {type(raw_case).__name__}"
            )
        cases.append(GoldenTestCase.from_dict(raw_case))
    return cases


class EvalRunner:
    """评估编排器：把检索、答案构造、打分、聚合串成一次 ``run``。

    职责：
        - 加载 golden test set；
        - 逐 query 执行检索（可选精排）；
        - 按三级回退构造回答（override → generator → 前 5 chunk 拼接）；
        - 调用注入的 ``BaseEvaluator`` 打分；
        - 汇总成 :class:`EvalReport`。

    设计原则：
        - **零硬依赖**：hybrid_search / reranker / evaluator 都可为 None，缺失时降级并
          warning，让 CLI 的 ``--no-search`` 与单元测试能只测评估器本身。
        - **可解释**：每个失败点都有带 query 下标的 warning，日志能定位到具体用例。
        - **确定性**：不排序、不去重检索结果；聚合顺序跟随测试集与指标插入顺序。

    Attributes:
        settings: 项目配置（当前仅保存，供未来扩展评估参数）。
        hybrid_search: 检索器；None 表示跳过检索（chunks 为空）。
        evaluator: 评估器；None 时 ``run`` 抛 ValueError。
        answer_generator: 可选回答生成 callable，签名兼容 ``(query, chunks)`` 或 ``(query,)``。
        reranker: 可选精排器；存在时先取 ``top_k * 2`` 候选。
        _answer_overrides: 下标（0-based）→ 人工回答。
        _answer_overrides_by_query: query 文本 → 人工回答（补充按键方式）。

    Example:
        >>> runner = EvalRunner(settings, evaluator=CustomEvaluator())  # doctest: +SKIP
        >>> report = runner.run("tests/fixtures/golden_test_set.json", top_k=5)
        >>> report.aggregate_metrics  # doctest: +SKIP
        {'hit_rate': 0.8, 'mrr': 0.6}

    Note:
        本类**不做**超时控制与并发：评估是离线批处理，串行更利于 trace 阅读与 API 限流；
        需要并行应在 CLI 层用多进程，而不是把并发塞进编排器。
    """

    def __init__(
        self,
        settings: Any,
        hybrid_search: Any = None,
        evaluator: Any = None,
        answer_generator: Callable[..., Any] | None = None,
        answer_overrides: Mapping[int, str] | None = None,
        reranker: Any = None,
    ) -> None:
        """注入评估所需的全部组件。

        Args:
            settings: 项目 ``Settings``；允许 None（评估器自身可能不依赖配置）。
            hybrid_search: ``HybridSearch`` 实例或任何暴露 ``search(...)`` 的对象。
            evaluator: ``BaseEvaluator`` 实现；``run`` 时缺失会 ValueError。
            answer_generator: 可选回答生成 callable；返回非字符串时用 ``str()`` 兜底。
            answer_overrides: 0-based 用例下标 → 人工回答；键也接受数字字符串或 query
                文本（Dashboard 的逐用例文本框会按顺序传整数下标）。
            reranker: ``CoreReranker`` 实例；存在时启用"双倍候选 + 精排"路径。

        Returns:
            无（构造函数）。

        Raises:
            无。组件缺失延迟到 ``run`` 时以明确错误暴露。

        Note:
            这里不校验 evaluator 是否实现 ``evaluate``：鸭子类型让测试可以用极简
            fake 对象，只要 ``run`` 时方法存在即可。

            兼容性补丁：规格 11.8 的评估面板按 ``EvalRunner(settings, hybrid_search,
            evaluator, answer_overrides, reranker)`` 传 5 个位置参数（省略
            ``answer_generator``），与 12.1 的完整签名存在歧义。若第 4 个参数不是
            callable 而是 mapping，本构造器会把它识别为 ``answer_overrides`` 并把第 5 个
            参数顺延为 ``reranker``，两种调用形式都能正确工作。
        """
        # Step 0: 兼容"跳过 answer_generator 的 5 位置参数"调用形式（评估面板旧写法）。
        if answer_generator is not None and not callable(answer_generator):
            if isinstance(answer_generator, Mapping):
                logger.debug(
                    "Detected answer_overrides passed in the answer_generator position; "
                    "shifting arguments for backward compatibility."
                )
                # 第 5 个位置参数此时绑定到了 answer_overrides，它其实是 reranker。
                if reranker is None and answer_overrides is not None:
                    reranker = answer_overrides
                answer_overrides = answer_generator
                answer_generator = None
            else:
                raise ValueError(
                    "answer_generator must be callable; got "
                    f"{type(answer_generator).__name__}. Pass answer overrides via the "
                    "`answer_overrides` argument instead."
                )

        # Step 0b: 若第 5 个位置参数绑定到了 answer_overrides 而它显然不是 mapping，
        # 说明调用方省略了 answer_overrides，只传了 reranker；顺延回去。
        if (
            reranker is None
            and answer_overrides is not None
            and not isinstance(answer_overrides, Mapping)
        ):
            reranker = answer_overrides
            answer_overrides = None

        # Step 1: 保存配置与注入组件（不做任何 I/O，构造器保持廉价）。
        self.settings: Any = settings
        self.hybrid_search: Any = hybrid_search
        self.evaluator: Any = evaluator
        self.answer_generator: Callable[..., Any] | None = answer_generator
        self.reranker: Any = reranker

        # Step 2: 归一人工回答覆盖表：整数下标、数字字符串与 query 文本三路都支持。
        self._answer_overrides: dict[int, str] = {}
        self._answer_overrides_by_query: dict[str, str] = {}
        for raw_key, raw_value in (answer_overrides or {}).items():
            if raw_value is None:
                continue
            # 空白回答等价于"没有填写"：面板未填的用例应继续走生成器/片段兜底。
            answer = str(raw_value).strip()
            if not answer:
                continue
            if isinstance(raw_key, int):
                self._answer_overrides[raw_key] = answer
            elif isinstance(raw_key, str) and raw_key.strip().lstrip("-").isdigit():
                self._answer_overrides[int(raw_key.strip())] = answer
            else:
                self._answer_overrides_by_query[str(raw_key)] = answer

    def run(
        self,
        test_set_path: str | Path,
        top_k: int = 10,
        collection: str | None = None,
    ) -> EvalReport:
        """执行一轮完整评估。

        Args:
            test_set_path: golden test set 路径（相对路径锚定仓库根）。
            top_k: 每条 query 最终保留的 chunk 数；必须为正整数。
            collection: 可选 collection 限定；传给检索器（或转成 filters）。

        Returns:
            :class:`EvalReport`，含逐 query 明细与跨 query 聚合指标。

        Raises:
            ValueError: evaluator 未注入、``top_k`` 非正、测试集为空时。
            FileNotFoundError: 测试集文件不存在时（来自 :func:`load_test_set`）。

        Note:
            空测试集是硬错误：跑出"0 条 query、0 指标"的报告会被误读为"系统正常"。
        """
        # Step 1: 前置校验——没有评估器就没有评估，必须在读文件之前失败。
        if self.evaluator is None:
            raise ValueError(
                "EvalRunner requires an evaluator. Pass one to the constructor or create it "
                "via EvaluatorFactory.create(settings)."
            )
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")

        # Step 2: 加载测试集；空集直接拒绝（见 docstring Note）。
        resolved_path = resolve_path(test_set_path)
        cases = load_test_set(resolved_path)
        if not cases:
            raise ValueError(
                f"Golden test set is empty: {resolved_path}. "
                "Add at least one case under 'test_cases'."
            )

        # Step 3: 逐条评估；单条失败已在 _evaluate_single 内降级为 warning。
        started = time.perf_counter()
        query_results = [
            self._evaluate_single(case, index, top_k, collection)
            for index, case in enumerate(cases)
        ]
        total_elapsed_ms = (time.perf_counter() - started) * 1000.0

        # Step 4: 跨 query 聚合（逐指标平均），组装不可变报告。
        aggregate_metrics = self._aggregate_metrics(query_results)
        report = EvalReport(
            query_results=query_results,
            aggregate_metrics=aggregate_metrics,
            total_elapsed_ms=total_elapsed_ms,
            evaluator_name=self._resolve_evaluator_name(),
            test_set_path=str(resolved_path),
        )
        logger.info(
            "Evaluation finished: evaluator=%s queries=%d metrics=%s elapsed=%.2fms",
            report.evaluator_name,
            len(query_results),
            sorted(aggregate_metrics),
            total_elapsed_ms,
        )
        return report

    def _evaluate_single(
        self,
        case: GoldenTestCase,
        index: int,
        top_k: int,
        collection: str | None,
    ) -> QueryResult:
        """评估单条 golden case（检索 → 答案 → 打分）。

        Args:
            case: golden 用例。
            index: 在测试集中的 0-based 下标（用于 answer_overrides 与日志定位）。
            top_k: 最终保留的 chunk 数。
            collection: 可选 collection 限定。

        Returns:
            该用例的 :class:`QueryResult`；评估失败时 ``metrics`` 为空 dict。

        Raises:
            无。所有可预期失败都降级为 warning（规格 12.1：评估单点失败仅 warning）。

        Note:
            即使检索结果为空也仍然调用 evaluator：一方面让 ``ground_truth`` 与
            ``generated_answer`` 的构造逻辑始终被执行（便于测试断言），另一方面由评估器
            自己的输入校验决定"空 chunk 是错误还是 0 分"，编排层不替它做决定。
        """
        started = time.perf_counter()

        # Step 1: 检索（可选精排），失败降级为空列表。
        retrieved_chunks: list[Any] = []
        if not case.query.strip():
            logger.warning("Golden case #%d has an empty query; skipping retrieval.", index)
        else:
            try:
                retrieved_chunks = self._retrieve(case.query, top_k, collection)
            except Exception as exc:  # noqa: BLE001 - 单点检索失败不应中断整轮评估
                logger.warning(
                    "Retrieval failed for golden case #%d (%r): %s",
                    index,
                    case.query,
                    exc,
                )

        # Step 2: 按三级回退构造回答。
        generated_answer = self._build_answer(case, index, retrieved_chunks)

        # Step 3: 调用评估器；ground_truth 固定为 {"ids": [...]}（CustomEvaluator 契约）。
        metrics: dict[str, float] = {}
        try:
            raw_metrics = self.evaluator.evaluate(
                case.query,
                retrieved_chunks,
                generated_answer,
                {"ids": list(case.expected_chunk_ids)},
            )
            metrics = self._normalize_metrics(raw_metrics)
        except Exception as exc:  # noqa: BLE001 - 评估失败按规格降级为 warning
            logger.warning(
                "Evaluation failed for golden case #%d (%r): %s",
                index,
                case.query,
                exc,
            )

        # Step 4: 抽取检索 ID 并记录端到端耗时。
        retrieved_chunk_ids = [
            chunk_id
            for chunk_id in (self._get_chunk_id(chunk) for chunk in retrieved_chunks)
            if chunk_id
        ]
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return QueryResult(
            query=case.query,
            retrieved_chunk_ids=retrieved_chunk_ids,
            generated_answer=generated_answer,
            metrics=metrics,
            elapsed_ms=elapsed_ms,
        )

    def _retrieve(
        self,
        query: str,
        top_k: int,
        collection: str | None,
    ) -> list[Any]:
        """执行检索并在存在 reranker 时做"双倍候选 → 精排"。

        Args:
            query: 用户查询。
            top_k: 最终保留条数。
            collection: 可选 collection 限定。

        Returns:
            最终结果列表（最多 ``top_k`` 条）；没有检索器时返回 ``[]``。

        Raises:
            Exception: 检索器自身抛出的异常（由 :meth:`_evaluate_single` 捕获降级）。

        Note:
            ``top_k * 2`` 只用于"有精排"的场景：精排需要比最终条数更宽的候选池才能
            体现收益；没有精排时多取只会让评估口径偏离线上。
        """
        # Step 1: 无检索器 → 明确 warning 后返回空（支持 --no-search / 单元测试）。
        if self.hybrid_search is None:
            logger.warning(
                "No hybrid_search configured; retrieval skipped for query %r.", query
            )
            return []

        # Step 2: 有精排时扩大候选池，给重排器留出调整空间。
        candidate_k = top_k * 2 if self.reranker is not None else top_k
        raw_results = self._search(query, candidate_k, collection)
        results = self._normalize_search_results(raw_results)

        # Step 3: 可选精排；精排自身失败时保留原始候选并截断（不让评估整体失败）。
        if self.reranker is not None and results:
            results = self._rerank(query, results, top_k)

        # Step 4: 最终截断，保证返回条数与 top_k 契约一致。
        return results[:top_k]

    def _search(self, query: str, top_k: int, collection: str | None) -> Any:
        """调用 ``HybridSearch.search``，兼容 collection 关键字与 filters 两种签名。

        Args:
            query: 用户查询。
            top_k: 请求的候选条数。
            collection: 可选 collection 限定；None 表示不限定。

        Returns:
            检索器原始返回值（list 或 ``HybridSearchResult``）。

        Raises:
            Exception: 检索器内部异常（由上层捕获降级）。

        Note:
            规格 7.6 的 ``search`` 没有 ``collection`` 参数（collection 走 filters），
            但部分调用方/未来版本会直接暴露 ``collection`` 关键字。这里先反射签名，
            再按支持的形态传参，避免调用点被迫感知版本差异。
        """
        # Step 1: 取 search 方法；不可调用时按"没有检索器"处理。
        search_method = getattr(self.hybrid_search, "search", None)
        if not callable(search_method):
            logger.warning(
                "hybrid_search has no callable search(); retrieval skipped for %r.", query
            )
            return []

        # Step 2: 组装基础关键字参数（return_details=False 拿到纯结果列表）。
        kwargs: dict[str, Any] = {"top_k": top_k, "return_details": False}
        if collection:
            if self._supports_collection_keyword(search_method):
                kwargs["collection"] = collection
            else:
                # HybridSearch 的 collection 过滤走 filters={"collection": ...}。
                kwargs["filters"] = {"collection": collection}

        # Step 3: 首次调用；若签名判断失误导致 TypeError，则用另一种形态重试一次。
        try:
            return search_method(query, **kwargs)
        except TypeError as exc:
            if not collection:
                raise
            logger.debug(
                "search() rejected collection/filters keyword (%s); retrying with the "
                "alternative form.",
                exc,
            )
            retry_kwargs: dict[str, Any] = {
                "top_k": top_k,
                "return_details": False,
            }
            if "collection" in kwargs:
                retry_kwargs["filters"] = {"collection": collection}
            else:
                retry_kwargs["collection"] = collection
            return search_method(query, **retry_kwargs)

    @staticmethod
    def _supports_collection_keyword(search_method: Callable[..., Any]) -> bool:
        """判断 ``search`` 是否接受 ``collection`` 关键字参数。

        Args:
            search_method: 绑定后的 search 方法（或 MagicMock）。

        Returns:
            True 表示可直接传 ``collection=``；False 表示应改用 ``filters=``。

        Raises:
            无。无法反射签名时保守返回 False（走 filters 路径，与规格 7.6 对齐）。

        Note:
            ``**kwargs`` 也算支持：MagicMock 的签名就是 ``(*args, **kwargs)``，测试里
            常靠它记录调用参数。
        """
        # Step 1: 反射签名；C 扩展 / 内置函数可能拿不到，按不支持处理。
        try:
            signature = inspect.signature(search_method)
        except (TypeError, ValueError):
            return False
        # Step 2: 显式参数或 **kwargs 任一即可。
        for parameter in signature.parameters.values():
            if parameter.name == "collection":
                return True
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                return True
        return False

    @staticmethod
    def _normalize_search_results(raw_results: Any) -> list[Any]:
        """把检索器返回值统一成结果列表（兼容 HybridSearchResult）。

        Args:
            raw_results: ``list`` / ``HybridSearchResult`` / dict / 其它可迭代对象。

        Returns:
            结果对象列表；无法识别时返回 ``[]``。

        Raises:
            无。所有异常路径都按空列表处理，由上层 warning。

        Note:
            ``HybridSearchResult`` 是 dataclass（规格 7.6），其 ``.results`` 才是最终结果；
            这里不消费 dense/sparse 明细——评估只看最终口径。
        """
        # Step 1: None 与裸字符串都不是有效结果集。
        if raw_results is None or isinstance(raw_results, str):
            return []
        # Step 2: 列表/元组直接转 list（不修改调用方对象）。
        if isinstance(raw_results, (list, tuple)):
            return list(raw_results)
        # Step 3: dict 形态：优先取 results 键，否则视作单条 chunk。
        if isinstance(raw_results, Mapping):
            nested = raw_results.get("results")
            if nested is not None:
                return EvalRunner._normalize_search_results(nested)
            return [raw_results] if raw_results.get("text") else []
        # Step 4: 对象形态：HybridSearchResult.results。
        nested_attr = getattr(raw_results, "results", None)
        if nested_attr is not None:
            return EvalRunner._normalize_search_results(nested_attr)
        # Step 5: 其它可迭代对象（生成器等）尽力转 list。
        try:
            return list(raw_results)
        except TypeError:
            logger.warning(
                "Unrecognized search result type %s; treating as empty.",
                type(raw_results).__name__,
            )
            return []

    def _rerank(self, query: str, results: list[Any], top_k: int) -> list[Any]:
        """对候选结果做精排；失败时保留原序并截断。

        Args:
            query: 用户查询。
            results: 候选结果列表。
            top_k: 精排后保留条数。

        Returns:
            精排后的结果列表（最多 ``top_k`` 条）。

        Raises:
            无。精排失败降级为 warning + 原始顺序（评估不应因精排挂掉而丢数据）。

        Note:
            ``CoreReranker.rerank`` 返回 ``RerankResult``（含 ``results`` 与
            ``used_fallback``）；本方法兼容直接返回 list 的实现，便于测试注入 fake。
        """
        # Step 1: 调用精排器（位置参数与规格 7.7 的签名一致）。
        try:
            rerank_result = self.reranker.rerank(query, results, top_k=top_k)
        except Exception as exc:  # noqa: BLE001 - 精排失败必须降级
            logger.warning("Rerank failed for query %r; using unranked candidates: %s", query, exc)
            return results[:top_k]

        # Step 2: 解包 RerankResult 或裸列表。
        if isinstance(rerank_result, (list, tuple)):
            reranked = list(rerank_result)
        else:
            nested = getattr(rerank_result, "results", None)
            reranked = list(nested) if nested is not None else []

        # Step 3: 精排器走了 fallback 时记录日志（结果仍可用，只是没真重排）。
        if getattr(rerank_result, "used_fallback", False):
            logger.warning(
                "Reranker fell back for query %r (reason=%s); using its fallback order.",
                query,
                getattr(rerank_result, "fallback_reason", None),
            )

        # Step 4: 精排返回空（异常实现）时保留原候选，避免把评估数据丢光。
        if not reranked:
            logger.warning("Reranker returned no results for query %r; keeping candidates.", query)
            return results[:top_k]
        return reranked[:top_k]

    def _build_answer(
        self,
        case: GoldenTestCase,
        index: int,
        retrieved_chunks: list[Any],
    ) -> str:
        """按三级回退构造回答：人工覆盖 → 生成器 → 前 5 chunk 拼接。

        Args:
            case: golden 用例。
            index: 0-based 下标（用于 answer_overrides）。
            retrieved_chunks: 检索结果列表。

        Returns:
            用于评估的回答字符串；三者都不可用时返回空串（RAGAS 会因此明确报错）。

        Raises:
            无。生成器异常降级为 warning + 下一级回退。

        Note:
            优先级由规格 12.1 固定：面板里人工填写的答案必须压过自动生成，否则
            "我明明填了答案，为什么分数还在变"会成为最常见的困惑。
        """
        # Step 1: 第一优先级——按 0-based 下标覆盖（Dashboard 的逐用例输入）。
        if index in self._answer_overrides:
            return self._answer_overrides[index]

        # Step 2: 第二优先级——按 query 文本覆盖（脚本/测试的便捷写法）。
        if case.query in self._answer_overrides_by_query:
            return self._answer_overrides_by_query[case.query]

        # Step 3: 第三优先级——调用注入的生成器；失败则 warning 后走兜底。
        if self.answer_generator is not None:
            try:
                generated = self._invoke_answer_generator(case.query, retrieved_chunks)
            except Exception as exc:  # noqa: BLE001 - 生成失败必须降级
                logger.warning(
                    "answer_generator failed for golden case #%d (%r): %s",
                    index,
                    case.query,
                    exc,
                )
            else:
                if generated is not None:
                    return str(generated)

        # Step 4: 最后兜底——拼接前 5 个 chunk 的文本（规格 12.1 的兜底语义）。
        texts = [
            text
            for text in (self._get_chunk_text(chunk) for chunk in retrieved_chunks[:_MAX_FALLBACK_CHUNKS])
            if text
        ]
        if not texts:
            logger.warning(
                "No answer available for golden case #%d (%r): no override, no generator "
                "output, and no chunk text.",
                index,
                case.query,
            )
            return ""
        return "\n\n".join(texts)

    def _invoke_answer_generator(self, query: str, retrieved_chunks: list[Any]) -> Any:
        """按 callable 的真实签名调用回答生成器。

        Args:
            query: 用户查询。
            retrieved_chunks: 检索结果列表。

        Returns:
            生成器返回值（任意类型，由调用方转 str）。

        Raises:
            TypeError: 生成器签名既不接受 ``(query, chunks)`` 也不接受 ``(query,)`` /
                ``(case,)`` 时（由上层捕获降级）。

        Note:
            用 ``inspect.signature().bind`` 探测而不是 try/except TypeError：生成器内部
            本身也可能抛 TypeError，盲目重试会把真实错误吞掉并重复调用模型。
        """
        # Step 1: 拿签名；拿不到时按最常见的 (query, chunks) 直接调用。
        generator = self.answer_generator
        if generator is None:  # 防御式：调用方已判空，这里仅保证类型收窄
            return None
        try:
            signature = inspect.signature(generator)
        except (TypeError, ValueError):
            return generator(query, retrieved_chunks)

        # Step 2: 按优先级尝试三种常见签名，取第一个能 bind 成功的。
        candidate_args: tuple[tuple[Any, ...], ...] = (
            (query, retrieved_chunks),
            (query,),
            (GoldenTestCase(query=query),),
        )
        for args in candidate_args:
            try:
                signature.bind(*args)
            except TypeError:
                continue
            return generator(*args)

        # Step 3: 没有一种能匹配——抛 TypeError 让上层 warning 并回退到 chunk 拼接。
        raise TypeError(
            "answer_generator must accept (query, chunks), (query,), or (GoldenTestCase,); "
            f"got signature {signature}"
        )

    @staticmethod
    def _normalize_metrics(raw_metrics: Any) -> dict[str, float]:
        """把评估器返回值归一成 ``str -> float`` 字典。

        Args:
            raw_metrics: 评估器返回值，期望是 mapping。

        Returns:
            指标字典；非 mapping 返回 ``{}``，非数值指标被跳过并 warning。

        Raises:
            无。单个坏指标不应让整条 query 的其它指标一起丢。

        Note:
            指标名必须是非空字符串：Dashboard 会把键名直接当列名，空键会破坏表格。
        """
        # Step 1: 非 mapping 直接视为该 query 无指标。
        if not isinstance(raw_metrics, Mapping):
            logger.warning(
                "Evaluator returned %s instead of a mapping; metrics ignored.",
                type(raw_metrics).__name__,
            )
            return {}

        # Step 2: 逐项转 float；坏值跳过并记录，不污染其它指标。
        normalized: dict[str, float] = {}
        for name, value in raw_metrics.items():
            if not isinstance(name, str) or not name.strip():
                logger.warning("Ignoring metric with invalid name: %r", name)
                continue
            try:
                normalized[name] = float(value)
            except (TypeError, ValueError):
                logger.warning("Ignoring non-numeric metric %r=%r", name, value)
        return normalized

    @staticmethod
    def _get_chunk_id(chunk: Any) -> str:
        """从多形态 chunk 中提取 chunk ID。

        Args:
            chunk: str / Mapping / 带 ``chunk_id`` 或 ``id`` 属性的对象。

        Returns:
            ID 字符串；无法识别时返回空串（调用方会过滤掉）。

        Raises:
            无。所有属性访问异常都按"无 ID"处理。

        Note:
            字段探测顺序与 CustomEvaluator 的 ``_ID_FIELDS`` 一致：
            ``id -> chunk_id -> document_id -> doc_id``。RetrievalResult 用 ``chunk_id``，
            Chroma 回查的 dict 常用 ``id``。
        """
        # Step 1: 裸字符串直接当 ID。
        if isinstance(chunk, str):
            return chunk.strip()
        # Step 2: dict 形态按字段顺序探测。
        if isinstance(chunk, Mapping):
            for field_name in _CHUNK_ID_FIELDS:
                value = chunk.get(field_name)
                # 字符串与整数 ID 都接受（Chroma 的 ID 约定是 str，测试里常见 int）。
                if isinstance(value, (str, int)) and not isinstance(value, bool):
                    text = str(value).strip()
                    if text:
                        return text
            return ""
        # Step 3: 对象形态按属性顺序探测。
        for field_name in _CHUNK_ID_FIELDS:
            try:
                value = getattr(chunk, field_name, None)
            except (AttributeError, TypeError):
                continue
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                text = str(value).strip()
                if text:
                    return text
        return ""

    @staticmethod
    def _get_chunk_text(chunk: Any) -> str:
        """从多形态 chunk 中提取文本。

        Args:
            chunk: str / Mapping / 带 ``text`` 属性的对象。

        Returns:
            文本字符串；无法识别时返回空串。

        Raises:
            无。
        """
        # Step 1: 裸字符串本身就是文本。
        if isinstance(chunk, str):
            return chunk.strip()
        # Step 2: dict 形态按 text -> content -> page_content 探测。
        if isinstance(chunk, Mapping):
            for field_name in _CHUNK_TEXT_FIELDS:
                value = chunk.get(field_name)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            return ""
        # Step 3: 对象形态（RetrievalResult / LangChain Document）。
        for field_name in _CHUNK_TEXT_FIELDS:
            try:
                value = getattr(chunk, field_name, None)
            except (AttributeError, TypeError):
                continue
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    @staticmethod
    def _aggregate_metrics(query_results: Sequence[QueryResult]) -> dict[str, float]:
        """跨 query 对每个指标求算术平均。

        Args:
            query_results: 每条 query 的结果列表。

        Returns:
            指标名 → 平均分；没有任何指标时返回 ``{}``。

        Raises:
            无。某指标只在部分 query 上出现时按"出现的次数"取平均。

        Note:
            不做 round：round 只发生在 ``EvalReport.to_dict`` 的序列化边界。这样聚合值
            在下游做二次计算（如与阈值比较）时不会被过早截断。
        """
        # Step 1: 收集每个指标的全部有效分值。
        buckets: dict[str, list[float]] = {}
        for query_result in query_results:
            for metric_name, value in query_result.metrics.items():
                buckets.setdefault(metric_name, []).append(float(value))

        # Step 2: 逐指标求平均；空桶不会出现（setdefault 只在该指标有值时创建）。
        return {
            metric_name: sum(values) / len(values)
            for metric_name, values in buckets.items()
            if values
        }

    def _resolve_evaluator_name(self) -> str:
        """解析报告里的评估器名称。

        Args:
            无（读取 ``self.evaluator``）。

        Returns:
            评估器类名；若评估器显式提供字符串 ``name`` / ``evaluator_name`` 则优先使用。

        Raises:
            无。
        """
        # Step 1: 优先使用评估器自己声明的可读名称（可以是 property）。
        for attribute in ("evaluator_name", "name"):
            value = getattr(self.evaluator, attribute, None)
            if isinstance(value, str) and value.strip():
                return value.strip()
        # Step 2: 回退到类名（CustomEvaluator / RagasEvaluator / CompositeEvaluator）。
        return type(self.evaluator).__name__
