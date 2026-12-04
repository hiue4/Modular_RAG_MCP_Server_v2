"""Ragas 评估器：把 RAGAS 0.4+ 的 reference-free 指标接进项目评估契约。

为什么存在这个模块
------------------
``EvalRunner`` 只认识 ``BaseEvaluator.evaluate(...) -> Dict[str, float]`` 这一件事，而 RAGAS
的公开接口是"指标对象 + 逐指标打分"。本模块是两者之间的**唯一适配层**：它负责
① 解析指标配置，② 组装 RAGAS 需要的 LLM/Embedding 包装，③ 把三个 reference-free 指标
（faithfulness / answer_relevancy / context_precision）折算成普通浮点字典。

它在流水线中的位置
------------------
    EvalRunner ──> RagasEvaluator.evaluate(query, chunks, answer)
                      └─> ragas.metrics.collections.{Faithfulness, AnswerRelevancy,
                                                     ContextPrecisionWithoutReference}
                          └─> OpenAI 兼容 LLM / Embedding（DeepSeek、OpenAI、Azure、Ollama）

设计原则：
- **惰性重依赖**：模块本身不 import ragas；直到构造 ``RagasEvaluator`` 才触发导入，
  这样 Dashboard/CLI 其它路径完全不背 ragas 的启动成本。
- **版本适配**：只使用 Ragas 0.4+ 的 **collections API**（逐指标 ``.score()``）。旧版
  基于 ``datasets.Dataset`` 的 ``ragas.evaluate()`` 管道已在本项目弃用——它在 0.4 里被
  标为 legacy，且需要构造 Dataset、行为随版本漂移。
- **配置驱动**：LLM/Embedding 的 provider、model、base_url、api_key 全部来自
  ``settings.llm`` / ``settings.embedding``，不硬编码任何厂商。
- **失败可行动**：导入失败给出 ``_ragas_compat.ragas_import_error_message`` 的多行诊断；
  缺 key 给出 env 变量名与 ``.env`` 指引；指标名拼错给出支持列表。

注意事项：
- RAGAS 的 LLM-as-Judge **必须有 Answer**。Dashboard 的查询日志只有 Query+Context，
  因此 ``evaluate`` 在 ``generated_answer`` 缺失时直接 ``ValueError``，绝不用空串糊弄
  模型（那会得到无意义的 0 分，且浪费一次 API 调用）。
- ``score()`` 内部用 ``asyncio.run``；若调用方本身在事件循环里（如某些 async 框架），
  它会抛 RuntimeError。本模块检测这一情况后把 ``ascore()`` 放到独立线程的事件循环执行，
  保证 Streamlit / CLI / 异步脚本都能用。
- 指标的 ``MetricResult.value`` 可能是 ``None``（RAGAS 对"无法判断"的语义），统一记 0.0，
  因为项目的指标契约是 ``Dict[str, float]``，不允许 None 泄漏到聚合与 UI。
"""

from __future__ import annotations

import asyncio
import importlib
import math
import os
import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from src.observability.logger import get_logger

from ._ragas_compat import ensure_ragas_importable, ragas_import_error_message

# OpenAI SDK 的异步客户端类：模块级导入便于测试 monkeypatch 与依赖探测。
# 它是 ragas 的传递依赖（ragas 0.4 的 modern wrapper 必须持有 client 实例），但这里仍
# 保留 ImportError 兜底，保证"只 import 评估模块、尚未装 openai"时也能给出可操作错误。
try:  # pragma: no cover - openai 正常随 ragas 一起安装
    from openai import AsyncAzureOpenAI, AsyncOpenAI
except ImportError:  # pragma: no cover
    AsyncAzureOpenAI = None  # type: ignore[assignment,misc]
    AsyncOpenAI = None  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# 依赖兜底：BaseEvaluator 由另一个模块（src/libs/evaluator/base_evaluator.py）提供。
#
# 评估体系与 libs 评估器是两条并行开发线。为了让本模块在 base_evaluator 尚未落地时
# 也能被 import（并让 EvaluatorFactory 的懒导入不因缺文件而炸掉），这里提供一个行为
# 完全对齐 12.1/8.7 契约的最小 ABC 兜底。真实模块一旦存在，下面的 try 分支优先命中，
# 兜底类不会被使用，因此不会影响最终的 isinstance 断言。
# ---------------------------------------------------------------------------
try:  # pragma: no cover - 正常仓库状态下永远是真实基类
    from src.libs.evaluator.base_evaluator import BaseEvaluator
except ModuleNotFoundError as _BASE_IMPORT_ERROR:  # pragma: no cover - 并行开发期兜底
    # 只吞"基类文件还没写"的情况；基类内部依赖缺失必须原样抛出，避免掩盖真问题。
    if _BASE_IMPORT_ERROR.name not in {
        "src.libs.evaluator.base_evaluator",
        "src.libs.evaluator",
    }:
        raise

    class BaseEvaluator(ABC):  # type: ignore[no-redef]
        """评估器抽象基类的最小兜底实现（仅并行开发期使用）。

        职责：
            定义 ``evaluate`` 契约与两个共享输入校验方法，让 RagasEvaluator 在真实基类
            落地前后都能正常 import 与运行。

        设计原则：
            - 与规格 8.7 的契约逐字对齐：``evaluate`` 返回 ``Dict[str, float]``，共享
              两个输入校验方法；这样上层 EvalRunner 无需感知当前是真实基类还是兜底类。
            - 零第三方依赖：避免兜底类本身再引入依赖。

        Attributes:
            无实例属性；评估器状态由真实子类自行持有。

        Example:
            >>> class Dummy(BaseEvaluator):
            ...     def evaluate(self, query, retrieved_chunks, **kwargs):
            ...         return {"hit_rate": 1.0}
        """

        def validate_query(self, query: str) -> None:
            """校验 query 非空。

            Args:
                query: 用户查询字符串。

            Returns:
                无。

            Raises:
                ValueError: query 不是字符串或全为空白时。
            """
            # 空查询会让所有检索/评估失去意义，必须尽早拦住。
            if not isinstance(query, str) or not query.strip():
                raise ValueError("query must be a non-empty string")

        def validate_retrieved_chunks(self, retrieved_chunks: Sequence[Any]) -> None:
            """校验检索结果列表非空。

            Args:
                retrieved_chunks: 检索到的 chunk 序列。

            Returns:
                无。

            Raises:
                ValueError: 列表为空时（没有 Context 的 RAGAS 指标无法计算）。
            """
            # 没有 Context 时 RAGAS 的 faithfulness/context_precision 必然失败。
            if not retrieved_chunks:
                raise ValueError("retrieved_chunks must not be empty")

        @abstractmethod
        def evaluate(
            self,
            query: str,
            retrieved_chunks: Sequence[Any],
            generated_answer: str | None = None,
            ground_truth: Any = None,
            trace: Any = None,
            **kwargs: Any,
        ) -> dict[str, float]:
            """对单条查询计算指标（子类实现）。

            Args:
                query: 用户查询。
                retrieved_chunks: 检索结果。
                generated_answer: 生成回答。
                ground_truth: 参考答案/ID 集合。
                trace: 可选链路追踪上下文。
                **kwargs: 扩展参数。

            Returns:
                指标名 → 浮点分值的字典。

            Raises:
                NotImplementedError: 抽象方法未实现时。
            """
            raise NotImplementedError


logger = get_logger("modular-rag.evaluation.ragas")

# ---------------------------------------------------------------------------
# 指标常量
#
# 只暴露三个 reference-free 指标：它们不需要人工标注的 reference answer，适配
# "有 Query + Context + 生成 Answer 就能评"的 Dashboard 场景。需要 ground_truth 的
# context_recall / answer_correctness 故意不在此列。
# ---------------------------------------------------------------------------
SUPPORTED_METRICS: set[str] = {
    "faithfulness",
    "answer_relevancy",
    "context_precision",
}

# 默认指标顺序：集合无序，但报告列顺序必须稳定，测试与 UI 都依赖确定性。
_DEFAULT_METRIC_ORDER: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
)

# RAGAS collections API 的类名映射：指标名 -> ragas.metrics.collections 中的类名。
_METRIC_CLASS_NAMES: dict[str, str] = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "AnswerRelevancy",
    "context_precision": "ContextPrecisionWithoutReference",
}

# provider -> 可能存放 API Key 的环境变量（按优先级）。
_PROVIDER_ENV_KEYS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "azure": ("AZURE_OPENAI_API_KEY", "OPENAI_API_KEY"),
    "ollama": (),
}

# provider -> 官方 OpenAI 兼容端点。用户可在 settings.*.base_url 覆盖。
_PROVIDER_DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com",
}

# Ollama 的 OpenAI 兼容网关默认地址（本地部署，无需 API Key）。
_OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434/v1"

# RAGAS 内部推理的 max_tokens：指标生成需要多步 JSON 输出，给小了会被截断。
_RAGAS_MAX_TOKENS = 8192

# Azure OpenAI 的默认 API 版本（用户未配置时兜底）。
_DEFAULT_AZURE_API_VERSION = "2024-02-01"


def _import_ragas() -> Any:
    """导入 ragas 模块（先执行 VertexAI 兼容 shim，再校验 0.4+ collections API）。

    Args:
        无。

    Returns:
        ``ragas`` 顶层模块对象。

    Raises:
        ImportError: ragas 本体或其 collections API 无法导入时；message 由
            :func:`ragas_import_error_message` 生成，包含原始异常与修复步骤。

    Note:
        先 ``ensure_ragas_importable()`` 再 import 的顺序不能反：ragas 0.4.x 的导入图会在
        module 级别触发 ``langchain_community.chat_models.vertexai``，shim 必须提前装好。
    """
    # Step 1: 修补已知的 langchain-community VertexAI 断点（幂等，可重复调用）。
    ensure_ragas_importable()

    # Step 2: 导入 ragas 本体；失败时把原始异常翻译成可操作的多行诊断。
    try:
        ragas_module = importlib.import_module("ragas")
    except ImportError as exc:
        raise ImportError(ragas_import_error_message(exc)) from exc
    return ragas_module


def _load_metric_classes() -> dict[str, Any]:
    """从 ``ragas.metrics.collections`` 取出本模块支持的指标类。

    Args:
        无。

    Returns:
        指标名 → 指标类 的字典（只含 :data:`SUPPORTED_METRICS` 中的三项）。

    Raises:
        ImportError: collections 模块缺类时（版本不匹配），message 指向 ragas>=0.4.4。

    Note:
        用 ``importlib`` + ``getattr`` 而不是模块级 ``from ... import``，保证 ragas 只在
        真正评估时才被加载；也让"部分类缺失"能被精确报告。
    """
    # Step 1: 延迟导入 collections 子模块（此时 ragas 已由 _import_ragas 校验过）。
    collections_module = importlib.import_module("ragas.metrics.collections")

    # Step 2: 逐指标取类；任何一个缺失都说明 ragas 版本不满足契约。
    classes: dict[str, Any] = {}
    for metric_name, class_name in _METRIC_CLASS_NAMES.items():
        metric_cls = getattr(collections_module, class_name, None)
        if metric_cls is None:
            raise ImportError(
                f"ragas.metrics.collections is missing `{class_name}` required for "
                f"metric '{metric_name}'. Please upgrade ragas to >=0.4.4."
            )
        classes[metric_name] = metric_cls
    return classes


def _extract_evaluation_settings(settings: Any) -> Any:
    """从完整 Settings / 裸 EvaluationSettings / mapping 中提取评估配置段。

    Args:
        settings: 可能是完整 ``Settings``、裸 ``EvaluationSettings``、MagicMock 包装的
            Settings，或普通 mapping。

    Returns:
        评估配置对象（或 mapping）；无法识别时返回 None。

    Raises:
        无。识别失败按"没有评估配置"处理，由指标解析逻辑落回默认值。

    Note:
        ``EvaluatorFactory`` 同时兼容"完整 Settings"与"裸 EvaluationSettings"两种入参
        （规格 8.7），本函数就是这一约定的落地实现。
    """
    # 完整 Settings：优先取 .evaluation 子对象。
    if settings is None:
        return None
    # mapping 形态：若显式带 evaluation 键，先下钻一层。
    if isinstance(settings, Mapping) and "evaluation" in settings:
        return settings["evaluation"]
    evaluation = getattr(settings, "evaluation", None)
    if evaluation is not None and not isinstance(evaluation, Mapping):
        # MagicMock 的 .evaluation 默认也是 MagicMock；用 metrics/provider 真实性判定。
        if getattr(evaluation, "provider", None) is not None:
            return evaluation
    if isinstance(evaluation, Mapping):
        return evaluation
    # 裸 EvaluationSettings（或 mapping）：自身就带 provider/metrics。
    if isinstance(settings, Mapping):
        return settings
    if getattr(settings, "provider", None) is not None:
        return settings
    return None


def _read_config(config: Any, key: str) -> Any:
    """读取配置对象上的一个字段（兼容 mapping / dataclass / MagicMock）。

    Args:
        config: 配置对象。
        key: 字段名。

    Returns:
        字段的"真实值"；当对象是 MagicMock 等非配置对象时返回 None，避免把 mock 对象
        误当成字符串/数值。

    Raises:
        无。所有异常路径都返回 None。

    Note:
        MagicMock 的属性访问永远不会抛 AttributeError，因此这里用类型白名单
        （str/int/float/bool/None）而不是 hasattr 来判断"这是不是真配置值"。
    """
    if config is None:
        return None
    if isinstance(config, Mapping):
        value = config.get(key)
    else:
        try:
            value = getattr(config, key, None)
        except (AttributeError, TypeError):
            return None
    # 配置值白名单：MagicMock / 其它对象不属于配置值类型，一律视为未配置。
    # 列表/元组也要放行——`evaluation.metrics` 就是以列表形态存储的。
    if isinstance(value, (str, int, float, bool, list, tuple)) or value is None:
        return value
    return None


def _get_config_section(settings: Any, key: str) -> Any:
    """从 Settings / mapping 中取出一个子配置段（llm / embedding）。

    Args:
        settings: 完整 ``Settings``、mapping，或 MagicMock 包装的 Settings。
        key: 子段名。

    Returns:
        子配置对象；不存在时返回 None。

    Raises:
        无。属性访问异常按"不存在"处理。

    Note:
        :func:`_read_config` 只接受标量值，会刻意把 MagicMock 当成"未配置"；但
        ``settings.llm`` / ``settings.embedding`` 本身就是对象，必须用本函数单独取。
    """
    if settings is None:
        return None
    if isinstance(settings, Mapping):
        return settings.get(key)
    try:
        return getattr(settings, key, None)
    except (AttributeError, TypeError):
        return None


def _read_config_str(config: Any, key: str, default: str = "") -> str:
    """读取字符串配置字段，缺失或空白时返回默认值。

    Args:
        config: 配置对象。
        key: 字段名。
        default: 缺省值。

    Returns:
        去掉首尾空白后的字符串；缺失/非字符串/空白时返回 ``default``。

    Raises:
        无。
    """
    value = _read_config(config, key)
    # 只接受非空字符串；数字/布尔等误配置按缺失处理。
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default


def _coerce_metric_value(value: Any) -> float:
    """把 RAGAS 指标返回值归一成有限浮点数。

    Args:
        value: ``MetricResult.value`` 或裸数值；可能为 None / NaN / 字符串。

    Returns:
        有限浮点数；None、NaN、无穷大以及无法转换的值统一返回 0.0。

    Raises:
        无。本函数必须永远成功——单个指标的怪值不应让整轮评估崩掉。

    Note:
        RAGAS 用 None 表示"该指标无法判断"；项目的 ``Dict[str, float]`` 契约不接受
        None，因此在适配层落成 0.0（并在 debug 日志里保留原始值）。
    """
    if value is None:
        return 0.0
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        logger.debug("Ragas metric returned non-numeric value: %r", value)
        return 0.0
    # RAGAS 偶尔会返回 NaN（例如没有可抽取的陈述），统一记 0.0 以免污染聚合均值。
    if not math.isfinite(numeric):
        logger.debug("Ragas metric returned non-finite value: %r", value)
        return 0.0
    return numeric


class RagasEvaluator(BaseEvaluator):
    """RAGAS 0.4+ 评估器适配层。

    职责：
    - 把 ``settings.evaluation.metrics`` 中属于 RAGAS 的指标解析成指标实例；
    - 从 ``settings.llm`` / ``settings.embedding`` 组装 RAGAS 的 Instructor LLM 与
      OpenAI Embedding 包装；
    - 逐指标调用 collections API 的 ``.score()``，把结果折成 ``Dict[str, float]``。

    设计原则：
    - **惰性**：构造时才导入 ragas；LLM/Embedding 客户端在第一次 ``evaluate`` 时才创建。
    - **参考无关**：只用 faithfulness / answer_relevancy / context_precision 三个
      reference-free 指标，适配 Dashboard 的"只有日志 + 人工回答"场景。
    - **可注入**：``metrics`` 参数优先于 settings，便于测试与面板强制指定指标。

    Attributes:
        settings: 构造时传入的 Settings（或其子集），用于解析 LLM/Embedding 配置。
        metrics: 已解析的指标名列表（只读副本；顺序稳定，必为
            :data:`SUPPORTED_METRICS` 子集）。
        _ragas: 已导入的 ragas 顶层模块。
        _llm: 缓存的 RAGAS LLM 包装；首次 evaluate 时构建。
        _embeddings: 缓存的 RAGAS Embedding 包装；首次 evaluate 时构建。

    Example:
        >>> evaluator = RagasEvaluator(settings)  # doctest: +SKIP
        >>> evaluator.evaluate(
        ...     query="BM25 和稠密检索如何融合？",
        ...     retrieved_chunks=[{"text": "RRF 将多路排名按 1/(k+rank) 融合……"}],
        ...     generated_answer="RRF 按倒数排名融合多路结果。",
        ... )  # doctest: +SKIP
        {'faithfulness': 0.8, 'answer_relevancy': 0.7, 'context_precision': 0.9}

    Note:
        ``RagasEvaluator`` 不缓存打分结果。同一 query 重复评估会重复调用 LLM——这是
        刻意的：缓存属于 EvalRunner/Dashboard 层，评估器只负责"如实计算"。
    """

    def __init__(
        self,
        settings: Any = None,
        metrics: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """构造评估器：先导入 ragas，再解析指标配置。

        Args:
            settings: 完整 ``Settings``（推荐）或裸 ``EvaluationSettings``；None 表示
                使用全部支持指标，但后续 ``evaluate`` 会因缺少 LLM/Embedding 配置而报错。
            metrics: 显式指标名序列；None 表示读 ``settings.evaluation.metrics``。
            **kwargs: 预留扩展参数（当前忽略）。

        Returns:
            无（构造函数）。

        Raises:
            ImportError: ragas 或 collections API 不可用（含兼容 shim 诊断）。
            ValueError: ``metrics`` 含不支持项时。

        Note:
            指标解析规则（规格 12.2）：
            - ``metrics`` 显式传入：逐项严格校验，含不支持项立即 ValueError；
            - 从 settings 读取：**静默过滤**掉 custom 指标（hit_rate/mrr），因为
              ``evaluation.metrics`` 是给多个 backend 共用的超集；
            - 过滤后为空：回退到全部三个支持指标。
        """
        # Step 1: 调用基类构造（基类无状态，但保持多继承友好）。
        super().__init__()

        # Step 2: 先导入 ragas——构造即失败，避免把 ImportError 拖到第一次评估。
        self._ragas: Any = _import_ragas()

        # Step 3: 保存 settings 与解析后的评估配置段。
        self.settings: Any = settings
        self._evaluation = _extract_evaluation_settings(settings)

        # Step 4: 解析指标名（显式参数优先于配置）。
        self._metrics: tuple[str, ...] = self._resolve_metrics(metrics)

        # Step 5: LLM/Embedding 包装延迟到第一次 evaluate 再建，构造器保持零网络/零密钥。
        self._llm: Any | None = None
        self._embeddings: Any | None = None
        self._wrapper_lock = threading.Lock()

        logger.debug("RagasEvaluator initialized with metrics=%s", list(self._metrics))

    def _resolve_metrics(self, metrics: Sequence[str] | None) -> tuple[str, ...]:
        """把显式指标或配置指标解析成合法、去重、顺序稳定的元组。

        Args:
            metrics: 显式指标序列；None 表示从评估配置读取。

        Returns:
            指标名元组；保证非空且每项都在 :data:`SUPPORTED_METRICS` 中。

        Raises:
            ValueError: 显式 ``metrics`` 含不支持项时（附支持列表）。

        Note:
            配置来源允许混入 ``hit_rate`` / ``mrr`` 这类 custom 指标而不报错：全局
            ``evaluation.metrics`` 本来就是多 backend 共享的超集（见 config/settings.yaml）。
        """
        # Step 1: 区分"显式传入"与"读配置"——两者对不支持项的处理语义不同。
        if metrics is not None:
            # 容忍单个字符串（"faithfulness"）而不是把它按字符拆开。
            raw_items = [metrics] if isinstance(metrics, str) else list(metrics)
            requested = [str(item).strip() for item in raw_items if str(item).strip()]
            unsupported = [name for name in requested if name not in SUPPORTED_METRICS]
            if unsupported:
                raise ValueError(
                    f"Unsupported Ragas metric(s): {unsupported}. "
                    f"Supported metrics: {sorted(SUPPORTED_METRICS)}"
                )
            # 显式给了但对不上任何支持项（例如空列表）时，回退到全量指标。
            return tuple(dict.fromkeys(requested)) if requested else _DEFAULT_METRIC_ORDER

        # Step 2: 从配置读取——这里必须过滤而不是报错（超集语义）。
        configured = _read_config(self._evaluation, "metrics")
        if isinstance(configured, str):
            configured = [configured]
        if not isinstance(configured, (list, tuple)) or not configured:
            return _DEFAULT_METRIC_ORDER

        # Step 3: 保序去重，只保留 RAGAS 支持的项。
        filtered = [
            str(name).strip()
            for name in configured
            if str(name).strip() in SUPPORTED_METRICS
        ]
        if not filtered:
            return _DEFAULT_METRIC_ORDER
        return tuple(dict.fromkeys(filtered))

    @property
    def metrics(self) -> list[str]:
        """返回当前启用的指标名列表（副本）。

        Args:
            无（属性访问）。

        Returns:
            指标名列表；修改它不会影响评估器内部状态。

        Raises:
            无。

        Note:
            返回 list 而不是内部 tuple，是为了与 ``CustomEvaluator.metrics`` 的公开形态
            保持一致：调用方（Dashboard / 测试）都按"列表"消费。
        """
        # 每次返回新列表，避免外部原地修改污染评估器。
        return list(self._metrics)

    @property
    def metric_names(self) -> list[str]:
        """返回当前评估器会计算的指标名列表（供 UI/日志展示）。

        Args:
            无。

        Returns:
            指标名列表副本（修改它不会影响评估器内部状态）。

        Raises:
            无。
        """
        # 与 metrics 属性同义，保留一个语义更明确的别名供日志/UI 使用。
        return list(self._metrics)

    def evaluate(
        self,
        query: str,
        retrieved_chunks: Sequence[Any],
        generated_answer: str | None = None,
        ground_truth: Any = None,
        trace: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """对单条样本计算全部已配置的 RAGAS 指标。

        Args:
            query: 用户查询（RAGAS 的 ``user_input``）。
            retrieved_chunks: 检索结果；支持 str / dict(text|content|page_content) /
                带 ``.text`` 属性的对象三种形态（见 :meth:`_extract_texts`）。
            generated_answer: 生成回答（RAGAS 的 ``response``）。**必填**，缺失/空白
                直接 ValueError。
            ground_truth: 参考答案或 ``{"ids": [...]}``；本评估器的指标均为 reference-free，
                该参数仅为满足 BaseEvaluator 契约而保留。
            trace: 可选链路追踪上下文（当前不写入）。
            **kwargs: 扩展参数（当前忽略）。

        Returns:
            指标名 → 浮点分值的字典，键与 :attr:`metrics` 完全一致。

        Raises:
            ValueError: query/chunks 为空，或 ``generated_answer`` 缺失/空白时。
            RuntimeError: RAGAS 指标计算或 LLM/Embedding 组装失败时（附底层原因）。

        Note:
            任何一个指标失败都会抛 RuntimeError；这是刻意的"要么完整口径、要么明确失败"，
            部分指标静默缺失会让跨轮次的评估结果不可比。
        """
        # Step 1: 复用基类的输入校验（空查询/空 chunk 都在这里被拦住）。
        self.validate_query(query)
        self.validate_retrieved_chunks(retrieved_chunks)

        # Step 2: Answer 必填——RAGAS 的 LLM-as-Judge 没有 Answer 就无法计算。
        if not isinstance(generated_answer, str) or not generated_answer.strip():
            raise ValueError(
                "RagasEvaluator requires a non-empty `generated_answer`. "
                "RAGAS metrics are LLM-as-Judge and need Query + Context + Answer. "
                "For dashboard traces (which only have Query + Context), provide an answer "
                "manually or use a composite/custom evaluator for retrieval-only metrics."
            )

        # Step 3: 把多形态 chunk 抽成纯文本 Context 列表。
        contexts = self._extract_texts(retrieved_chunks)
        if not contexts:
            raise ValueError(
                "None of the retrieved chunks contained usable text. "
                "RAGAS needs at least one non-empty context string."
            )

        # Step 4: 执行 RAGAS 打分；把非预期异常统一包装成 RuntimeError（保留 cause）。
        try:
            return self._run_ragas(
                user_input=query.strip(),
                response=generated_answer.strip(),
                retrieved_contexts=contexts,
            )
        except (ValueError, RuntimeError):
            # 已经带上下文的错误直接上抛，避免重复包装让 cause 链变长。
            raise
        except Exception as exc:  # noqa: BLE001 - 适配层需要兜住第三方任意异常
            raise RuntimeError(f"Ragas evaluation failed: {exc}") from exc

    @staticmethod
    def _extract_texts(items: Sequence[Any]) -> list[str]:
        """把检索结果序列抽取成去空白、去空的 Context 文本列表。

        Args:
            items: 检索结果序列，元素可为 str / Mapping / 带文本属性的对象。

        Returns:
            非空文本列表，保持输入顺序；全部为空时返回 ``[]``。

        Raises:
            无。无法识别的元素被跳过（由调用方决定"全部为空"是否错误）。

        Note:
            三种形态来自本项目不同层级的真实数据：Chroma 回查是 dict、RetrievalResult
            是对象、CLI mock chunk 可能是裸字符串。
        """
        # Step 1: 逐个元素抽取文本。
        texts: list[str] = []
        for item in items:
            text = RagasEvaluator._extract_text(item)
            if text and text.strip():
                texts.append(text.strip())
        return texts

    @staticmethod
    def _extract_text(item: Any) -> str:
        """从单个 chunk 中抽取文本（str / Mapping / 对象三形态）。

        Args:
            item: 单个检索结果。

        Returns:
            文本字符串；无法识别时返回空串。

        Raises:
            无。任何属性访问异常都按"无文本"处理。

        Note:
            dict 的键顺序 ``text -> content -> page_content`` 与本项目契约一致
            （10.x 的 chunk 快照用 ``text``，LangChain Document 用 ``page_content``）。
        """
        # 形态一：裸字符串（CLI mock / 测试常用）。
        if isinstance(item, str):
            return item

        # 形态二：dict（Chroma 回查、trace 快照）。
        if isinstance(item, Mapping):
            for key in ("text", "content", "page_content"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    return value
            return ""

        # 形态三：对象（RetrievalResult / Document / 自定义 chunk）。
        for attr in ("text", "content", "page_content"):
            try:
                value = getattr(item, attr, None)
            except (AttributeError, TypeError):
                continue
            if isinstance(value, str) and value.strip():
                return value
        return ""

    def _get_or_build_wrappers(self) -> tuple[Any, Any]:
        """返回缓存的 (LLM, Embedding) 包装，首次调用时构建。

        Args:
            无。

        Returns:
            ``(llm, embeddings)`` 二元组，均为 RAGAS 0.4+ 的 modern wrapper。

        Raises:
            ValueError: settings 缺少 LLM/Embedding 配置或缺 API Key 时。
            RuntimeError: 客户端/包装器构建失败时。

        Note:
            双重检查锁：Dashboard 可能并发触发两个评估，避免重复创建客户端。
        """
        # Step 1: 快路径——已缓存则直接返回。
        if self._llm is not None and self._embeddings is not None:
            return self._llm, self._embeddings

        with self._wrapper_lock:
            # Step 2: 双重检查，防止两个线程同时构建。
            if self._llm is None or self._embeddings is None:
                self._llm, self._embeddings = self._build_wrappers()
        return self._llm, self._embeddings

    def _build_wrappers(self) -> tuple[Any, Any]:
        """从项目 settings 组装 RAGAS 的 Instructor LLM 与 OpenAI Embedding。

        Args:
            无（读取 ``self.settings``）。

        Returns:
            ``(llm, embeddings)``：``ragas.llms.llm_factory`` 与
            ``ragas.embeddings.OpenAIEmbeddings`` 的实例。

        Raises:
            ValueError: settings 不是完整 Settings、Azure 缺 endpoint、或 provider 缺 key。
            ImportError: openai SDK 未安装时。
            RuntimeError: ragas 包装器构建失败时。

        Note:
            RAGAS 0.4 的 modern LLM 只接受 **client 实例**（``OpenAI`` / ``AsyncOpenAI`` /
            ``AsyncAzureOpenAI``），不再接受模型名字符串。因此这里必须先按项目配置建
            OpenAI 兼容客户端，再交给 ``llm_factory``。
        """
        # Step 1: 取出 llm / embedding 两个配置段（裸 EvaluationSettings 会在这里失败）。
        llm_config = _get_config_section(self.settings, "llm")
        embedding_config = _get_config_section(self.settings, "embedding")
        if llm_config is None or embedding_config is None:
            raise ValueError(
                "RagasEvaluator requires a full Settings object (with .llm and .embedding) "
                "to build the judge LLM and embeddings. Construct it with "
                "`RagasEvaluator(settings=load_settings())`, not with a bare EvaluationSettings."
            )

        # Step 2: 校验 OpenAI SDK 可用性（模块级导入失败时为 None）。
        if AsyncOpenAI is None or AsyncAzureOpenAI is None:
            raise ImportError(
                "The `openai` package is required to build Ragas wrappers. "
                "Install it with `uv add openai`."
            )

        # Step 3: 解析 LLM provider 与密钥（settings 优先，环境变量兜底）。
        llm_provider = _read_config_str(llm_config, "provider", "openai").lower()
        llm_api_key = self._resolve_api_key(llm_provider, llm_config)

        # Step 4: 构建 LLM 客户端——Azure 与 OpenAI 兼容网关是两条不同分支。
        llm_client = self._create_client(
            async_openai=AsyncOpenAI,
            async_azure_openai=AsyncAzureOpenAI,
            provider=llm_provider,
            config=llm_config,
            api_key=llm_api_key,
            default_base_url=_PROVIDER_DEFAULT_BASE_URLS.get(llm_provider)
            or (_OLLAMA_DEFAULT_BASE_URL if llm_provider == "ollama" else None),
        )

        # Step 5: 构建 Embedding 客户端（provider 可能与 LLM 不同，独立解析）。
        embedding_provider = _read_config_str(embedding_config, "provider", "openai").lower()
        embedding_api_key = self._resolve_api_key(embedding_provider, embedding_config)
        embedding_client = self._create_client(
            async_openai=AsyncOpenAI,
            async_azure_openai=AsyncAzureOpenAI,
            provider=embedding_provider,
            config=embedding_config,
            api_key=embedding_api_key,
            default_base_url=_PROVIDER_DEFAULT_BASE_URLS.get(embedding_provider)
            or (_OLLAMA_DEFAULT_BASE_URL if embedding_provider == "ollama" else None),
        )

        # Step 6: 交给 ragas 的 modern factory 组装 Instructor LLM。
        # 这里显式 import 子模块而不是依赖 ragas 顶层包的属性，避免不同小版本的
        # ``__init__`` 导出差异导致 AttributeError。
        llm_model = _read_config_str(llm_config, "model", "gpt-4o-mini")
        embedding_model = _read_config_str(embedding_config, "model", "text-embedding-3-small")
        try:
            # 优先用已导入的 ragas 模块属性（便于测试注入 fake），缺失时再按包路径导入。
            llms_module = getattr(self._ragas, "llms", None) or importlib.import_module("ragas.llms")
            embeddings_module = getattr(self._ragas, "embeddings", None) or importlib.import_module(
                "ragas.embeddings"
            )
            llm = llms_module.llm_factory(
                llm_model,
                client=llm_client,
                max_tokens=_RAGAS_MAX_TOKENS,
            )
            embeddings = embeddings_module.OpenAIEmbeddings(
                model=embedding_model,
                client=embedding_client,
            )
        except Exception as exc:  # noqa: BLE001 - 第三方包装器异常统一转 RuntimeError
            raise RuntimeError(
                f"Failed to build Ragas wrappers for llm={llm_model!r} / "
                f"embedding={embedding_model!r}: {exc}"
            ) from exc

        logger.info(
            "Ragas wrappers ready: llm=%s (provider=%s), embedding=%s (provider=%s)",
            llm_model,
            llm_provider,
            embedding_model,
            embedding_provider,
        )
        return llm, embeddings

    @staticmethod
    def _create_client(
        *,
        async_openai: Any,
        async_azure_openai: Any,
        provider: str,
        config: Any,
        api_key: str,
        default_base_url: str | None,
    ) -> Any:
        """按 provider 创建 OpenAI 兼容异步客户端（Azure 或通用 OpenAI 分支）。

        Args:
            async_openai: 延迟导入的 ``openai.AsyncOpenAI`` 类。
            async_azure_openai: 延迟导入的 ``openai.AsyncAzureOpenAI`` 类。
            provider: 已小写化的 provider 名。
            config: 对应配置段（llm 或 embedding）。
            api_key: 已解析的 API Key（ollama 为占位串）。
            default_base_url: provider 的默认端点；None 表示不传 base_url。

        Returns:
            可被 ragas 接受的异步客户端实例。

        Raises:
            ValueError: provider 为 azure（或 openai + azure_endpoint）但缺 endpoint 时。
            RuntimeError: 底层 SDK 构造失败时。

        Note:
            ``provider == "openai"`` 且配置了 ``azure_endpoint`` 时按 Azure 处理，这是项目
            LLM/Embedding Provider 的既有约定（8.1/8.2）：OpenAI SDK 的 Azure 兼容模式。
        """
        # Step 1: 显式 azure，或 openai 兼容模式带了 azure_endpoint，都走 Azure 客户端。
        azure_endpoint = _read_config_str(config, "azure_endpoint")
        is_azure = provider == "azure" or (provider == "openai" and bool(azure_endpoint))

        try:
            if is_azure:
                if not azure_endpoint:
                    raise ValueError(
                        "Azure OpenAI requires `azure_endpoint` in the llm/embedding settings."
                    )
                # api_version 缺失时用稳定默认值；deployment 缺省时让 SDK 用模型名。
                return async_azure_openai(
                    api_key=api_key,
                    azure_endpoint=azure_endpoint,
                    api_version=_read_config_str(
                        config, "api_version", _DEFAULT_AZURE_API_VERSION
                    ),
                    azure_deployment=_read_config_str(config, "deployment_name") or None,
                )

            # Step 2: 通用 OpenAI 兼容分支（OpenAI / DeepSeek / Ollama 网关）。
            base_url = _read_config_str(config, "base_url") or default_base_url
            if base_url:
                return async_openai(api_key=api_key, base_url=base_url)
            return async_openai(api_key=api_key)
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001 - SDK 构造异常统一转 RuntimeError
            raise RuntimeError(f"Failed to create OpenAI-compatible client: {exc}") from exc

    @staticmethod
    def _resolve_api_key(provider: Any, config: Any = None) -> str:
        """解析 API Key：settings 显式值优先，其次 provider 对应的环境变量。

        Args:
            provider: provider 名（openai/deepseek/azure/ollama）；也接受直接传入配置
                对象（此时从配置里读 provider，便于 ``_resolve_api_key(settings.llm)`` 式调用）。
            config: 对应配置段；其 ``api_key`` 字段若非空则直接使用。

        Returns:
            可传给 OpenAI SDK 的 API Key；Ollama 返回占位串 ``"ollama"``。

        Raises:
            ValueError: 既没有配置值也没有环境变量时；message 列出应设置的变量名与
                ``.env`` 指引。

        Note:
            Azure 的密钥链是 ``AZURE_OPENAI_API_KEY`` → ``OPENAI_API_KEY``，与项目
            其它 Provider 的回退约定一致；Ollama 本地服务不校验密钥，给占位串即可。
        """
        # Step 0: 兼容"只传配置对象"的调用形式，从配置里反推 provider。
        if not isinstance(provider, str):
            config = provider
            provider = _read_config_str(config, "provider", "openai").lower()
        provider = provider.strip().lower()

        # Step 1: 配置里的显式 key 优先级最高（面板/脚本可临时覆盖）。
        configured = _read_config_str(config, "api_key")
        if configured:
            return configured

        # Step 2: 按 provider 的环境变量链查找（.env 已由 settings 导入期加载）。
        env_keys = _PROVIDER_ENV_KEYS.get(provider, ("OPENAI_API_KEY",))
        for env_key in env_keys:
            value = os.environ.get(env_key, "").strip()
            if value:
                return value

        # Step 3: Ollama 不需要真实密钥，返回 SDK 要求的非空占位串。
        if provider == "ollama":
            return "ollama"

        # Step 4: 都没有 → 给出可直接照做的配置指引。
        expected = " or ".join(env_keys) if env_keys else "the provider-specific API key"
        raise ValueError(
            f"No API key found for provider '{provider}'. "
            f"Set `llm.api_key` / `embedding.api_key` in config/settings.yaml, or export "
            f"{expected} (e.g. in <repo>/.env). Ragas needs a judge LLM and an embedding model."
        )

    def _run_ragas(
        self,
        user_input: str,
        response: str,
        retrieved_contexts: list[str],
    ) -> dict[str, float]:
        """用 Ragas 0.4+ collections API 逐指标打分。

        Args:
            user_input: 用户查询文本。
            response: 生成回答文本。
            retrieved_contexts: 非空的 Context 文本列表。

        Returns:
            指标名 → 浮点分值的字典，键顺序与 :attr:`metrics` 一致。

        Raises:
            RuntimeError: 任一指标计算失败时；message 含指标名与底层异常。

        Note:
            这是与旧版 ``ragas.evaluate(dataset)`` 管道的关键差异：0.4 的每个指标都是一个
            独立对象，``.score()`` 直接接收字段并返回 ``MetricResult``。逐指标调用让我们
            能精确知道"哪个指标失败"，而不是整批样本一起失败。
        """
        # Step 1: 拿到（或首次创建）LLM/Embedding 包装与指标类。
        llm, embeddings = self._get_or_build_wrappers()
        metric_classes = _load_metric_classes()

        # Step 2: 逐指标计算，保持配置顺序。
        scores: dict[str, float] = {}
        for metric_name in self._metrics:
            metric = self._build_metric(metric_name, metric_classes, llm, embeddings)
            try:
                result = self._score_metric(
                    metric=metric,
                    metric_name=metric_name,
                    user_input=user_input,
                    response=response,
                    retrieved_contexts=retrieved_contexts,
                )
            except Exception as exc:  # noqa: BLE001 - 第三方指标异常统一转 RuntimeError
                raise RuntimeError(
                    f"Ragas metric '{metric_name}' failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

            # Step 3: 取 MetricResult.value；None/NaN 统一记 0.0。
            scores[metric_name] = _coerce_metric_value(getattr(result, "value", result))

        return scores

    @staticmethod
    def _build_metric(
        metric_name: str,
        metric_classes: dict[str, Any],
        llm: Any,
        embeddings: Any,
    ) -> Any:
        """按指标名实例化对应的 collections 指标。

        Args:
            metric_name: 指标名（必在 :data:`SUPPORTED_METRICS` 中）。
            metric_classes: :func:`_load_metric_classes` 返回的类映射。
            llm: RAGAS Instructor LLM 包装。
            embeddings: RAGAS Embedding 包装。

        Returns:
            可直接调用 ``.score()`` 的指标实例。

        Raises:
            ValueError: 未知指标名时（正常路径不会发生，属防御式校验）。

        Note:
            只有 answer_relevancy 需要 embeddings；另外两个是纯 LLM 指标。把依赖显式写在
            构造处，能让"缺少 embedding 配置"在指标层就报清楚，而不是等到打分中途。
        """
        # Step 1: 未知指标直接拒绝，避免拼写错误静默通过。
        if metric_name not in metric_classes:
            raise ValueError(f"Unsupported Ragas metric: {metric_name!r}")

        # Step 2: answer_relevancy 需要生成问题的 embedding 来算余弦相似度。
        if metric_name == "answer_relevancy":
            return metric_classes[metric_name](llm=llm, embeddings=embeddings)

        # Step 3: faithfulness / context_precision 只需要 LLM。
        return metric_classes[metric_name](llm=llm)

    def _score_metric(
        self,
        *,
        metric: Any,
        metric_name: str,
        user_input: str,
        response: str,
        retrieved_contexts: list[str],
    ) -> Any:
        """调用单个指标的同步 ``.score()``，兼容"当前线程已有事件循环"的场景。

        Args:
            metric: 指标实例。
            metric_name: 指标名（用于选择参数组合与日志）。
            user_input: 查询文本。
            response: 回答文本。
            retrieved_contexts: Context 文本列表。

        Returns:
            ``ragas.metrics.result.MetricResult``。

        Raises:
            RuntimeError: 指标自身失败且无法用异步回退恢复时（由 :meth:`_run_ragas` 包装）。

        Note:
            Ragas 的 ``score()`` 用 ``asyncio.run``，在已有事件循环的线程里会直接抛
            "Cannot call sync score() from an async context"。此时把 ``ascore`` 放到一个
            独立线程（自带新事件循环）执行，既不改 ragas 也不要求调用方改造为 async。
        """
        # Step 1: 按指标选择参数——answer_relevancy 不接受 retrieved_contexts。
        if metric_name == "answer_relevancy":
            score_kwargs: dict[str, Any] = {
                "user_input": user_input,
                "response": response,
            }
        else:
            score_kwargs = {
                "user_input": user_input,
                "response": response,
                "retrieved_contexts": retrieved_contexts,
            }

        # Step 2: 优先同步 score()（与规格 12.2 的调用形式一致）。
        try:
            return metric.score(**score_kwargs)
        except RuntimeError as exc:
            # Step 3: 仅对"已有事件循环"这一种 RuntimeError 做异步回退，其它照常抛。
            if "async context" not in str(exc).lower():
                raise
            logger.debug(
                "Sync score() hit a running event loop; retrying %s.ascore() in a worker thread.",
                metric_name,
            )
            return self._run_ascore_in_thread(metric, score_kwargs)

    @staticmethod
    def _run_ascore_in_thread(metric: Any, score_kwargs: dict[str, Any]) -> Any:
        """在独立线程里跑 ``asyncio.run(metric.ascore(**kwargs))``。

        Args:
            metric: 指标实例。
            score_kwargs: 传给 ``ascore`` 的关键字参数。

        Returns:
            ``MetricResult``。

        Raises:
            RuntimeError: 线程内异步任务抛错时（保留原始异常文本）。

        Note:
            用独立线程而不是 ``nest_asyncio``：前者零第三方依赖，也不会改变调用方事件
            循环的语义。线程 join 保证同步返回。
        """
        # Step 1: 用可变容器跨线程收集结果/异常（线程函数不能直接 return）。
        outcome: dict[str, Any] = {}

        def _runner() -> None:
            """线程入口：在全新事件循环里执行异步打分。

            Args:
                无（从闭包读取 metric / score_kwargs）。

            Returns:
                无；结果写入 ``outcome``。

            Raises:
                无。异常被捕获后存入 ``outcome["error"]``，由主线程重新抛出。
            """
            try:
                outcome["result"] = asyncio.run(metric.ascore(**score_kwargs))
            except BaseException as exc:  # noqa: BLE001 - 跨线程必须兜住所有异常
                outcome["error"] = exc

        # Step 2: 启动并等待线程结束。
        worker = threading.Thread(target=_runner, name="ragas-ascore", daemon=True)
        worker.start()
        worker.join()

        # Step 3: 线程内的异常在主线程重放，保持调用方的异常语义。
        if "error" in outcome:
            error = outcome["error"]
            raise RuntimeError(
                f"Async Ragas scoring failed: {type(error).__name__}: {error}"
            ) from error
        return outcome.get("result")
