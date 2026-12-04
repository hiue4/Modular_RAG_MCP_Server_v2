"""Custom 评估器：零依赖的检索质量指标（hit_rate / mrr）。

为什么存在这个模块
------------------
RAGAS 评估需要 LLM 与 embedding、要花钱、要联网，且只能评"生成质量"。而日常回归
最关心的其实是**检索**有没有把正确 chunk 捞回来——这用两个纯数学指标就能回答：

- ``hit_rate``：检索结果里是否至少命中一个标准答案（二值，粗但稳定）；
- ``mrr``（Mean Reciprocal Rank）：第一个命中项的排名倒数（1/rank），
  对"命中但排得很后"的情况比 hit_rate 更敏感。

它们不依赖任何模型，因此可以放进 CI 的每次提交、也可以在 Dashboard 上对历史 trace
反复重算，是本项目"评估体系"的基线。

它在流水线中的位置
------------------
    EvalRunner（golden set） → CustomEvaluator.evaluate → {"hit_rate": 0.8, "mrr": 0.5}
    Evaluation Panel → 同上 → eval_history.jsonl

设计原则：
- **多形态适配**：检索结果可能是 ``RetrievalResult``、dict、或裸字符串；标准答案可能是
  None / 单个字符串 / ``{"ids": [...]}`` / 列表。全部在内部归一成 id 列表再计算。
- **空 gt 安全**：没有标准答案时返回 0.0 而不是抛错——golden set 里允许只有 query 的条目。
- **指标白名单**：只支持 ``hit_rate`` / ``mrr``；配置里出现其它指标时**显式报错**
  （而不是静默忽略），避免用户以为 faithfulness 被算了其实没算。

注意事项：
- 检索结果与标准答案的 ID 必须"同源"：一律按字符串比较。数字 ID 会被 ``str()`` 归一化，
  因此 ``1`` 与 ``"1"`` 视为同一 id。
- 重复 id 不影响结果（hit_rate 用集合交集，mrr 取第一个命中的位置）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.core.settings import Settings
from src.libs.evaluator.base_evaluator import BaseEvaluator
from src.observability.logger import get_logger

logger = get_logger("modular-rag.evaluator.custom")


class CustomEvaluator(BaseEvaluator):
    """基于 ID 匹配的检索指标评估器（hit_rate / mrr）。

    职责：
        把"检索结果列表"与"标准答案（ID 集合）"都归一成 id 列表，计算配置的指标。

    设计原则：
        - **指标可配置**：``metrics`` 决定算哪些指标；缺省从 ``settings.evaluation.metrics``
          过滤出本评估器支持的子集。
        - **ID 探测有序**：dict 形态按 ``_ID_FIELDS`` 顺序探测，先命中先用（顺序固定，
          保证同一份数据在不同运行里得到相同结果）。
        - **纯函数式**：不修改入参，不持有跨调用状态。

    Attributes:
        SUPPORTED_METRICS: 支持的指标名集合 ``{"hit_rate", "mrr"}``。
        _ID_FIELDS: dict/对象形态下探测 ID 的字段顺序
            ``("id", "chunk_id", "document_id", "doc_id")``。

    Example:
        >>> evaluator = CustomEvaluator(metrics=["hit_rate", "mrr"])
        >>> chunks = [{"chunk_id": "c2"}, {"chunk_id": "c1"}]
        >>> evaluator.evaluate("q", chunks, ground_truth=["c1"])
        {'hit_rate': 1.0, 'mrr': 0.5}

    Note:
        ``mr`` 的 rank 是 **1 基**：第一条就命中时贡献 1.0，第二个命中时贡献 0.5。
    """

    # 支持的指标白名单。用可变 set 而不是 frozenset，是为了让外部（如 Dashboard）能直接
    # 遍历/展示；本类内部不会修改它。
    SUPPORTED_METRICS: set[str] = {"hit_rate", "mrr"}

    # dict / 对象形态下按序探测 id 字段。顺序即优先级：``id`` 最通用，其余是历史别名。
    _ID_FIELDS: tuple[str, ...] = ("id", "chunk_id", "document_id", "doc_id")

    # metrics 缺省为空时的默认指标组合（规格 8.7）。
    _DEFAULT_METRICS: list[str] = ["hit_rate", "mrr"]

    def __init__(
        self,
        settings: Settings | None = None,
        metrics: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """解析指标列表并校验。

        Args:
            settings: 完整 ``Settings`` 或裸 ``EvaluationSettings``；
                None 时使用默认指标。两者都支持是因为评估面板会传子配置对象。
            metrics: 显式指标列表；None 表示读配置。显式传入时**不**过滤不支持项
                （而是报错），保证"用户写的指标一定被算"。
            **kwargs: 预留。

        Returns:
            无（构造器）。

        Raises:
            ValueError: 显式 ``metrics`` 含不支持的指标，或配置里的 metrics 类型非法时。

        Note:
            配置缺省路径会**过滤**掉不支持项（settings.yaml 默认就带 ``faithfulness``，
            那是 RAGAS 的指标），而显式传参路径不会过滤——这个差异是刻意的：
            配置文件要兼容多评估器，代码调用则应当严格。
        """
        # Step 1: 保存 settings（供调试/子类使用），并兼容"完整 Settings / 裸 EvaluationSettings"。
        self._settings = settings
        evaluation_settings = self._resolve_evaluation_settings(settings)

        # Step 2: 决定指标来源。显式 metrics 优先，否则读配置中的 metrics 列表。
        if metrics is not None:
            selected = self._normalize_metric_names(metrics)
            # 显式指定的指标必须全部受支持：静默丢弃会让用户误以为指标被计算了。
            unsupported = [name for name in selected if name not in self.SUPPORTED_METRICS]
            if unsupported:
                raise ValueError(
                    f"Unsupported metric(s) for CustomEvaluator: {unsupported}. "
                    f"Supported metrics: {sorted(self.SUPPORTED_METRICS)}"
                )
        else:
            configured = self._read_configured_metrics(evaluation_settings)
            # 配置路径只取交集：settings.yaml 是给所有评估器共用的，必然包含别人的指标。
            selected = [name for name in configured if name in self.SUPPORTED_METRICS]

        # Step 3: 空列表（未配置 / 逐项都被过滤）时回落到默认组合。
        if not selected:
            selected = list(self._DEFAULT_METRICS)

        # Step 4: 去重并保持顺序——重复指标键在 dict 里自然合并，但显式去重更可读。
        self._metrics: list[str] = list(dict.fromkeys(selected))

        logger.debug("CustomEvaluator metrics: %s", self._metrics)

    @property
    def metrics(self) -> list[str]:
        """当前启用的指标名列表（副本）。

        Args:
            无（属性访问）。

        Returns:
            指标名列表，如 ``["hit_rate", "mrr"]``。

        Raises:
            无。

        Note:
            返回副本：调用方 ``append`` 不会改变本评估器的行为。
        """
        return list(self._metrics)

    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[dict[str, Any]],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """计算配置的检索指标。

        Args:
            query: 用户查询文本（非空）。
            retrieved_chunks: 检索结果列表（非空）；支持 ``RetrievalResult`` / dict / str。
            generated_answer: 忽略（本评估器不看生成内容）。
            ground_truth: 标准答案形态：None / str / ``{"ids": [...]}`` / list。
            trace: 忽略（耗时由 EvalRunner 记录）。
            **kwargs: 忽略。

        Returns:
            ``{指标名: float}``；标准答案为空时各项指标均为 0.0。

        Raises:
            ValueError: query 为空、retrieved_chunks 为空/非法、ground_truth 形态不支持时。
        """
        # Step 1: 基础校验（空列表在这里是错误，见基类说明）。
        self.validate_query(query)
        self.validate_retrieved_chunks(retrieved_chunks)

        # Step 2: 把两种输入都归一成 id 列表——后面的计算只依赖字符串集合。
        # 先转 list：基类允许 tuple，而 _extract_ids 的签名与语义都按 list 设计。
        retrieved_ids = self._extract_ids(list(retrieved_chunks))
        ground_truth_ids = self._normalize_ground_truth(ground_truth)

        # Step 3: 逐指标计算。指标名已在构造期白名单校验，这里用分派表保持简洁。
        computers = {
            "hit_rate": self._compute_hit_rate,
            "mrr": self._compute_mrr,
        }
        results: dict[str, float] = {}
        for metric in self._metrics:
            compute = computers.get(metric)
            if compute is None:  # pragma: no cover - 构造期已拦截，纯防御
                raise ValueError(f"Unsupported metric: '{metric}'")
            results[metric] = float(compute(retrieved_ids, ground_truth_ids))

        return results

    def _resolve_evaluation_settings(self, settings: Any) -> Any:
        """从"完整 Settings"或"裸 EvaluationSettings"里取出评估配置段。

        Args:
            settings: 完整 ``Settings``、``EvaluationSettings`` 或 None。

        Returns:
            评估配置对象；无法判断时原样返回 ``settings``（None 时返回 None）。

        Raises:
            无。

        Note:
            兼容双形态是规格 8.7 的明确要求（评估面板会传子配置）。
            判据是"有没有 ``.evaluation`` 属性"：完整 Settings 一定有，裸配置一定没有。
        """
        # Step 1: None 快速返回，避免后续 getattr 链。
        if settings is None:
            return None
        # Step 2: 有 evaluation 属性 → 完整 Settings，取子段；否则认为已经是子段本身。
        return getattr(settings, "evaluation", settings)

    def _read_configured_metrics(self, evaluation_settings: Any) -> list[str]:
        """读取配置里的 metrics 列表（缺失/非法时返回空列表）。

        Args:
            evaluation_settings: 评估配置对象或 None。

        Returns:
            指标名列表（已转小写、去空白）；配置缺失或不是 list 时返回 ``[]``。

        Raises:
            无（配置形态非法时降级为空列表，随后回落到默认指标）。

        Note:
            这里刻意宽容：评估配置的合法性由 settings 层负责，本层只消费；
            如果这里抛错，一个拼错的 metrics 会让整个评估面板起不来。
        """
        # Step 1: 取属性；缺失即视为未配置。
        raw_metrics = getattr(evaluation_settings, "metrics", None)
        if not isinstance(raw_metrics, list):
            return []
        # Step 2: 归一化每个名字（str 化 + 小写 + 去空白），空值丢弃。
        return [name for name in (self._normalize_metric_names(raw_metrics)) if name]

    def _normalize_metric_names(self, metrics: Any) -> list[str]:
        """把任意形态的指标列表归一成"小写去空白"的字符串列表。

        Args:
            metrics: 指标列表（或单个字符串）。

        Returns:
            归一化后的字符串列表。

        Raises:
            ValueError: ``metrics`` 既不是字符串也不是列表时。

        Note:
            单独接受字符串是为了让 ``CustomEvaluator(metrics="mrr")`` 这种写法可用，
            避免调用方为一个指标套一层 list。
        """
        # Step 1: 单个字符串包装成列表。
        if isinstance(metrics, str):
            return [metrics.strip().lower()]
        # Step 2: 非列表一律报错：tuple/set 允许（宽容），其它类型视为配置错误。
        if not isinstance(metrics, (list, tuple, set)):
            raise ValueError(
                f"metrics must be a list of strings, got {type(metrics).__name__}"
            )
        # Step 3: 逐项 str 化 + 小写去空白；None 等占位值丢弃（由调用方过滤空串）。
        return [str(name).strip().lower() for name in metrics if name is not None]

    def _extract_ids(self, items: list[Any]) -> list[str]:
        """从检索结果列表里提取 id 列表。

        Args:
            items: 检索结果列表；每项可以是 str、mapping、或带 id 属性的对象。

        Returns:
            按输入顺序排列的 id 字符串列表（重复保留）。

        Raises:
            ValueError: 某一项既不是 str、也不是 mapping、也没有可用的 id 字段/属性时。

        Note:
            dict 形态按 :data:`_ID_FIELDS` 顺序探测，先命中先用；
            空字符串 id 视为"该字段不存在"，继续探测下一个字段。
        """
        ids: list[str] = []
        # Step 1: 逐项判断形态。三类形态各自的提取方式不同，但最终都产出 str。
        for index, item in enumerate(items):
            # 形态一：裸字符串直接收录（非空才算有效 id）。
            if isinstance(item, str):
                if item.strip():
                    ids.append(item)
                continue

            # 形态二：mapping → 按固定字段顺序探测。
            if isinstance(item, Mapping):
                field_value = self._probe_mapping_id(item)
                if field_value is None:
                    raise ValueError(
                        f"retrieved_chunks[{index}] is a mapping without any of "
                        f"{self._ID_FIELDS}: {dict(item)!r}"
                    )
                ids.append(field_value)
                continue

            # 形态三：对象 → 按其属性探测（RetrievalResult.chunk_id 是主路径）。
            attr_value = self._probe_object_id(item)
            if attr_value is None:
                raise ValueError(
                    f"retrieved_chunks[{index}] must be a str, a mapping, or an object "
                    f"with one of {self._ID_FIELDS}, got {type(item).__name__}"
                )
            ids.append(attr_value)

        return ids

    def _probe_mapping_id(self, item: Mapping[str, Any]) -> str | None:
        """按 ``_ID_FIELDS`` 顺序从 mapping 中取第一个非空 id。

        Args:
            item: 检索结果 mapping。

        Returns:
            id 字符串；所有候选字段都缺失/为空时返回 None。

        Raises:
            无。

        Note:
            统一 ``str()`` 归一化：数字 id 与字符串 id 必须能互相匹配（见模块 docstring）。
        """
        # 顺序遍历字段名，命中即返回——顺序固定才能保证结果可复现。
        for field in self._ID_FIELDS:
            value = item.get(field)
            if value is None:
                continue
            text = str(value).strip()
            if text:
                return text
        return None

    def _probe_object_id(self, item: Any) -> str | None:
        """按 ``_ID_FIELDS`` 顺序从对象属性中取第一个非空 id。

        Args:
            item: 检索结果对象（如 ``RetrievalResult``）。

        Returns:
            id 字符串；所有属性都缺失/为空时返回 None。

        Raises:
            无。

        Note:
            ``RetrievalResult`` 的字段名是 ``chunk_id``，位于 ``_ID_FIELDS`` 第二位；
            ``id`` 优先是为了兼容未来可能引入的通用结果类型。
        """
        # 用 getattr 的默认值 None 探测，避免对无 id 的奇怪对象抛 AttributeError。
        for field in self._ID_FIELDS:
            value = getattr(item, field, None)
            if value is None:
                continue
            text = str(value).strip()
            if text:
                return text
        return None

    def _normalize_ground_truth(self, ground_truth: Any) -> list[str]:
        """把多种形态的 ground truth 归一成 id 列表。

        Args:
            ground_truth: None / str / ``{"ids": [...]}`` / list / tuple / set。

        Returns:
            标准答案 id 列表；None 返回 ``[]``。

        Raises:
            ValueError: 形态不受支持（如 int、无 ``ids`` 键的 dict）时。

        Note:
            - None → ``[]``（允许"只有 query 没有标准答案"的用例）；
            - str → ``[值]``（单 ID 的便捷写法）；
            - dict 含 ``"ids"`` 键 → 按该列表提取；
            - list/tuple/set → 逐项用 ``_extract_ids`` 的同一套规则提取。
        """
        # Step 1: 无标准答案 → 空列表（指标计算时统一返回 0.0）。
        if ground_truth is None:
            return []

        # Step 2: 单个字符串 → 包成单元素列表；空串视为无标准答案。
        if isinstance(ground_truth, str):
            text = ground_truth.strip()
            return [ground_truth] if text else []

        # Step 3: dict 形态必须带 "ids" 键；值允许列表或单个字符串。
        if isinstance(ground_truth, Mapping):
            if "ids" not in ground_truth:
                raise ValueError(
                    "ground_truth mapping must contain an 'ids' key, "
                    f"got keys: {sorted(ground_truth)}"
                )
            raw_ids = ground_truth["ids"]
            if raw_ids is None:
                return []
            # 字符串形式的 ids 宽容处理成单元素列表。
            if isinstance(raw_ids, str):
                return [raw_ids] if raw_ids.strip() else []
            if not isinstance(raw_ids, (list, tuple, set)):
                raise ValueError(
                    f"ground_truth['ids'] must be a list, got {type(raw_ids).__name__}"
                )
            return self._extract_ids(list(raw_ids))

        # Step 4: 列表/元组/集合 → 复用与检索结果相同的 id 提取逻辑。
        if isinstance(ground_truth, (list, tuple, set)):
            return self._extract_ids(list(ground_truth))

        # Step 5: 其余类型（int / 对象……）一律报错，避免"静默当成 0 命中"。
        raise ValueError(
            f"Unsupported ground_truth type: {type(ground_truth).__name__}"
        )

    def _compute_hit_rate(self, retrieved_ids: list[str], ground_truth_ids: list[str]) -> float:
        """计算 hit_rate：检索结果与标准答案是否有任意交集。

        Args:
            retrieved_ids: 检索结果 id 列表（按排序）。
            ground_truth_ids: 标准答案 id 列表。

        Returns:
            ``1.0`` 表示至少命中一个，``0.0`` 表示未命中或标准答案为空。

        Raises:
            无。

        Note:
            用集合交集而不是逐条循环：标准答案通常有多个 id，
            集合比较的复杂度是 O(n+m)，且不受重复 id 影响。
        """
        # Step 1: 没有标准答案时无法判断命中，按规格返回 0.0（不是 1.0）。
        if not ground_truth_ids:
            return 0.0
        # Step 2: 有交集即命中（二值指标，不区分命中几个）。
        return 1.0 if set(retrieved_ids) & set(ground_truth_ids) else 0.0

    def _compute_mrr(self, retrieved_ids: list[str], ground_truth_ids: list[str]) -> float:
        """计算 MRR：第一个命中项排名的倒数。

        Args:
            retrieved_ids: 检索结果 id 列表（按相关性排序）。
            ground_truth_ids: 标准答案 id 列表。

        Returns:
            ``1/rank``（rank 从 1 开始）；全部未命中或标准答案为空时 0.0。

        Raises:
            无。

        Note:
            只看**第一个**命中：这正是 reciprocal rank 的定义，不要累加多个命中项。
        """
        # Step 1: 空标准答案 → 0.0（与 hit_rate 保持一致）。
        if not ground_truth_ids:
            return 0.0

        ground_truth_set = set(ground_truth_ids)
        # Step 2: 1 基遍历，命中即返回倒数排名。
        for rank, chunk_id in enumerate(retrieved_ids, start=1):
            if chunk_id in ground_truth_set:
                return 1.0 / rank

        # Step 3: 全部未命中 → 0.0。
        return 0.0
