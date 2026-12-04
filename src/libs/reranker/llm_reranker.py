"""LLM 精排后端：把候选列表交给大模型打 0–3 分，再按分数重排。

为什么存在这个模块
------------------
Cross-Encoder 需要本地模型与 GPU/CPU 推理，部署门槛较高；而项目本来就有 LLM 通道。
LLM Reranker 复用同一个 LLM 做"相关性裁判"：把 query 与编号后的候选拼成提示词，
要求模型输出严格 JSON 数组（``passage_id`` + ``score``），解析后写回候选。
它的代价是延迟与 token 成本，收益是零额外模型依赖、可跨语言/跨领域泛化。

它在流水线中的位置
------------------
    RRFFusion → CoreReranker → LLMReranker.rerank
                                    ├─ 读 config/prompts/rerank.txt（0–3 分评分标准）
                                    ├─ LLMFactory.create(settings) → chat()
                                    └─ 解析 JSON → rerank_score 降序

设计原则：
- **提示词外置**：评分标准与输出格式全部在 ``config/prompts/rerank.txt``，改提示词不改代码；
  代码只负责追加 "Query / Passages / 输出 JSON 指令" 这三段可变内容。
- **严格解析**：LLM 输出不可信——必须剥 Markdown 围栏、``json.loads``、校验数组与字段类型；
  任一环节不符就抛 ``LLMRerankError``，绝不"猜一个分数"。
- **失败即抛**：不做内部降级（规格 8.9 第 6 条），回退决策交给 CoreReranker。

注意事项：
- ``LLMFactory`` / ``Message`` 属于 llm 层，本模块在**运行时**才 import 它们：
  这样 llm 层的改动不会造成循环导入，也让本模块可以被单测在不构造真实 LLM 的情况下导入。
- 提示词模板里**没有**占位符（规格 9.9.4），query 与 passages 由代码追加，不要用 ``str.format``
  处理模板（模板里出现花括号会把 format 打崩）。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, cast

from src.core.settings import Settings, resolve_path
from src.libs.reranker.base_reranker import BaseReranker
from src.observability.logger import get_logger

logger = get_logger("modular-rag.reranker.llm")

# 默认提示词路径（相对仓库根，经 resolve_path 解析）。与规格 9.9.4 的落点一致。
DEFAULT_PROMPT_PATH = "config/prompts/rerank.txt"

# 错误信息里附带的响应片段长度：200 字符足够看清模型是"拒答"还是"格式跑偏"。
_RESPONSE_SNIPPET_LENGTH = 200

# 匹配 Markdown 代码围栏的开头行（``` 或 ```json / ```JSON 等语言标记）。
_OPENING_FENCE_PATTERN = re.compile(r"^```[^\n]*\n?")


class LLMRerankError(RuntimeError):
    """LLM 精排失败。

    继承 ``RuntimeError``：提示词缺失、LLM 调用失败、模型输出不符合 JSON 契约，
    都属于运行期环境/协作问题，不是调用方参数错误。

    Example:
        >>> raise LLMRerankError("LLM response is not a JSON array")
        Traceback (most recent call last):
            ...
        src.libs.reranker.llm_reranker.LLMRerankError: LLM response is not a JSON array
    """


class LLMReranker(BaseReranker):
    """基于 LLM 打分的精排后端。

    职责：
        构造"裁判提示词" → 调用 LLM → 解析 JSON 分数 → 按 ``rerank_score`` 降序返回。

    设计原则：
        - **可注入 llm**：``llm=`` 非 None 时跳过 ``LLMFactory``，测试可传假客户端。
        - **模板构造期加载**：提示词缺失在实例化阶段就报错，而不是等到第一次检索。
        - **输出严格校验**：任何不符合 "JSON 数组 + passage_id + 数值 score" 的响应都算失败。

    Attributes:
        prompt_path: 解析后的提示词文件绝对路径。
        prompt_template: 提示词模板正文（已读入内存）。
        llm: LLM 客户端（提供 ``chat(messages)``）。

    Example:
        >>> class FakeLLM:
        ...     def chat(self, messages):
        ...         return '[{"passage_id": "a", "score": 3}, {"passage_id": "b", "score": 1}]'
        >>> reranker = LLMReranker(llm=FakeLLM())
        >>> out = reranker.rerank("q", [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}])
        >>> [item["id"] for item in out]
        ['a', 'b']
        >>> out[0]["rerank_score"]
        3.0

    Note:
        单候选时直接短路返回（规格 8.6）：一个候选的"重排"没有信息增量，
        却要付一次完整的 LLM 调用成本。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        prompt_path: str | None = None,
        llm: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """构造 LLM 精排后端（加载提示词，必要时创建 LLM 客户端）。

        Args:
            settings: 完整 ``Settings``；None 时仅在使用 ``LLMFactory`` 的默认路径下不可用。
            prompt_path: 提示词路径；None 表示 ``config/prompts/rerank.txt``。
            llm: 已构造的 LLM 客户端（测试通道）；非 None 时跳过 ``LLMFactory.create``。
            **kwargs: 预留（当前未使用）。

        Returns:
            无（构造器）。

        Raises:
            LLMRerankError: 提示词文件缺失/为空/不可读，或 LLM 客户端创建失败时。

        Note:
            ``LLMFactory`` 的 import 放在方法内部：llm 层会 import settings 与多个 provider，
            放模块顶层会让本模块在 llm 层尚未就绪时无法被导入，也不利于单元测试隔离。
        """
        # Step 1: 保存 settings（供子类/调试读取）并解析提示词路径（相对路径锚定仓库根）。
        self._settings = settings
        self.prompt_path = resolve_path(prompt_path or DEFAULT_PROMPT_PATH)

        # Step 2: 构造期读取模板——文件缺失是最常见的部署问题，必须尽早失败。
        self.prompt_template = self._load_template(self.prompt_path)

        # Step 3: LLM 客户端二选一：注入优先，否则走工厂（工厂失败也包装成本层异常）。
        self._llm = llm if llm is not None else self._create_llm(settings)

        logger.debug(
            "LLMReranker ready: prompt=%s llm=%s",
            self.prompt_path,
            type(self._llm).__name__,
        )

    @property
    def llm(self) -> Any:
        """底层 LLM 客户端。

        Args:
            无（属性访问）。

        Returns:
            提供 ``chat(messages)`` 的对象。

        Raises:
            无。

        Note:
            只读暴露便于测试断言注入生效，也方便上层展示"当前精排使用的是哪个 provider"。
        """
        return self._llm

    def _load_template(self, path: Any) -> str:
        """读取并校验提示词模板。

        Args:
            path: 已经 resolve 的提示词文件路径。

        Returns:
            模板正文（保留原始换行与空白，不做 strip）。

        Raises:
            LLMRerankError: 文件不存在、不可读，或内容为空时。

        Note:
            不做 ``strip()``：模板首尾的空白/换行由 ``_build_rerank_prompt`` 统一处理，
            这里保持原样便于排障时对比文件内容。
        """
        # Step 1: 读取文件。编码固定 utf-8：提示词含中文注释，Windows 默认编码会读坏。
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise LLMRerankError(
                f"Failed to read rerank prompt template at '{path}': {exc}"
            ) from exc

        # Step 2: 空模板等价于"没有评分标准"，比文件缺失更隐蔽，必须显式报错。
        if not content.strip():
            raise LLMRerankError(f"Rerank prompt template is empty: '{path}'")

        return str(content)

    def _create_llm(self, settings: Settings | None) -> Any:
        """用 LLMFactory 创建 LLM 客户端。

        Args:
            settings: 完整 Settings。

        Returns:
            ``BaseLLM`` 实现（提供 ``chat`` 方法）。

        Raises:
            LLMRerankError: llm 层不可导入（缺模块/缺依赖），或工厂构造失败时。

        Note:
            这里**只构造**，不发任何网络请求：真正的调用发生在 :meth:`rerank`。
            因此"没有 API key 时构造 LLMReranker"是安全操作（配置错误会在第一次 chat 暴露）。
        """
        # Step 1: 延迟导入工厂。llm 层由其它模块实现，本层不假设其 import 顺序。
        try:
            from src.libs.llm.llm_factory import LLMFactory
        except ImportError as exc:  # pragma: no cover - 取决于 llm 层是否已就绪
            raise LLMRerankError(
                f"LLMFactory is unavailable, cannot build LLM reranker: {exc}"
            ) from exc

        # Step 2: 工厂按 settings.llm.provider 路由；异常统一包装成本层错误便于上游识别。
        # settings 为 None 时工厂会自行从默认路径加载配置，因此这里不需要额外断言。
        try:
            return LLMFactory.create(cast(Settings, settings))
        except Exception as exc:  # noqa: BLE001 - provider 初始化错误类型不稳定
            raise LLMRerankError(
                f"Failed to create LLM for reranking: {exc}"
            ) from exc

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """用 LLM 给候选打分并重排。

        Args:
            query: 用户查询文本（非空）。
            candidates: 候选列表；空列表返回 ``[]``，单候选原样返回。
            trace: 可选 ``TraceContext``；本层不埋点（CoreReranker 记录 ``rerank`` 阶段）。
            **kwargs: 预留（当前未使用；截断由 CoreReranker 负责）。

        Returns:
            浅拷贝后的候选列表，新增 ``rerank_score``，按 ``rerank_score`` 降序；
            未被模型提及的候选会被丢弃（视为模型判定为无关）。

        Raises:
            ValueError: query 为空或 candidates 非列表时。
            LLMRerankError: 提示词构造/LLM 调用/响应解析失败时。

        Note:
            本方法**不做内部降级**：任何失败都抛 ``LLMRerankError``（规格 8.6 / 8.9 第 6 条）。
        """
        # Step 1: 统一校验。
        self.validate_query(query)
        self.validate_candidates(candidates)

        # Step 2: 空候选直接返回——避免无意义的 LLM 调用（也避免空提示词）。
        if not candidates:
            return []

        # Step 3: 单候选短路。规格 8.6 明确要求：一个候选没有重排意义，返回浅拷贝即可。
        if len(candidates) == 1:
            return list(candidates)

        # Step 4: 构造提示词 → 调 LLM → 解析 → 映射回候选。
        prompt = self._build_rerank_prompt(query, candidates)
        try:
            response = self._call_llm(prompt)
        except LLMRerankError:
            # 已是本层专用异常，直接透传（保留原始上下文与堆栈）。
            raise
        except Exception as exc:  # noqa: BLE001 - LLM 客户端异常类型不可控
            raise LLMRerankError(f"LLM rerank call failed: {exc}") from exc

        parsed = self._parse_llm_response(response)
        results = self._map_results_to_candidates(candidates, parsed)

        logger.debug(
            "LLM reranked %d candidates -> %d scored",
            len(candidates),
            len(results),
        )
        return results

    def _call_llm(self, prompt: str) -> str:
        """把提示词包装成单条 user 消息并调用 LLM。

        Args:
            prompt: 完整提示词（模板 + query + passages + 输出指令）。

        Returns:
            LLM 的原始响应文本。

        Raises:
            LLMRerankError: ``Message`` 不可导入（llm 层缺失）时。

        Note:
            消息格式按规格 8.6 固定为 ``[Message(role="user", content=prompt)]``：
            精排是一次"给定材料直接判断"的任务，不需要 system/user 多轮结构。
        """
        # Step 1: 延迟导入 Message：避免与 llm 层形成模块级循环依赖。
        try:
            from src.libs.llm.base_llm import Message
        except ImportError as exc:  # pragma: no cover - 取决于 llm 层是否已就绪
            raise LLMRerankError(
                f"Message type is unavailable, cannot call LLM: {exc}"
            ) from exc

        # Step 2: 组装单条用户消息并调用。chat 的返回值形态由 llm 层决定，这里统一取文本。
        messages = [Message(role="user", content=prompt)]
        raw_response = self._llm.chat(messages)

        # Step 3: 兼容 "返回 str" 与 "返回带 content 属性的响应对象" 两种实现。
        if isinstance(raw_response, str):
            return raw_response
        content = getattr(raw_response, "content", None)
        if isinstance(content, str):
            return content
        if content is not None:
            # 非 str 的 content（如分段列表）用 str() 兜底，让解析器给出可读错误。
            return str(content)
        return str(raw_response)

    def _build_rerank_prompt(
        self, query: str, candidates: list[dict[str, Any]]
    ) -> str:
        """把模板、query 与编号候选拼成最终提示词。

        Args:
            query: 用户查询文本。
            candidates: 候选列表（顺序即编号顺序）。

        Returns:
            完整提示词字符串。

        Raises:
            无。

        Note:
            模板里没有占位符（规格 9.9.4），所以这里用**追加**而不是 ``str.format``；
            用 format 会因子模板里的 JSON 花括号而抛 ``KeyError``。
            无 ``id`` 的候选用 ``passage_{i}``（1 基）兜底，保证模型总能回填 passage_id。
        """
        # Step 1: 先放模板正文（已去掉尾部空白，避免和下面拼出三连空行）。
        lines: list[str] = [self.prompt_template.strip(), ""]

        # Step 2: 追加 query 与 passages 段头。
        lines.append(f"Query: {query}")
        lines.append("Passages:")

        # Step 3: 逐条编号。编号与 passage_id 都给出，模型复制 id 时的出错率最低。
        for position, candidate in enumerate(candidates, start=1):
            passage_id = _candidate_passage_id(candidate, position)
            lines.append(f"[{passage_id}] {_candidate_text(candidate)}")

        # Step 4: 硬编码追加"只输出 JSON 数组"指令（防止模型输出解释性段落）。
        lines.append("")
        lines.append(
            "Return ONLY a JSON array (no prose, no markdown fences), one object per "
            "passage, with exactly the keys 'passage_id' (string, copied from above) "
            "and 'score' (number between 0 and 3)."
        )
        return "\n".join(lines)

    def _parse_llm_response(self, response: Any) -> list[dict[str, Any]]:
        """解析 LLM 响应为 ``[{"passage_id", "score"}]`` 列表。

        Args:
            response: LLM 返回的原始响应（通常为 str）。

        Returns:
            校验通过的条目列表；每项至少含 ``passage_id``(str) 与 ``score``(float)。

        Raises:
            LLMRerankError: 响应为空/非字符串、JSON 解析失败、根节点不是数组、
                任意一项不是 dict、缺 ``passage_id``、``score`` 非数值时。

        Note:
            错误信息附带响应前 200 字符（规格 8.6）：模型"拒答"与"格式跑偏"的区别
            只看异常类型是分不出来的，必须让人看到原文才能调提示词。
        """
        # Step 1: 响应必须是字符串，否则无法解析（有些客户端会把 dict 直接返回）。
        if not isinstance(response, str):
            raise LLMRerankError(
                f"LLM response must be a string, got {type(response).__name__}"
            )

        # Step 2: 去掉首尾空白并剥掉 Markdown 代码围栏（模型经常"好心"加 ```json）。
        cleaned = _strip_markdown_fences(response)
        if not cleaned:
            raise LLMRerankError("LLM response is empty after stripping fences")

        # Step 3: JSON 解析。失败时把响应前 200 字符带出来，便于定位是拒答还是格式错误。
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMRerankError(
                f"Failed to parse LLM rerank response as JSON: {exc}. "
                f"Response (first {_RESPONSE_SNIPPET_LENGTH} chars): "
                f"{cleaned[:_RESPONSE_SNIPPET_LENGTH]}"
            ) from exc

        # Step 4: 根节点必须是数组——对象/单个数字都是"模型没按提示词输出"。
        if not isinstance(payload, list):
            raise LLMRerankError(
                f"LLM rerank response must be a JSON array, got "
                f"{type(payload).__name__}. Response (first "
                f"{_RESPONSE_SNIPPET_LENGTH} chars): "
                f"{cleaned[:_RESPONSE_SNIPPET_LENGTH]}"
            )

        parsed: list[dict[str, Any]] = []
        # Step 5: 逐项校验字段。任何一项不合格就整体失败——部分解析会让排序结果不可信。
        for position, item in enumerate(payload):
            if not isinstance(item, Mapping):
                raise LLMRerankError(
                    f"LLM rerank response item {position} must be an object, "
                    f"got {type(item).__name__}"
                )

            # passage_id 必须存在；int 形式（模型有时输出 1 而不是 "passage_1"）转成 str。
            if "passage_id" not in item:
                raise LLMRerankError(
                    f"LLM rerank response item {position} is missing 'passage_id': {item!r}"
                )
            passage_id = item["passage_id"]
            if isinstance(passage_id, bool) or not isinstance(passage_id, (str, int)):
                raise LLMRerankError(
                    f"LLM rerank response item {position} has invalid 'passage_id': "
                    f"{passage_id!r}"
                )

            # score 必须是数值；bool 是 int 子类，必须显式排除。
            if "score" not in item:
                raise LLMRerankError(
                    f"LLM rerank response item {position} is missing 'score': {item!r}"
                )
            score = item["score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise LLMRerankError(
                    f"LLM rerank response item {position} has non-numeric 'score': "
                    f"{score!r}"
                )

            # 保留 reasoning 等附加字段（trace/调试要用），但把前两个键规范化。
            normalized = dict(item)
            normalized["passage_id"] = str(passage_id)
            normalized["score"] = float(score)
            parsed.append(normalized)

        return parsed

    def _map_results_to_candidates(
        self,
        candidates: list[dict[str, Any]],
        parsed: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """把解析后的 ``(passage_id, score)`` 映射回候选字典并降序排序。

        Args:
            candidates: 原始候选列表。
            parsed: :meth:`_parse_llm_response` 的输出。

        Returns:
            浅拷贝后的候选列表（带 ``rerank_score``），按 ``rerank_score`` 降序；
            模型未提及的候选被丢弃。

        Raises:
            无。未知 passage_id 属于"模型多写了一条"，静默丢弃并记 debug 日志（规格 8.6）。

        Note:
            映射键的构造规则必须与 :meth:`_build_rerank_prompt` 完全一致：
            有 ``id`` 用 ``id``，没有则用 ``passage_{i}``（1 基）。两处规则一旦分叉，
            所有候选都会被判定为"未知"而清空结果，是本模块最危险的耦合点。
        """
        # Step 1: 建立 passage_id → (原始下标, 候选) 的映射。重复 id 的极端情况以首个为准。
        lookup: dict[str, tuple[int, dict[str, Any]]] = {}
        for position, candidate in enumerate(candidates, start=1):
            passage_id = _candidate_passage_id(candidate, position)
            lookup.setdefault(passage_id, (position, candidate))

        mapped: list[tuple[int, dict[str, Any]]] = []
        seen_positions: set[int] = set()
        # Step 2: 逐条映射；未知 id（模型编造/多写）静默丢弃，只留 debug 线索。
        for item in parsed:
            passage_id = item["passage_id"]
            entry = lookup.get(passage_id)
            if entry is None:
                logger.debug("Dropping rerank result for unknown passage_id '%s'", passage_id)
                continue

            position, candidate = entry
            # 同一候选被模型重复打分时只保留第一条，避免重复结果污染下游。
            if position in seen_positions:
                logger.debug("Dropping duplicate rerank result for '%s'", passage_id)
                continue
            seen_positions.add(position)

            # Step 3: 浅拷贝 + 写新键；原 score 保留（Dashboard 需要重排前后对比）。
            copied = dict(candidate)
            copied["rerank_score"] = float(item["score"])
            mapped.append((position, copied))

        # Step 4: 稳定降序：分数相同时按原始顺序，保证同输入同输出。
        mapped.sort(key=lambda pair: (-pair[1]["rerank_score"], pair[0]))
        return [item for _, item in mapped]


def _candidate_passage_id(candidate: Mapping[str, Any], position: int) -> str:
    """取得候选的 passage_id（缺失时用 ``passage_{position}`` 兜底）。

    Args:
        candidate: 候选字典。
        position: 候选在列表中的 1 基序号。

    Returns:
        字符串 id；候选的 ``id`` 为空/非字符串时返回 ``f"passage_{position}"``。

    Raises:
        无。

    Note:
        **1 基**编号与提示词示例（``passage_1``）保持一致；0 基会让模型在"第 0 条"上犯迷糊。
    """
    raw_id = candidate.get("id")
    if isinstance(raw_id, str) and raw_id:
        return raw_id
    # 非字符串 id（int 等）也转字符串：JSON 里的 passage_id 最终都是字符串。
    if raw_id is not None and not isinstance(raw_id, (dict, list)):
        return str(raw_id)
    return f"passage_{position}"


def _candidate_text(candidate: Mapping[str, Any]) -> str:
    """提取候选正文（兼容 ``text`` / ``content``）。

    Args:
        candidate: 候选字典。

    Returns:
        文本字符串；缺失时返回空串。

    Raises:
        无。非字符串值用 ``str()`` 兜底。

    Note:
        与 CrossEncoder 后端保持同一套文本提取规则，避免两个后端在"同一条候选"上
        看到不同内容，从而给出不可比的分数。
    """
    for key in ("text", "content"):
        value = candidate.get(key)
        if isinstance(value, str) and value:
            return value
        if value is not None and not isinstance(value, str):
            return str(value)
    return ""


def _strip_markdown_fences(text: str) -> str:
    """剥掉响应外层可能存在的 Markdown 代码围栏。

    Args:
        text: LLM 原始响应。

    Returns:
        去掉首尾空白与代码围栏后的字符串（可能为空串）。

    Raises:
        无。

    Note:
        提示词里明确要求"不要加围栏"，但模型经常忽略；这是**输入容错**而不是放松契约：
        剥完围栏后仍然必须通过 JSON 与字段校验，不合格照样抛 ``LLMRerankError``。
    """
    # Step 1: 先去掉首尾空白（模型常在数组前后各加一个换行）。
    cleaned = text.strip()

    # Step 2: 剥开头围栏。可能有多层（少见但存在：```json 后再包一层 ```）。
    while cleaned.startswith("```"):
        cleaned = _OPENING_FENCE_PATTERN.sub("", cleaned, count=1).strip()

    # Step 3: 剥结尾围栏（只有 "```" 本身，后面没有语言标记）。
    if cleaned.endswith("```"):
        cleaned = cleaned[: -len("```")].strip()

    return cleaned
