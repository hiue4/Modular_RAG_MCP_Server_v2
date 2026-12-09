"""查询改写（Query Rewriting）：把一句用户提问扩展成多个等价问法。

为什么需要
----------
用户提问和文档措辞常常对不上："怎么推转移方程" vs 文档里的"状态转移方程的推导步骤"。
把一个问题改写成 2–3 个不同说法，分别检索再融合（业界称 RAG-Fusion），
等价于**用不同角度的探针去打同一个答案**，对召回率通常有正收益。

两种模式
--------
``rule``  纯规则：抽取关键词（去停用词）拼成一条"关键词式"query，**零 LLM 调用**。
``llm``   让 LLM 生成 N 个同义/展开问法，结果按 query 哈希缓存，重复查询不重复付费。

设计原则
--------
- **原始 query 永远排第一**：改写只做"补充探针"，绝不替换用户原话；
- **失败即降级**：LLM 不可用/输出不合法时返回 ``[原始 query]``，检索照常进行；
- **缓存前置**：高频重复 query 不产生额外费用；
- **数量可控**：变体数有硬上限，避免把一次查询放大成十几次调用。

注意事项：
- 改写会放大**检索次数**（每个变体各跑一次稠密 + 稀疏），延迟大约线性增长；
- 变体质量决定收益，规则模式只是兜底，真正的收益来自 LLM 模式。
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

from src.core.settings import resolve_path
from src.observability.logger import get_logger
from src.observability.usage import record_usage

if TYPE_CHECKING:
    from src.core.settings import Settings

logger = get_logger(__name__)

# 额外变体数上限：再多只会线性拉长延迟，收益递减。
MAX_VARIANTS_CAP = 5

# 默认缓存目录（已被 gitignore 覆盖）。
DEFAULT_CACHE_DIR = "data/cache/rewrite"

# 变体长度上限：过长的改写会让 BM25 被无关词稀释。
MAX_VARIANT_CHARS = 120

_REWRITE_PROMPT = """你是检索系统的查询改写器。请把下面的用户问题改写成 {count} 个**语义等价但措辞不同**的检索查询。

要求：
1. 每个改写都必须仍然在问同一件事，不得引入新的主题；
2. 尽量换用不同的说法、同义词、更具体或更概括的表达；
3. 不要输出解释、编号、引号；
4. 只输出一个 JSON 字符串数组，例如 ["...", "..."]。

用户问题：{query}

JSON 数组："""


class QueryRewriter:
    """把一条 query 扩展成多条检索变体（原始 query 始终在首位）。

    Attributes:
        enabled: 是否启用；关闭时 ``rewrite`` 只返回原始 query。
        mode: ``rule`` 或 ``llm``。
        max_variants: 额外变体数量（不含原始 query）。
        cache_dir: LLM 结果缓存目录。

    Example:
        >>> rewriter = QueryRewriter(settings)  # doctest: +SKIP
        >>> rewriter.rewrite("怎么推转移方程")   # doctest: +SKIP
        ['怎么推转移方程', '状态转移方程的推导步骤', '动态规划递推关系怎么得到']

    Note:
        构造期不联网；LLM 客户端在首次改写时创建，测试可注入假实现。
    """

    def __init__(self, settings: Settings | None = None, *, llm: Any | None = None) -> None:
        """读取 ``retrieval.multi_query`` 配置。

        Args:
            settings: 全量配置；None 时视为关闭。
            llm: 可注入的 LLM 客户端（测试通道）。

        Returns:
            None。

        Raises:
            ValueError: ``max_variants`` 非正整数时。

        Note:
            配置段缺失等价于 ``enabled: false``，老配置行为不变。
        """
        config: dict[str, Any] = {}
        if settings is not None:
            raw = settings.retrieval.multi_query
            if isinstance(raw, dict):
                config = raw

        self.enabled: bool = bool(config.get("enabled", False))
        mode = str(config.get("mode", "llm") or "llm").strip().lower()
        self.mode: str = mode if mode in {"rule", "llm"} else "llm"

        variants = config.get("max_variants", 3)
        if not isinstance(variants, int) or isinstance(variants, bool) or variants <= 0:
            raise ValueError("retrieval.multi_query.max_variants must be a positive integer")
        self.max_variants: int = min(variants, MAX_VARIANTS_CAP)

        self.cache_dir = resolve_path(str(config.get("cache_dir") or DEFAULT_CACHE_DIR))
        self._settings = settings
        self._llm = llm

    def rewrite(self, query: str) -> list[str]:
        """返回 ``[原始 query, 变体...]``，长度 1..max_variants+1。

        Args:
            query: 用户原始查询。

        Returns:
            以原始 query 开头的变体列表；关闭或失败时只有原始 query。

        Raises:
            ValueError: ``query`` 为空时。

        Note:
            变体去重、去空、截断到上限；顺序稳定（原始 query 永远第一）。
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        original = query.strip()
        if not self.enabled:
            return [original]

        try:
            variants = (
                self._rewrite_with_llm(original)
                if self.mode == "llm"
                else self._rewrite_with_rule(original)
            )
        except Exception as exc:  # noqa: BLE001 - 改写失败不能拖垮查询
            logger.warning("Query rewriting failed, using original only: %s", exc)
            return [original]

        # 去重（大小写不敏感）、去空、剔除与原始 query 完全相同的项，再截断。
        seen = {original.lower()}
        ordered: list[str] = [original]
        for variant in variants:
            text = str(variant or "").strip().strip('"').strip()
            if not text or len(text) > MAX_VARIANT_CHARS:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            ordered.append(text)
            if len(ordered) >= self.max_variants + 1:
                break
        if len(ordered) > 1:
            logger.debug("Rewrote query into %d variant(s): %s", len(ordered), ordered[1:])
        return ordered

    # ------------------------------------------------------------------ 内部实现
    def _rewrite_with_rule(self, query: str) -> list[str]:
        """规则改写：抽出实词拼成一条关键词式查询。

        Args:
            query: 原始查询。

        Returns:
            至多一条变体（关键词串）；抽不出实词时返回空列表。

        Raises:
            无。

        Note:
            规则模式只是"零成本兜底"，效果明显弱于 LLM 模式：它只能去掉疑问词与虚词，
            无法引入同义表达。
        """
        from src.core.text_tokenizer import tokenize

        tokens = tokenize(query, min_term_length=1)
        # 去掉常见疑问/虚词：它们进 BM25 只会拉低精度。
        stopwords = {
            "什么", "怎么", "如何", "为什么", "哪些", "哪个", "是否", "可以", "需要",
            "的", "了", "是", "在", "和", "与", "或", "吗", "呢", "啊",
        }
        keywords = [token for token in tokens if token.lower() not in stopwords]
        if not keywords:
            return []
        return [" ".join(keywords)]

    def _rewrite_with_llm(self, query: str) -> list[str]:
        """让 LLM 生成同义问法（带缓存）。

        Args:
            query: 原始查询。

        Returns:
            变体列表；缓存命中时直接返回。

        Raises:
            ValueError: LLM 未配置或返回内容不是合法 JSON 数组时。

        Note:
            严格解析：剥 Markdown 围栏 → ``json.loads`` → 校验是字符串数组；
            任一步不符就抛错，由调用方降级为"只用原始 query"。
        """
        cache_file = self._cache_path(query)
        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                variants = cached.get("variants")
                if isinstance(variants, list):
                    return [str(item) for item in variants]
            except (OSError, ValueError):
                pass  # 缓存坏了就当未命中

        llm = self._ensure_llm()
        if llm is None:
            raise ValueError("LLM client unavailable for query rewriting")

        prompt = _REWRITE_PROMPT.replace("{count}", str(self.max_variants)).replace(
            "{query}", query
        )
        response = llm.chat([_to_message(prompt)])
        raw = str(getattr(response, "content", "") or "").strip()
        variants = _parse_variants(raw)

        record_usage("rewrite", getattr(response, "model", None), getattr(response, "usage", None))
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps({"query": query, "variants": variants}, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.debug("Failed to cache query variants: %s", exc)
        return variants

    def _cache_path(self, query: str) -> Any:
        """计算缓存文件路径。

        Args:
            query: 原始查询。

        Returns:
            形如 ``<cache_dir>/<hash>.json`` 的路径。

        Raises:
            无。

        Note:
            哈希里带上 ``max_variants``：改配置后不会错误命中旧结果。
        """
        key = hashlib.sha256(f"{self.max_variants}|{query}".encode()).hexdigest()[:20]
        return self.cache_dir / f"{key}.json"

    def _ensure_llm(self) -> Any | None:
        """惰性创建 LLM 客户端。

        Args:
            无。

        Returns:
            LLM 客户端；创建失败返回 None。

        Raises:
            无。
        """
        if self._llm is not None:
            return self._llm
        if self._settings is None:
            return None
        try:
            from src.libs.llm import LLMFactory

            self._llm = LLMFactory.create(self._settings)
        except Exception as exc:  # noqa: BLE001 - 创建失败不影响主流程
            logger.warning("Failed to create LLM client for rewriting: %s", exc)
            return None
        return self._llm


def _parse_variants(raw: str) -> list[str]:
    """从模型输出中解析变体数组。

    Args:
        raw: 模型原始输出，可能带 Markdown 围栏或前后散文。

    Returns:
        字符串列表（可能为空）。

    Raises:
        ValueError: 找不到合法 JSON 数组时。

    Note:
        先尝试整段解析；失败再退化为"截取第一个 [ 到最后一个 ]"，兼容模型多写一句解释。
    """
    text = raw.strip()
    if text.startswith("```"):
        # 去掉 ```json ... ``` 围栏
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    candidates = [text]
    start, end = text.find("["), text.rfind("]")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, list):
            return [str(item) for item in parsed if isinstance(item, (str, int, float))]
    raise ValueError(f"LLM did not return a JSON string array: {raw[:200]!r}")


def _to_message(prompt: str) -> Any:
    """把提示词包装成单条 user 消息。

    Args:
        prompt: 完整提示词。

    Returns:
        ``Message`` 实例；导入失败时退化为字符串。

    Raises:
        无。
    """
    try:
        from src.libs.llm.base_llm import Message

        return Message(role="user", content=prompt)
    except Exception:  # noqa: BLE001 - pragma: no cover
        return prompt
