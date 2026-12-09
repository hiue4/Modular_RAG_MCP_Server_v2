"""上下文感知分块（Contextual Retrieval）：给每个 chunk 前置一句"它在文档中的位置"。

为什么需要
----------
纯切分会丢失上下文：一个 700 字符的块可能只写"状态转移方程如下"，读者（以及
embedding 模型）不知道它讲的是哪道题、哪一章。业界做法（Anthropic Contextual
Retrieval）是：为每个块生成一小段说明，把它拼在块正文前面**再送去向量化与建索引**。

收益来自两处：
- 向量化时，前缀把"这段属于动态规划的完全背包问题"这类信息编码进向量；
- BM25 建索引时，前缀里的术语也会被分词，扩大词面命中面。

三种模式
--------
``off``   不处理（默认），零成本零改动。
``rule``  纯规则：用文档标题 + 章节/邻居线索拼一句模板前缀，**零 LLM 调用**。
``llm``   调 LLM 生成一句不超过 50 字的中文说明；结果按内容哈希缓存，重跑不重复付费。

成本与安全
----------
- LLM 模式每个 chunk 一次调用，成本约 ¥0.001–0.003/块；用 ``--collection`` 全量摄取前
  请先小样本试跑；
- 生成失败（超时/限流/空返回）自动回退 ``rule`` 前缀，**绝不阻断摄取**；
- 前缀长度硬限制（默认 120 字符），避免把块撑大又触发 embedding 上限。

注意事项：
- 前缀会改变 ``chunk.text``，因此**已入库的块不会自动获得前缀**——需要重新摄取或做
  一次回填实验（见 ``scripts/experiment_contextual.py``）；
- ``chunk.id`` 在切分阶段就已确定，本阶段只改正文与 metadata，不影响 ID 稳定性。
"""

from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.core.settings import resolve_path
from src.core.types import Chunk
from src.observability.logger import get_logger
from src.observability.usage import record_usage

if TYPE_CHECKING:
    from src.core.settings import Settings

logger = get_logger(__name__)

# 前缀最大长度（字符）：够说清"这属于哪一章、讲什么"，又不至于把块撑大。
MAX_PREFIX_CHARS = 120

# 默认并发数：与 ImageCaptioner 对齐，避免一次性打爆限流。
DEFAULT_MAX_WORKERS = 3

# 缓存目录（已 gitignore）。
DEFAULT_CACHE_DIR = "data/cache/contextual"

# 去掉正文里的图片占位符，避免它干扰前缀生成（前缀应描述语义，不是图片编号）。
_IMAGE_PLACEHOLDER = re.compile(r"\[IMAGE:\s*[^\]]+\]")

_LLM_PROMPT = """下面是一份技术文档中的一个片段。请用**一句不超过 50 字的中文**说明：
这个片段在讲什么主题、属于文档的哪个部分。

要求：
1. 只描述主题与位置，不要复述正文，不要评价；
2. 不要出现"这个片段""本文"等指代，直接陈述；
3. 只输出这一句话，不要引号、不要编号。

文档标题：{title}
{prev_block}当前片段：
{text}
{next_block}说明："""


class Contextualizer:
    """为 chunk 生成并前置上下文前缀（可关闭、可回退）。

    Attributes:
        enabled: 是否启用；关闭时 ``transform`` 原样返回。
        mode: 生效模式，``rule`` 或 ``llm``。
        max_prefix_chars: 前缀最大字符数。
        max_workers: LLM 模式并发数。
        cache_dir: LLM 结果缓存目录。

    Example:
        >>> contextualizer = Contextualizer(settings)  # doctest: +SKIP
        >>> chunks = contextualizer.transform(chunks, title="动态规划")  # doctest: +SKIP

    Note:
        构造期不联网：LLM 客户端在首次真正调用时才创建，单元测试可注入假客户端。
    """

    def __init__(self, settings: Settings | None = None, *, llm: Any | None = None) -> None:
        """读取 ``ingestion.contextual_retrieval`` 配置。

        Args:
            settings: 全量配置；None 时视为关闭（便于测试直接构造）。
            llm: 可注入的 LLM 客户端（测试通道）；None 时按配置懒创建。

        Returns:
            None。

        Raises:
            ValueError: 配置项类型非法（如 ``max_prefix_chars`` 非正整数）时。

        Note:
            配置段缺失等价于 ``enabled: false``：老配置升级后行为不变。
        """
        config: dict[str, Any] = {}
        if settings is not None and settings.ingestion is not None:
            raw = settings.ingestion.contextual_retrieval
            if isinstance(raw, dict):
                config = raw

        # Step 1: 开关与模式。mode 缺省跟随 enabled：开了默认用 rule（零成本、可预期）。
        self.enabled: bool = bool(config.get("enabled", False))
        mode = str(config.get("mode", "rule") or "rule").strip().lower()
        self.mode: str = mode if mode in {"rule", "llm"} else "rule"

        # Step 2: 长度上限与并发数校验——非法值属于配置错误，构造期就报。
        max_chars = config.get("max_prefix_chars", MAX_PREFIX_CHARS)
        if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars <= 0:
            raise ValueError("contextual_retrieval.max_prefix_chars must be a positive integer")
        self.max_prefix_chars: int = max_chars

        workers = config.get("max_workers", DEFAULT_MAX_WORKERS)
        if not isinstance(workers, int) or isinstance(workers, bool) or workers <= 0:
            raise ValueError("contextual_retrieval.max_workers must be a positive integer")
        self.max_workers: int = workers

        # Step 3: 缓存目录；LLM 模式下每个块的结果按内容哈希落盘，重跑不重复付费。
        cache_dir = str(config.get("cache_dir") or DEFAULT_CACHE_DIR)
        self.cache_dir: Path = resolve_path(cache_dir)

        # Step 4: LLM 客户端推迟到首次使用（构造期零网络）。
        self._settings = settings
        self._llm = llm

    # ------------------------------------------------------------------ 公开接口
    def transform(
        self,
        chunks: list[Chunk],
        title: str | None = None,
        trace: Any | None = None,
    ) -> list[Chunk]:
        """为每个 chunk 生成前缀并拼到正文最前面（就地修改并返回同一列表）。

        Args:
            chunks: 待处理的块列表（顺序即文档顺序，用于取前后邻居）。
            title: 文档标题；None 时退化为"未命名文档"。
            trace: 可选 TraceContext，用于记录一条统计。

        Returns:
            处理后的 ``chunks``（与入参同一对象，便于流水线链式调用）。

        Raises:
            无。任何单块失败都回退 ``rule`` 前缀，不中断整体。

        Note:
            已带前缀的块（``metadata["context_prefix"]`` 存在）会被跳过，保证幂等。
        """
        if not self.enabled or not chunks:
            return chunks

        document_title = (title or "").strip() or "未命名文档"
        started_mode = self.mode
        logger.info(
            "Contextualizer: prefixing %d chunk(s) | mode=%s | title=%s",
            len(chunks),
            started_mode,
            document_title[:40],
        )

        prefixes: list[str] = []
        if self.mode == "llm":
            prefixes = self._generate_with_llm(chunks, document_title)
        else:
            prefixes = [
                self._rule_prefix(chunk, index, len(chunks), document_title)
                for index, chunk in enumerate(chunks)
            ]

        applied = 0
        for chunk, prefix in zip(chunks, prefixes):
            if not prefix:
                continue
            if chunk.metadata.get("context_prefix"):
                continue
            clean = self._clip(prefix)
            chunk.metadata["context_prefix"] = clean
            chunk.metadata["contextualized_by"] = self.mode
            chunk.text = f"{clean}\n\n{chunk.text}"
            applied += 1

        logger.info(
            "Contextualizer done: %d/%d chunk(s) prefixed (mode=%s)",
            applied,
            len(chunks),
            started_mode,
        )
        if trace is not None:
            try:
                trace.record_stage(
                    "contextualize",
                    {"mode": started_mode, "prefixed": applied, "total": len(chunks)},
                )
            except Exception as exc:  # noqa: BLE001 - trace 是旁路，不能影响主流程
                logger.debug("Failed to record contextualize trace: %s", exc)
        return chunks

    # ------------------------------------------------------------------ 前缀生成
    def _rule_prefix(self, chunk: Chunk, index: int, total: int, title: str) -> str:
        """用规则拼一句前缀（零成本、确定性）。

        Args:
            chunk: 当前块。
            index: 块在文档内的 0 基序号。
            total: 文档总块数。
            title: 文档标题。

        Returns:
            形如 ``"文档《动态规划》第 12/263 块，主要讲：<首句摘要>"`` 的前缀。

        Raises:
            无。

        Note:
            摘取正文首句（到第一个句号/换行为止）作为主题线索；取不到则只写位置。
        """
        position = f"文档《{title}》第 {index + 1}/{total} 块"
        first_line = _IMAGE_PLACEHOLDER.sub(" ", chunk.text.split("\n", 1)[0]).strip()
        topic = re.split(r"[。！？.!?]", first_line, maxsplit=1)[0].strip()
        if topic:
            return f"{position}，主题：{topic[:60]}"
        return f"{position}"

    def _generate_with_llm(self, chunks: list[Chunk], title: str) -> list[str]:
        """并发调用 LLM 生成前缀，失败回退规则前缀。

        Args:
            chunks: 待处理块列表。
            title: 文档标题。

        Returns:
            与 ``chunks`` 等长的前缀列表（可能含空串表示放弃）。

        Raises:
            无。LLM 不可用时整体回退 ``rule``（记 warning）。

        Note:
            缓存命中不发起任何网络请求；缓存键只与"标题 + 当前块 + 前后邻居"有关，
            因此同一文档重复摄取不会重复付费。
        """
        llm = self._ensure_llm()
        if llm is None:
            logger.warning("Contextualizer: LLM unavailable, falling back to rule mode")
            self.mode = "rule"
            return [
                self._rule_prefix(chunk, index, len(chunks), title)
                for index, chunk in enumerate(chunks)
            ]

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        results: list[str] = [""] * len(chunks)

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._generate_one, llm, chunks, index, title): index
                for index in range(len(chunks))
            }
            done = 0
            for future in as_completed(futures):
                index = futures[future]
                try:
                    results[index] = future.result()
                except Exception as exc:  # noqa: BLE001 - 单块失败回退规则前缀
                    logger.warning("Context generation failed for chunk %d: %s", index, exc)
                    results[index] = self._rule_prefix(chunks[index], index, len(chunks), title)
                done += 1
                if done % 20 == 0 or done == len(chunks):
                    logger.info("[progress] contextualizing %d/%d", done, len(chunks))
        return results

    def _generate_one(self, llm: Any, chunks: list[Chunk], index: int, title: str) -> str:
        """为单个块生成前缀（先查缓存）。

        Args:
            llm: 已构造的 LLM 客户端。
            chunks: 全部块（用于取邻居）。
            index: 目标块下标。
            title: 文档标题。

        Returns:
            前缀文本；缓存命中直接返回。

        Raises:
            Exception: LLM 调用失败时向上抛，由调用方回退。

        Note:
            邻居只取前后各 200 字符：足够让模型判断"这一段在讲什么"，又控制输入成本。
        """
        chunk = chunks[index]
        prev_text = _IMAGE_PLACEHOLDER.sub(" ", chunks[index - 1].text)[:200] if index > 0 else ""
        next_text = (
            _IMAGE_PLACEHOLDER.sub(" ", chunks[index + 1].text)[:200]
            if index + 1 < len(chunks)
            else ""
        )
        cache_key = hashlib.sha256(
            f"{title}|{chunk.text[:400]}|{prev_text}|{next_text}".encode()
        ).hexdigest()[:20]
        cache_file = self.cache_dir / f"{cache_key}.json"

        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                value = str(cached.get("prefix", "")).strip()
                if value:
                    return value
            except (OSError, ValueError):
                pass  # 缓存坏了就当未命中，重新生成

        prompt = _LLM_PROMPT.format(
            title=title,
            prev_block=f"上一段：{prev_text}\n" if prev_text else "",
            text=_IMAGE_PLACEHOLDER.sub(" ", chunk.text)[:1500],
            next_block=f"下一段：{next_text}\n" if next_text else "",
        )
        response = llm.chat([_to_message(prompt)])
        prefix = str(getattr(response, "content", "") or "").strip().strip('"').strip()
        prefix = prefix.split("\n", 1)[0].strip()
        if not prefix:
            raise ValueError("LLM returned empty context prefix")

        record_usage("contextualize", getattr(response, "model", None), getattr(response, "usage", None))
        try:
            cache_file.write_text(json.dumps({"prefix": prefix}, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            logger.debug("Failed to cache context prefix: %s", exc)
        return prefix

    def _clip(self, text: str) -> str:
        """按上限裁剪前缀（超长时截断并加省略号）。

        Args:
            text: 原始前缀。

        Returns:
            不超过 ``max_prefix_chars`` 的前缀。

        Raises:
            无。
        """
        cleaned = text.strip()
        if len(cleaned) <= self.max_prefix_chars:
            return cleaned
        return cleaned[: self.max_prefix_chars - 1].rstrip() + "…"

    def _ensure_llm(self) -> Any | None:
        """惰性创建 LLM 客户端。

        Args:
            无。

        Returns:
            LLM 客户端；创建失败返回 None（由调用方回退规则模式）。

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
        except Exception as exc:  # noqa: BLE001 - 创建失败不应阻断摄取
            logger.warning("Contextualizer: failed to create LLM client: %s", exc)
            return None
        return self._llm


def _to_message(prompt: str) -> Any:
    """把提示词包装成单条 user 消息。

    Args:
        prompt: 完整提示词。

    Returns:
        ``Message`` 实例。

    Raises:
        无。导入失败时返回原始字符串（多数 LLM 实现也接受 str）。

    Note:
        延迟导入 ``Message``：避免 transform 层与 llm 层形成模块级循环依赖。
    """
    try:
        from src.libs.llm.base_llm import Message

        return Message(role="user", content=prompt)
    except Exception:  # noqa: BLE001 - pragma: no cover
        return prompt
