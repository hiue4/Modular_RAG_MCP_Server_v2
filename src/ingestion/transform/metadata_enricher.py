"""Chunk 元数据增强器：规则三件套 + 可选 LLM 摘要/title/tags（Stage 4b）。

为什么存在这个模块
------------------
检索结果需要"一眼可读"的元信息：Dashboard 用 ``title`` 做卡片标题、用 ``summary``
做预览、用 ``tags`` 做过滤与展示；上层工具（``get_document_summary``）也依赖这些字段。
但绝大多数 chunk 只有正文——本模块先用**确定性规则**从正文里抽 title/summary/tags，
再可选地让 LLM 生成更贴近语义的版本。LLM 不可用时规则结果照常产出，字段永不为空，
因此所有下游消费方都可以无条件读取这三个键。

它在流水线中的位置
------------------
    ChunkRefiner -> List[Chunk] -> **MetadataEnricher** -> ImageCaptioner

设计原则：
- **规则兜底、LLM 增强**：规则先跑，LLM 只做"更好"，不做"唯一"。
- **字段永不缺失**：`title`/`summary`/`tags` 保证存在（哪怕是 "Untitled" / 空列表），
  避免 Dashboard 与 MCP 工具到处写 ``.get(..., "")``。
- **等长保序 + 单块隔离**：与 Refiner 同一契约，失败块给最小 metadata。
- **配置形态兼容**：``ingestion.metadata_enricher`` 可能是 dict，也可能被注入 dataclass。

注意事项：
- ``_llm_enrich`` 调用 ``llm.chat`` 时**有意不透传 trace**（规格 9.4.2）：本阶段
  自带 ``llm_enrich`` 埋点，透传会让 BaseLLM 侧再记一条重复阶段，Dashboard 面板会重。
- ``_load_prompt`` 在文件缺失时**抛 FileNotFoundError**（与 ChunkRefiner 返回 None 不同），
  该异常由单块兜底捕获并转成 ``enriched_by="error"``，不会中断整批。
"""

from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.core.settings import Settings, resolve_path
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk, Metadata
from src.ingestion.transform.base import BaseTransform
from src.libs.llm import LLMFactory, Message
from src.observability.logger import get_logger, log_progress, progress_step

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查期需要
    from src.libs.llm import BaseLLM

logger = get_logger(__name__)

# 默认 prompt 路径（相对仓库根）。
DEFAULT_PROMPT_PATH = "config/prompts/metadata_enrichment.txt"

# 与 Refiner 对齐的并度上限：同一套 LLM 配额，没必要更激进。
MAX_ENRICH_WORKERS = 5

# LLM 输入截断长度：过长会把成本推高且超出小模型的有效上下文，2000 字符足够判断主题。
LLM_INPUT_LIMIT = 2000

# Markdown 标题：1-6 个 # + 空格 + 标题正文。
_HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)

# 句末切分：在 . ! ? 之后的空白处断开（保留标点在句尾）。
_SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")

# 大写词组：RAG / API / MCP / HTTP-2 等（至少两个字符，避免把 "I" 当标签）。
_UPPERCASE_PATTERN = re.compile(r"\b[A-Z][A-Z0-9_-]{1,}\b")

# camelCase 标识符：vectorStore / hybridSearch 等。
_CAMEL_CASE_PATTERN = re.compile(r"\b[a-z]+(?:[A-Z][a-z0-9]*)+\b")

# snake_case 标识符：chunk_size / dense_retriever 等。
_SNAKE_CASE_PATTERN = re.compile(r"\b[a-z0-9]+(?:_[a-z0-9]+)+\b")

# Markdown 强调关键词：**粗体** / __粗体__ / *斜体* / _斜体_。
# 用零宽断言排除 ``**`` 与 ``__`` 被单星/单下划线分支截断的情况。
_EMPHASIS_PATTERN = re.compile(
    r"\*\*(.+?)\*\*|__(.+?)__|(?<!\*)\*([^*\n]+)\*(?!\*)|(?<!_)_([^_\n]+)_(?!_)"
)

# LLM 三行输出格式的解析器（与 9.9.2 模板逐字对应）。
_TITLE_PATTERN = re.compile(r"Title:\s*(.+?)(?:\n|$)")
_SUMMARY_PATTERN = re.compile(r"Summary:\s*(.+?)(?:\n(?:Tags:|$))", re.DOTALL)
_TAGS_PATTERN = re.compile(r"Tags:\s*(.+?)(?:\n|$)")


class MetadataEnricher(BaseTransform):
    """为每个 chunk 注入 ``title`` / ``summary`` / ``tags``。

    Attributes:
        _use_llm: 是否启用 LLM 增强；初始化失败会降级为 False。
        _prompt_path: prompt 模板路径（相对仓库根）。
        _llm: 懒加载的文本 LLM；未启用/失败时为 None。
        _llm_initialized: 是否已尝试初始化 LLM。
        _prompt: 缓存的 prompt 模板。
        _init_lock: 保护懒加载的锁。

    Example:
        >>> enricher = MetadataEnricher(settings)  # doctest: +SKIP
        >>> enriched = enricher.transform(chunks, trace)  # doctest: +SKIP
        >>> enriched[0].metadata["title"]  # doctest: +SKIP
        '检索增强生成简介'

    Note:
        ``enriched_by`` 取值 ``"llm"`` / ``"rule"`` / ``"error"``；
        LLM 失败回退规则时写 ``enrich_fallback_reason="llm_failed"``。
    """

    def __init__(self, settings: Settings) -> None:
        """读取配置并初始化懒加载状态（不创建 LLM、不读 prompt 文件）。

        Args:
            settings: 全量配置。

        Returns:
            None。

        Raises:
            无。配置形态不合法时按"未启用 LLM"处理。
        """
        # Step 1: 基类保存配置引用。
        super().__init__(settings)

        # Step 2: 解析配置（dict / dataclass 双形态）。
        self._use_llm, self._prompt_path = self._read_config(settings)

        # Step 3: 懒加载状态 + 锁；prompt 与 LLM 都在首次使用时才真正初始化。
        self._llm: BaseLLM | None = None
        self._llm_initialized: bool = False
        self._prompt: str | None = None
        self._init_lock = threading.Lock()

    @staticmethod
    def _read_config(settings: Settings) -> tuple[bool, str]:
        """解析 ``use_llm`` 与 ``prompt_path``（兼容 dict / dataclass 形态）。

        Args:
            settings: 全量配置对象。

        Returns:
            ``(use_llm, prompt_path)``；缺省 ``(False, DEFAULT_PROMPT_PATH)``。

        Raises:
            无。
        """
        # Step 1: 没有 ingestion 段就无法读取子配置。
        if settings.ingestion is None:
            return False, DEFAULT_PROMPT_PATH

        # Step 2: 取子配置；None 视为未启用。
        raw = getattr(settings.ingestion, "metadata_enricher", None)
        if raw is None:
            return False, DEFAULT_PROMPT_PATH

        # Step 3: dict 形态（settings.yaml 的常规形态）。
        if isinstance(raw, dict):
            return (
                bool(raw.get("use_llm", False)),
                str(raw.get("prompt_path") or DEFAULT_PROMPT_PATH),
            )

        # Step 4: 对象形态（测试/依赖注入时可能传 dataclass）。
        return (
            bool(getattr(raw, "use_llm", False)),
            str(getattr(raw, "prompt_path", None) or DEFAULT_PROMPT_PATH),
        )

    @property
    def llm(self) -> BaseLLM | None:
        """懒加载文本 LLM；初始化失败时永久降级为规则模式。

        Args:
            无。

        Returns:
            LLM 客户端或 None。

        Raises:
            无。工厂异常被捕获并降级。
        """
        # Step 1: 未启用时直接返回，避免任何网络/Key 检查副作用。
        if not self._use_llm:
            return None

        # Step 2: 已初始化则复用；仍在初始化中（flag 已置但 ``_llm`` 尚未写入）时必须
        # 继续走锁，否则并行首块会拿到 None 并误判为"LLM 不可用"。
        if self._llm_initialized and self._llm is not None:
            return self._llm

        # Step 3: 锁 + 双重检查，避免并行首块重复建客户端。
        with self._init_lock:
            if self._llm_initialized:
                return self._llm
            self._llm_initialized = True
            try:
                self._llm = LLMFactory.create(self._settings)
            except Exception as exc:  # noqa: BLE001 - 任何工厂异常都必须降级
                logger.warning(
                    "MetadataEnricher LLM init failed, falling back to rules: %s", exc
                )
                self._use_llm = False
                self._llm = None
            return self._llm

    def transform(
        self, chunks: list[Chunk], trace: TraceContext | None = None
    ) -> list[Chunk]:
        """为一批 chunk 增强元数据。

        Args:
            chunks: 输入块列表。
            trace: 可选链路追踪上下文；写一条 ``metadata_enricher`` 记录。

        Returns:
            与输入等长、保序的 Chunk 列表；metadata 追加 ``title`` / ``summary`` /
            ``tags`` / ``enriched_by``。

        Raises:
            无。单块异常兜底为最小 metadata。
        """
        # Step 1: 空输入直接返回。
        if not chunks:
            return []

        # Step 2: 本轮是否走 LLM（property 可能因初始化失败而降级）。
        use_llm = self._use_llm and self.llm is not None

        # Step 3: 并行只在确有 LLM 调用且块数 > 1 时启用。
        parallel = use_llm and len(chunks) > 1
        max_workers = min(MAX_ENRICH_WORKERS, len(chunks))
        started = time.monotonic()

        # Step 4: 结果列表先复制输入，保证任何路径都不会少元素。
        enriched: list[Chunk] = list(chunks)
        logger.info(
            "MetadataEnricher: enriching %d chunk(s) (use_llm=%s, parallel=%s, workers=%d)",
            len(chunks),
            use_llm,
            parallel,
            max_workers if parallel else 1,
        )
        step = progress_step(len(chunks))
        completed = 0

        if parallel:
            # Step 5a: 并行调用 LLM；异常按索引兜底为最小 metadata。
            with ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="metadata-enricher"
            ) as pool:
                future_to_index = {
                    pool.submit(self._enrich_single, chunk, True, False, trace): index
                    for index, chunk in enumerate(chunks)
                }
                for future in as_completed(future_to_index):
                    index = future_to_index[future]
                    try:
                        enriched[index] = future.result()
                    except Exception as exc:  # noqa: BLE001 - 线程兜底：不中断整批
                        logger.error(
                            "MetadataEnricher worker failed for index %d: %s", index, exc
                        )
                        enriched[index] = self._error_chunk(chunks[index], exc)
                    # 每约 10% 打一行进度，长文档也能在日志里看到推进。
                    completed += 1
                    if completed % step == 0 or completed == len(chunks):
                        log_progress(logger, "enriching", completed, len(chunks))
        else:
            # Step 5b: 串行路径（未启用 LLM 或只有一个块）。
            for index, chunk in enumerate(chunks):
                enriched[index] = self._enrich_single(chunk, use_llm, True, trace)
                completed += 1
                if completed % step == 0 or completed == len(chunks):
                    log_progress(logger, "enriching", completed, len(chunks))

        # Step 6: 统计并写 trace——Dashboard 的 "Refined / Enriched" 计数来自这里。
        total = len(enriched)
        llm_count = sum(1 for chunk in enriched if chunk.metadata.get("enriched_by") == "llm")
        rule_count = sum(1 for chunk in enriched if chunk.metadata.get("enriched_by") == "rule")
        error_count = sum(1 for chunk in enriched if chunk.metadata.get("enriched_by") == "error")
        # fallback 计"本轮确实尝试过 LLM、但最终回退规则"的块；未启用 LLM 时为 0。
        fallback_count = (
            sum(1 for chunk in enriched if chunk.metadata.get("enriched_by") == "rule")
            if use_llm
            else 0
        )
        payload: dict[str, Any] = {
            "total_chunks": total,
            "success_count": total - error_count,
            "llm_enhanced_count": llm_count,
            "fallback_count": fallback_count,
            "use_llm": use_llm,
            "parallel": parallel,
        }
        if parallel:
            payload["max_workers"] = max_workers
        if trace is not None:
            trace.record_stage(
                "metadata_enricher", payload, elapsed_ms=(time.monotonic() - started) * 1000.0
            )

        # Step 7: 结构化日志（rule + llm + error 应等于 total；INFO 便于运行档案回看）。
        logger.info(
            "MetadataEnricher done: total=%d llm=%d rule=%d error=%d elapsed=%.1fs",
            total,
            llm_count,
            rule_count,
            error_count,
            time.monotonic() - started,
        )
        return enriched

    def _enrich_single(
        self,
        chunk: Chunk,
        enable_llm: bool,
        serial: bool,
        trace: TraceContext | None = None,
    ) -> Chunk:
        """增强单个 chunk 的元数据（规则先行，LLM 可选）。

        Args:
            chunk: 输入块。
            enable_llm: 本轮是否允许调用 LLM。
            serial: 是否串行路径（保留参数以与 Refiner 形态一致，当前不影响字段）。
            trace: 可选链路追踪上下文，供 ``_llm_enrich`` 写 ``llm_enrich`` 埋点。

        Returns:
            新 Chunk：正文与定位字段不变，metadata 合并增强字段。

        Raises:
            无。任何异常都返回最小 metadata 的块。
        """
        try:
            # Step 1: 规则三件套必跑——保证任何情况下字段都存在。
            rule_metadata = self._rule_based_enrich(chunk.text)
            enriched_by = "rule"
            enriched = rule_metadata
            fallback_reason: str | None = None

            # Step 2: 启用 LLM 时尝试覆盖；只有返回有效 dict 才采用。
            if enable_llm:
                llm_metadata = self._llm_enrich(chunk.text, trace=trace)
                if llm_metadata:
                    enriched = llm_metadata
                    enriched_by = "llm"
                else:
                    logger.debug(
                        "MetadataEnricher LLM failed for %s, using rule metadata", chunk.id
                    )
                    fallback_reason = "llm_failed"

            # Step 3: 合并元数据——原字段优先级最低，增强字段覆盖，最后强制标记来源。
            metadata: Metadata = {**chunk.metadata, **enriched, "enriched_by": enriched_by}
            if fallback_reason is not None:
                metadata["enrich_fallback_reason"] = fallback_reason

            # Step 4: 新建 Chunk，保留全部定位字段。
            return Chunk(
                id=chunk.id,
                text=chunk.text,
                metadata=metadata,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                source_ref=chunk.source_ref,
            )
        except Exception as exc:  # noqa: BLE001 - 单块失败不中断
            # Step 5: 兜底——即使 enrichment 全失败，下游仍能读到 title/summary/tags。
            logger.error("MetadataEnricher failed for chunk %s: %s", chunk.id, exc)
            return self._error_chunk(chunk, exc)

    @staticmethod
    def _error_chunk(chunk: Chunk, exc: Exception) -> Chunk:
        """构造"增强失败"的最小元数据块。

        Args:
            chunk: 原始块。
            exc: 捕获到的异常。

        Returns:
            新 Chunk：metadata 追加 ``title="Untitled"`` / ``summary``（正文前 100 字符）/
            ``tags=[]`` / ``enriched_by="error"`` / ``enrich_error``。

        Raises:
            无。
        """
        # Step 1: 最小可用 metadata；summary 保留正文开头，Dashboard 仍可预览。
        text = chunk.text or ""
        metadata: Metadata = {
            **chunk.metadata,
            "title": "Untitled",
            "summary": f"{text[:100]}..." if text else "",
            "tags": [],
            "enriched_by": "error",
            "enrich_error": str(exc),
        }
        # Step 2: 复制定位字段，维持 chunk id 与输入一一对应。
        return Chunk(
            id=chunk.id,
            text=chunk.text,
            metadata=metadata,
            start_offset=chunk.start_offset,
            end_offset=chunk.end_offset,
            source_ref=chunk.source_ref,
        )

    def _rule_based_enrich(self, text: str) -> dict[str, Any]:
        """用确定性规则抽取 title / summary / tags。

        Args:
            text: 块正文。

        Returns:
            ``{"title": str, "summary": str, "tags": list[str]}``，任何输入都返回完整三键。

        Raises:
            无。

        Note:
            三个规则互不依赖，可以独立演进；这里的顺序只是"规则优先级"的体现。
        """
        # Step 1: 三件套逐项计算；每个函数内部自带空文本兜底。
        return {
            "title": self._extract_title(text),
            "summary": self._extract_summary(text),
            "tags": self._extract_tags(text),
        }

    def _extract_title(self, text: str) -> str:
        """按优先级抽取标题：Markdown 标题 → 首行 → 首句 → 前 100 字符。

        Args:
            text: 块正文。

        Returns:
            标题字符串；空文本返回 ``"Untitled"``。

        Raises:
            无。
        """
        # Step 1: 空文本没有可抽取内容，返回固定占位。
        if not text or not text.strip():
            return "Untitled"

        # Step 2: 首选 Markdown 标题——作者显式写的标题语义最强。
        heading_match = _HEADING_PATTERN.search(text)
        if heading_match:
            heading = heading_match.group(1).strip()
            if heading:
                return heading

        # Step 3: 次选首行——但要求够短且不是句子结尾，否则说明它是一段正文而非标题。
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        if lines:
            first_line = lines[0]
            if len(first_line) <= 100 and not first_line.endswith((".", ",", ";")):
                return first_line

        # Step 4: 再次选首句（≤150 字符），覆盖"首行太长"的情况。
        sentences = [part.strip() for part in _SENTENCE_PATTERN.split(text.strip()) if part.strip()]
        if sentences and len(sentences[0]) <= 150:
            return sentences[0]

        # Step 5: 兜底取前 100 字符——保证 title 永远非空。
        return text.strip()[:100]

    def _extract_summary(self, text: str, max_sentences: int = 3) -> str:
        """抽取前若干句作为摘要，并限制总长度 500 字符。

        Args:
            text: 块正文。
            max_sentences: 最多取几句，默认 3。

        Returns:
            摘要字符串；空文本返回空串；超长时截断到 497 字符 + ``"..."``。

        Raises:
            无。
        """
        # Step 1: 空文本直接返回。
        if not text or not text.strip():
            return ""

        # Step 2: 按句末标点切句（保留标点），过滤空白片段。
        sentences = [part.strip() for part in _SENTENCE_PATTERN.split(text.strip()) if part.strip()]

        # Step 3: 取前 N 句拼接；中文句号不在正则字符集里，因此中文通常得到整段，
        # 这属于规格给定的边界行为（不额外引入中文分句规则）。
        summary = " ".join(sentences[:max_sentences])

        # Step 4: 长度上限 500；用 497 + "..." 保证总长恰好不超过 500。
        if len(summary) > 500:
            summary = summary[:497] + "..."
        return summary

    def _extract_tags(self, text: str, max_tags: int = 10) -> list[str]:
        """抽取标签：大写词组 + camel/snake 标识符 + Markdown 强调词，各取前 5。

        Args:
            text: 块正文。
            max_tags: 最终返回的标签上限，默认 10。

        Returns:
            去重、排序后的标签列表（可能为空）。

        Raises:
            无。

        Note:
            "各取前 5"是规格要求：三类信号权重相同，先各取 5 再合并排序，
            避免某一类（如强调词）多到把其它类型挤掉。
        """
        # Step 1: 空文本没有标签。
        if not text:
            return []

        # Step 2: 三类信号各取前 5，保持出现顺序（出现越早越可能是主题词）。
        uppercase_terms = _UPPERCASE_PATTERN.findall(text)[:5]
        camel_terms = _CAMEL_CASE_PATTERN.findall(text)[:5]
        snake_terms = _SNAKE_CASE_PATTERN.findall(text)[:5]

        # Step 3: 强调词的正则有四个捕获组（** / __ / * / _），取非空的那一组。
        emphasis_terms: list[str] = []
        for match in _EMPHASIS_PATTERN.finditer(text):
            term = next((group for group in match.groups() if group), "").strip()
            if term:
                emphasis_terms.append(term)
            if len(emphasis_terms) >= 5:
                break

        # Step 4: 合并、按大小写不敏感去重（保留首次出现的形式）。
        seen: set[str] = set()
        merged: list[str] = []
        for term in [*uppercase_terms, *camel_terms, *snake_terms, *emphasis_terms]:
            normalized = term.strip()
            key = normalized.lower()
            if normalized and key not in seen:
                seen.add(key)
                merged.append(normalized)

        # Step 5: 排序后截断——排序让标签顺序稳定，便于测试与 Dashboard 对比。
        merged.sort(key=str.lower)
        return merged[:max_tags]

    def _llm_enrich(self, text: str, trace: TraceContext | None = None) -> dict[str, Any] | None:
        """调用 LLM 生成 title / summary / tags。

        Args:
            text: 块正文；送模型前截断到 2000 字符。
            trace: 可选链路追踪上下文，仅用于本阶段 ``llm_enrich`` 埋点。

        Returns:
            ``{"title", "summary", "tags"}``；调用失败、响应为空或解析失败时返回 None。

        Raises:
            FileNotFoundError: prompt 文件不存在时（由 ``_load_prompt`` 抛出，
                规格要求与 Refiner 的"返回 None"不同；单块兜底会把它转成 error 元数据）。

        Note:
            ``llm.chat`` **不透传 trace**（规格 9.4.2 的有意设计）：本方法自己记录
            ``llm_enrich``，若再透传会让底层的每次 chat 都追加一条阶段记录。
        """
        # Step 0: 熔断检查——余额不足已触发熔断时直接跳过，不再发请求。
        from src.core import llm_guard

        if llm_guard.is_open():
            return None

        # Step 1: 加载模板；缺失时按规格直接抛错（由上层兜底）。
        template = self._load_prompt()

        # Step 2: 用 str.replace 填充，正文含花括号也安全；长文本先截断控制成本。
        prompt = template.replace("{chunk_text}", text[:LLM_INPUT_LIMIT])

        # Step 3: 单条 user 消息。
        messages = [Message(role="user", content=prompt)]

        # Step 4: 调用 LLM（无 trace 透传）；失败只记录埋点并返回 None。
        try:
            response = self.llm.chat(messages) if self.llm is not None else None
        except Exception as exc:  # noqa: BLE001 - LLM 故障回退规则
            if llm_guard.note_failure(exc):
                logger.error(
                    "LLM balance exhausted; disabling LLM calls for the rest of this file (%s)",
                    llm_guard.status_text(),
                )
            logger.warning("MetadataEnricher LLM call failed: %s", exc)
            if trace is not None:
                trace.record_stage("llm_enrich", {"success": False, "error": str(exc)})
            return None

        # Step 4a: 成功调用清零连续失败计数。
        llm_guard.note_success()

        # 记录真实 token 用量（用于费用对账）；失败/空响应不计。
        from src.observability.usage import record_usage

        record_usage(
            "enrich",
            getattr(response, "model", None),
            getattr(response, "usage", None),
        )

        # Step 5: 取正文；空响应视为失败。
        content = getattr(response, "content", None) if response is not None else None
        if not isinstance(content, str) or not content.strip():
            if trace is not None:
                trace.record_stage(
                    "llm_enrich", {"success": False, "error": "empty_response"}
                )
            return None

        # Step 6: 解析固定三行格式；解析结果总是包含三个键（含兜底），因此直接返回。
        parsed = self._parse_llm_response(content)
        if trace is not None:
            trace.record_stage(
                "llm_enrich", {"success": True, "response_length": len(content)}
            )
        return parsed

    def _parse_llm_response(self, response: str) -> dict[str, Any]:
        """解析 LLM 的固定三行输出（Title / Summary / Tags）。

        Args:
            response: LLM 原始响应文本。

        Returns:
            ``{"title": str, "summary": str, "tags": list[str]}``：
            title 缺失时 ``"Untitled"``；summary 缺失时取响应前 500 字符兜底；
            tags 按逗号拆分并去空白。

        Raises:
            无。任何格式偏差都走兜底。
        """
        # Step 1: 逐字段正则匹配；DOTALL 让 Summary 可以跨行直到 Tags 行。
        title_match = _TITLE_PATTERN.search(response)
        summary_match = _SUMMARY_PATTERN.search(response)
        tags_match = _TAGS_PATTERN.search(response)

        # Step 2: title 兜底——Dashboard 卡片标题不能为空。
        title = title_match.group(1).strip() if title_match else ""
        if not title:
            title = "Untitled"

        # Step 3: summary 兜底——宁可回显响应片段，也不要空摘要。
        summary = summary_match.group(1).strip() if summary_match else ""
        if not summary:
            summary = response.strip()[:500]

        # Step 4: tags 按逗号拆分；没有 Tags 行时返回空列表。
        tags: list[str] = []
        if tags_match:
            tags = [tag.strip() for tag in tags_match.group(1).split(",") if tag.strip()]

        # Step 5: 统一返回三键，调用方无需再判空。
        return {"title": title, "summary": summary, "tags": tags}

    def _load_prompt(self) -> str:
        """加载并缓存 metadata enrichment 模板。

        Args:
            无。

        Returns:
            模板文本。

        Raises:
            FileNotFoundError: 模板文件不存在时（规格 9.4.2 明确要求抛出）。

        Note:
            与 ChunkRefiner 不同，Enricher 的模板是**必需**的：没有它就无法组织
            "三行输出"的指令，与其静默降级，不如让单块兜底显式标记错误。
        """
        # Step 1: 已加载则复用缓存。
        if self._prompt is not None:
            return self._prompt

        # Step 2: 解析路径并校验存在性；不存在直接抛 FileNotFoundError。
        prompt_path: Path = resolve_path(self._prompt_path)
        if not prompt_path.is_file():
            raise FileNotFoundError(f"MetadataEnricher prompt not found: {prompt_path}")

        # Step 3: utf-8 读取并缓存；读取失败按 OSError 原样上抛（同样由单块兜底）。
        self._prompt = prompt_path.read_text(encoding="utf-8")
        return self._prompt
