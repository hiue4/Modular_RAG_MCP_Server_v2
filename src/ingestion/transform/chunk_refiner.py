"""Chunk 清洗器：规则清洗 + 可选 LLM 精修（Stage 4a）。

为什么存在这个模块
------------------
PDF 经 MarkItDown 抽取后，正文里常残留页眉页脚、分页线、HTML 注释、多余空行，
以及被抽取工具拉平的代码块。这些噪声会污染 BM25 词频与稠密向量（"Page 3 of 12"
这类词在所有块里都出现，IDF 趋近于 0 却仍占 token 预算）。本模块用**确定性规则**
做第一次清洗，再可选地用 LLM 修掉规则处理不了的断行/乱码；LLM 不可用时规则结果
照常产出，流水线绝不因 LLM 故障而停摆。

它在流水线中的位置
------------------
    DocumentChunker -> List[Chunk] -> **ChunkRefiner** -> MetadataEnricher -> ImageCaptioner

设计原则：
- **规则永远先行**：即便启用了 LLM，也先跑规则清洗；LLM 输出为空/异常时回退规则结果。
- **禁止改写语义**：清洗只删噪声、不换说法（prompt 也如此要求），避免检索词表漂移。
- **单块隔离 + 等长保序**：一块失败只影响自己；并行结果按索引回填，顺序与输入一致。
- **懒加载**：LLM 客户端在第一次真正需要时才创建，测试/无网环境不产生副作用。

注意事项：
- 替换 prompt 占位符必须用 ``str.replace`` 而非 ``format``：chunk 正文里含 ``{``/``}``
  时 ``format`` 会抛 KeyError（这是线上踩过的坑，见规格 9.4.1）。
- 新建 Chunk 对象而不是原地改 text：trace 需要保留"清洗前"快照，且下游 Enricher
  可能并发读取同一批对象。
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
from src.core.types import Chunk
from src.ingestion.transform.base import BaseTransform
from src.libs.llm import LLMFactory, Message
from src.observability.logger import get_logger, log_progress, progress_step

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查期需要，避免运行期硬耦合
    from src.libs.llm import BaseLLM

logger = get_logger(__name__)

# Refiner 的默认 prompt 文件（相对仓库根，经 resolve_path 解析）。
DEFAULT_PROMPT_PATH = "config/prompts/chunk_refinement.txt"

# LLM 精修并行度上限：文本 LLM 的限流通常按并发计费，5 路是吞吐与稳定性的折中。
MAX_REFINE_WORKERS = 5

# Step ① 代码块：```...```（含可选语言标注），DOTALL 保证跨行匹配。
_CODE_BLOCK_PATTERN = re.compile(r"```.*?```", re.DOTALL)

# 代码块占位符：``__CODE_BLOCK_0__`` 形式，还原时按索引取回原文。
_CODE_PLACEHOLDER_PATTERN = re.compile(r"__CODE_BLOCK_(\d+)__")

# Step ② 页眉/页脚块：两条至少 10 个横线的分隔线之间，含页码/版权等关键词。
# 必须 DOTALL：页眉块通常跨多行；必须 IGNORECASE：Page/Confidential 大小写不定。
_HEADER_FOOTER_PATTERN = re.compile(
    r"─{10,}.*?(?:Page \d+|Footer|Section \d+|©|Confidential).*?─{10,}",
    re.IGNORECASE | re.DOTALL,
)

# Step ② 残余分隔线：页眉被删后留下的孤立长横线。
_SEPARATOR_PATTERN = re.compile(r"─{10,}")

# Step ③ HTML 注释：<!-- ... -->，抽取工具偶尔会把模板注释带进来。
_HTML_COMMENT_PATTERN = re.compile(r"<!--.*?-->", re.DOTALL)

# Step ④ HTML 标签：只删标签、保留标签内文本（如 <b>重点</b> -> 重点）。
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")

# Step ⑤ 空格与换行压缩：多空格折叠为一个，3 个以上换行折叠为段落空行。
_MULTI_SPACE_PATTERN = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")


class ChunkRefiner(BaseTransform):
    """规则清洗 + 可选 LLM 精修的 chunk 清洗器。

    Attributes:
        _use_llm: 是否启用 LLM 精修；LLM 初始化失败会被降级为 False。
        _prompt_path: prompt 模板路径（相对仓库根）。
        _llm: 懒加载的文本 LLM 客户端；未启用/初始化失败时为 None。
        _llm_initialized: LLM 是否已尝试初始化（避免每次 transform 重复失败重试）。
        _prompt: 已加载的 prompt 模板；None 表示缺失/不可用。
        _prompt_loaded: prompt 是否已尝试加载。
        _init_lock: 保护 LLM/prompt 懒加载的锁（并行线程可能同时触发首次加载）。

    Example:
        >>> refiner = ChunkRefiner(settings)  # doctest: +SKIP
        >>> refined = refiner.transform(chunks, trace)  # doctest: +SKIP
        >>> len(refined) == len(chunks)  # doctest: +SKIP
        True

    Note:
        ``refined_by`` 取值：``"llm"`` / ``"rule"`` / ``"error"``。
        LLM 被启用但单块失败时还会写 ``refine_fallback_reason="llm_failed"``（仅串行路径，
        规格 9.4.1 明确要求如此），并行路径不写该键。
    """

    def __init__(self, settings: Settings) -> None:
        """读取配置并初始化懒加载状态（不创建 LLM）。

        Args:
            settings: 全量配置；``ingestion.chunk_refiner`` 可为 dict / dataclass / None。

        Returns:
            None。

        Raises:
            无。配置形态不合法时按"未启用 LLM"处理，保证摄取链路可用。
        """
        # Step 1: 交给基类保存配置引用。
        super().__init__(settings)

        # Step 2: 解析 use_llm / prompt_path；两种配置形态（dict 与 dataclass）都要兼容。
        self._use_llm, self._prompt_path = self._read_config(settings)

        # Step 3: 初始化懒加载状态——此时不碰网络，测试环境可安全构造。
        self._llm: BaseLLM | None = None
        self._llm_initialized: bool = False
        self._prompt: str | None = None
        self._prompt_loaded: bool = False
        # 并行 transform 的首块可能由多个线程同时进入 llm property，必须加锁防重复建客户端。
        self._init_lock = threading.Lock()

    @staticmethod
    def _read_config(settings: Settings) -> tuple[bool, str]:
        """从配置中解析 ``use_llm`` 与 ``prompt_path``（兼容 dict / dataclass）。

        Args:
            settings: 全量配置对象。

        Returns:
            ``(use_llm, prompt_path)`` 二元组；缺省为 ``(False, DEFAULT_PROMPT_PATH)``。

        Raises:
            无。任何异常形态都退回安全默认值（仅规则清洗）。

        Note:
            ``Settings.ingestion.chunk_refiner`` 类型标注是 ``Dict``，但规格要求同时兼容
            "把子配置写成 dataclass" 的用法，所以这里用 getattr 兜底而不是下标访问。
        """
        # Step 1: ingestion 段缺失时无法读取子配置，按"关闭 LLM"处理。
        if settings.ingestion is None:
            return False, DEFAULT_PROMPT_PATH

        # Step 2: 取子配置；None 表示用户没写这一段，等价于关闭 LLM。
        raw = getattr(settings.ingestion, "chunk_refiner", None)
        if raw is None:
            return False, DEFAULT_PROMPT_PATH

        # Step 3: dict 形态——配置来自 settings.yaml，走 get 取值。
        if isinstance(raw, dict):
            use_llm = bool(raw.get("use_llm", False))
            prompt_path = str(raw.get("prompt_path") or DEFAULT_PROMPT_PATH)
            return use_llm, prompt_path

        # Step 4: 对象形态——按属性读取，缺属性时用默认值。
        use_llm = bool(getattr(raw, "use_llm", False))
        prompt_path = str(getattr(raw, "prompt_path", None) or DEFAULT_PROMPT_PATH)
        return use_llm, prompt_path

    @property
    def llm(self) -> BaseLLM | None:
        """懒加载文本 LLM（首次访问才创建；失败则永久降级为仅规则）。

        Args:
            无。

        Returns:
            LLM 客户端；未启用 LLM 或初始化失败时返回 None。

        Raises:
            无。初始化异常被捕获并降级——"LLM 不可用"不是摄取失败的理由。

        Note:
            只尝试一次：失败后 ``_use_llm`` 置 False，后续 transform 直接走规则路径，
            避免每个 chunk 都触发一次"缺 Key → 异常 → 日志"的噪声。
        """
        # Step 1: 未启用 LLM 时直接返回，绝不触发工厂创建（测试依赖这一点）。
        if not self._use_llm:
            return None

        # Step 2: 已初始化则复用缓存。仍在初始化中（另一线程已置 flag 但尚未写入
        # ``_llm``）时必须继续走锁，否则会拿到半初始化的 None 并误判为"LLM 不可用"。
        if self._llm_initialized and self._llm is not None:
            return self._llm

        # Step 3: 加锁 + 双重检查，防止并行首块重复创建客户端。
        with self._init_lock:
            if self._llm_initialized:
                return self._llm
            self._llm_initialized = True
            try:
                self._llm = LLMFactory.create(self._settings)
            except Exception as exc:  # noqa: BLE001 - 任何工厂异常都必须降级
                # Step 4: 初始化失败 → 关闭 LLM 并记 warning；规则清洗仍然完整可用。
                logger.warning("ChunkRefiner LLM init failed, falling back to rules: %s", exc)
                self._use_llm = False
                self._llm = None
            return self._llm

    def transform(
        self, chunks: list[Chunk], trace: TraceContext | None = None
    ) -> list[Chunk]:
        """清洗一批 chunk（规则必跑；启用时再用 LLM 精修）。

        Args:
            chunks: 待清洗块列表。
            trace: 可选链路追踪上下文；本阶段会写一条 ``chunk_refiner`` 记录。

        Returns:
            与输入等长、保序的 Chunk 列表；每块 metadata 追加 ``refined_by``
            （可能还有 ``refine_fallback_reason`` / ``refine_error``）。

        Raises:
            无。单块异常在内部兜底为 ``refined_by="error"`` 的块，不中断整批。

        Note:
            只有"启用 LLM 且块数 > 1"才开线程池：单块并行没有收益，反而多一次线程开销；
            这也让串行路径可以携带 ``refine_fallback_reason``（规格要求）。
        """
        # Step 1: 空输入直接返回——上游分块器保证非空，这里只做防御。
        if not chunks:
            return []

        # Step 2: 判定本轮是否真的走 LLM（property 可能因初始化失败而降级）。
        use_llm = self._use_llm and self.llm is not None

        # Step 3: 并行只在"确有 LLM 调用"且块数大于 1 时启用，避免无意义的线程开销。
        parallel = use_llm and len(chunks) > 1
        max_workers = min(MAX_REFINE_WORKERS, len(chunks))
        started = time.monotonic()

        # Step 4: 结果按索引回填，保证"等长保序"契约在并行路径同样成立。
        refined: list[Chunk] = list(chunks)
        logger.info(
            "ChunkRefiner: refining %d chunk(s) (use_llm=%s, parallel=%s, workers=%d)",
            len(chunks),
            use_llm,
            parallel,
            max_workers if parallel else 1,
        )
        step = progress_step(len(chunks))
        completed = 0

        if parallel:
            # Step 5a: 并行路径——单块异常在线程内兜底，future 异常再兜一层。
            with ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="chunk-refiner"
            ) as pool:
                future_to_index = {
                    pool.submit(self._refine_single, chunk, True, False, trace): index
                    for index, chunk in enumerate(chunks)
                }
                for future in as_completed(future_to_index):
                    index = future_to_index[future]
                    try:
                        refined[index] = future.result()
                    except Exception as exc:  # noqa: BLE001 - 线程兜底：绝不让整批失败
                        logger.error("ChunkRefiner worker failed for index %d: %s", index, exc)
                        refined[index] = self._error_chunk(chunks[index], exc)
                    # 每约 10% 打一行进度，长文档（数百 chunk）也能在日志里看到推进。
                    completed += 1
                    if completed % step == 0 or completed == len(chunks):
                        log_progress(logger, "refining", completed, len(chunks))
        else:
            # Step 5b: 串行路径——带 fallback 原因，便于定位"LLM 为什么没生效"。
            for index, chunk in enumerate(chunks):
                refined[index] = self._refine_single(chunk, use_llm, True, trace)
                completed += 1
                if completed % step == 0 or completed == len(chunks):
                    log_progress(logger, "refining", completed, len(chunks))

        # Step 6: 统计三类结果，写 trace（Dashboard 的 Transform 面板直接消费这些计数）。
        total = len(refined)
        llm_count = sum(1 for chunk in refined if chunk.metadata.get("refined_by") == "llm")
        rule_count = sum(1 for chunk in refined if chunk.metadata.get("refined_by") == "rule")
        error_count = sum(1 for chunk in refined if chunk.metadata.get("refined_by") == "error")
        # fallback 计"本轮确实尝试过 LLM、但最终回退规则"的块；未启用 LLM 时为 0。
        fallback_count = (
            sum(1 for chunk in refined if chunk.metadata.get("refined_by") == "rule")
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
                "chunk_refiner", payload, elapsed_ms=(time.monotonic() - started) * 1000.0
            )

        # Step 7: 结构化日志便于对账（rule + llm + error 必须等于 total）。
        logger.info(
            "ChunkRefiner done: total=%d llm=%d rule=%d error=%d elapsed=%.1fs",
            total,
            llm_count,
            rule_count,
            error_count,
            time.monotonic() - started,
        )
        return refined

    def _refine_single(
        self,
        chunk: Chunk,
        enable_llm: bool,
        serial: bool,
        trace: TraceContext | None = None,
    ) -> Chunk:
        """清洗单个 chunk（规则先行，LLM 可选）。

        Args:
            chunk: 输入块。
            enable_llm: 本轮是否允许调用 LLM。
            serial: 是否处于串行路径；仅串行回退时写 ``refine_fallback_reason``。
            trace: 可选链路追踪上下文，透传给 ``llm.chat``。

        Returns:
            新的 Chunk：保持原 ``id`` / ``start_offset`` / ``end_offset`` / ``source_ref``，
            ``text`` 为清洗后文本，metadata 追加 ``refined_by``。

        Raises:
            无。任何异常都返回原文本 + ``refined_by="error"`` 的块。

        Note:
            "永远先规则"是有意的：LLM 偶发返回空串/半截文本时，规则结果仍是一份
            可检索的干净文本，比让整块变空安全得多。
        """
        try:
            # Step 1: 规则清洗——7 步固定顺序，任何配置形态都会执行。
            rule_text = self._rule_based_refine(chunk.text)
            refined_by = "rule"
            refined_text = rule_text
            fallback_reason: str | None = None

            # Step 2: 启用 LLM 时尝试精修；成功且非空才替换规则结果。
            if enable_llm:
                llm_text = self._llm_refine(chunk.text, trace=trace)
                if llm_text and llm_text.strip():
                    refined_text = llm_text.strip()
                    refined_by = "llm"
                else:
                    # Step 3: LLM 失败/空输出 → 规则文本兜底；串行路径记录原因。
                    logger.debug(
                        "ChunkRefiner LLM returned empty for %s, using rule text", chunk.id
                    )
                    if serial:
                        fallback_reason = "llm_failed"

            # Step 4: 构造新 metadata 与新 Chunk（不原地修改输入对象）。
            metadata = dict(chunk.metadata)
            metadata["refined_by"] = refined_by
            if fallback_reason is not None:
                metadata["refine_fallback_reason"] = fallback_reason
            return Chunk(
                id=chunk.id,
                text=refined_text,
                metadata=metadata,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                source_ref=chunk.source_ref,
            )
        except Exception as exc:  # noqa: BLE001 - 单块失败不得中断其他块
            # Step 5: 兜底——保留原文，标记 error，让 trace 能定位到具体块。
            logger.error("ChunkRefiner failed for chunk %s: %s", chunk.id, exc)
            return self._error_chunk(chunk, exc)

    @staticmethod
    def _error_chunk(chunk: Chunk, exc: Exception) -> Chunk:
        """构造"清洗失败"的兜底块（原文 + 错误标记）。

        Args:
            chunk: 原始块。
            exc: 捕获到的异常。

        Returns:
            新 Chunk：``text`` 与输入一致，metadata 追加 ``refined_by="error"`` 与
            ``refine_error``。

        Raises:
            无。

        Note:
            不修改输入 chunk 的 metadata：同一 chunk 对象可能被 trace 快照引用，
            事后改它会让"text_before"失去意义。
        """
        # Step 1: 复制 metadata，避免污染调用方持有的原对象。
        metadata = dict(chunk.metadata)
        metadata["refined_by"] = "error"
        metadata["refine_error"] = str(exc)
        # Step 2: 保留全部定位字段，契约要求 id 与输入一一对应。
        return Chunk(
            id=chunk.id,
            text=chunk.text,
            metadata=metadata,
            start_offset=chunk.start_offset,
            end_offset=chunk.end_offset,
            source_ref=chunk.source_ref,
        )

    def _rule_based_refine(self, text: str) -> str:
        """按规格 9.4.1 的 7 步顺序做确定性清洗。

        Args:
            text: 原始块正文。

        Returns:
            清洗后的正文（已 strip）；输入为空时返回空串。

        Raises:
            无。

        Note:
            步骤顺序不可交换：代码块必须在删 HTML 标签/多空格之前被替换成占位符，
            否则代码里的 ``<T>``、连续空格会被误伤；还原必须放在最后，保证占位符
            本身不会被"折叠多空格"之类的规则改写。
        """
        # Step 0: 空文本直接返回，避免后续正则做无意义工作。
        if not text:
            return ""

        # Step ①: 抽出代码块，替换为 ``__CODE_BLOCK_i__``，先保护起来不被后续规则破坏。
        code_blocks: list[str] = []

        def _stash_code_block(match: re.Match[str]) -> str:
            """把命中的代码块存入列表并返回占位符。

            Args:
                match: 代码块正则的匹配对象。

            Returns:
                形如 ``__CODE_BLOCK_0__`` 的占位符字符串。

            Raises:
                无。
            """
            code_blocks.append(match.group(0))
            return f"__CODE_BLOCK_{len(code_blocks) - 1}__"

        refined = _CODE_BLOCK_PATTERN.sub(_stash_code_block, text)

        # Step ②: 删页眉/页脚块，再清掉残余的分隔线（顺序不能反，否则页眉特征被破坏）。
        refined = _HEADER_FOOTER_PATTERN.sub("", refined)
        refined = _SEPARATOR_PATTERN.sub("", refined)

        # Step ③: 删 HTML 注释（整段丢弃，注释内容对检索无价值）。
        refined = _HTML_COMMENT_PATTERN.sub("", refined)

        # Step ④: 删 HTML 标签但保留标签内文本。
        refined = _HTML_TAG_PATTERN.sub("", refined)

        # Step ⑤: 压缩空白——先折多空格，再折连续空行，最后逐行去右空白。
        refined = _MULTI_SPACE_PATTERN.sub(" ", refined)
        refined = _MULTI_NEWLINE_PATTERN.sub("\n\n", refined)
        refined = "\n".join(line.rstrip() for line in refined.splitlines())

        # Step ⑥: 还原代码块；索引越界说明占位符被意外破坏，此时保留占位符原文。
        def _restore_code_block(match: re.Match[str]) -> str:
            """按占位符索引还原代码块。

            Args:
                match: ``__CODE_BLOCK_i__`` 的匹配对象。

            Returns:
                原始代码块文本；索引越界时返回占位符本身。

            Raises:
                无。
            """
            index = int(match.group(1))
            return code_blocks[index] if 0 <= index < len(code_blocks) else match.group(0)

        refined = _CODE_PLACEHOLDER_PATTERN.sub(_restore_code_block, refined)

        # Step ⑦: 整体 strip，去掉首尾残留的空白与空行。
        return refined.strip()

    def _llm_refine(self, text: str, trace: TraceContext | None = None) -> str | None:
        """调用 LLM 精修单个 chunk。

        Args:
            text: 原始块正文。
            trace: 可选链路追踪上下文，透传给 ``llm.chat``。

        Returns:
            LLM 返回的非空文本；模板缺失、占位符缺失、调用失败或空输出时返回 None。

        Raises:
            无。所有异常都转成 None，由调用方回退规则文本。

        Note:
            用 ``str.replace`` 填充模板而不是 ``str.format``：chunk 正文经常包含
            JSON/代码里的 ``{}``，format 会抛 KeyError/IndexError。
        """
        # Step 0: 熔断检查——余额不足已触发熔断时直接跳过，不再发请求（避免 402 风暴）。
        from src.core import llm_guard

        if llm_guard.is_open():
            return None

        # Step 1: 取模板；缺失或没有 {text} 占位符时无法构造 prompt，直接放弃 LLM。
        template = self._load_prompt()
        if template is None:
            return None

        # Step 2: 单次 replace 填充正文——正文里的花括号因此完全安全。
        prompt = template.replace("{text}", text)

        # Step 3: 单条 user 消息即可；system 约束写在模板正文里（避免双份维护）。
        messages = [Message(role="user", content=prompt)]
        try:
            response = self.llm.chat(messages, trace=trace) if self.llm is not None else None
        except Exception as exc:  # noqa: BLE001 - LLM 故障一律回退规则
            if llm_guard.note_failure(exc):
                logger.error(
                    "LLM balance exhausted; disabling LLM calls for the rest of this file (%s)",
                    llm_guard.status_text(),
                )
            logger.warning("ChunkRefiner LLM call failed: %s", exc)
            return None

        # Step 3a: 成功调用清零连续失败计数（余额恢复后熔断可重新尝试）。
        llm_guard.note_success()

        # Step 3b: 记录本次真实 token 用量——用于事后按文件/服务对账费用。
        from src.observability.usage import record_usage

        record_usage(
            "refine",
            getattr(response, "model", None),
            getattr(response, "usage", None),
        )

        # Step 4: 取 content 字段并判空；空串等价于失败。
        content = getattr(response, "content", None) if response is not None else None
        if isinstance(content, str) and content.strip():
            # Step 4a: 防"模型跑飞"——精修输出远超原文（>2 倍且 >2000 字符）说明模型在
            # 复读/扩写，继续用它会撑爆 Embedding 的输入上限（bge-m3 8192 token），
            # 最终导致整批 embedding 400、整个文件白跑。此时回退规则文本。
            if len(content) > max(len(text) * 2, 2000):
                logger.warning(
                    "ChunkRefiner output too long (%d chars vs %d original), "
                    "falling back to rule text",
                    len(content),
                    len(text),
                )
                return None
            return content
        return None

    def _load_prompt(self) -> str | None:
        """加载并缓存 prompt 模板（只尝试一次）。

        Args:
            无。

        Returns:
            模板文本；文件缺失、读取失败或不含 ``{text}`` 占位符时返回 None。

        Raises:
            无。与 MetadataEnricher 的"缺失即抛 FileNotFoundError"不同，
            Refiner 把 prompt 视为可选增强，缺失时降级为纯规则。

        Note:
            加载结果（含 None）会被缓存：一次文件缺失不应导致每个 chunk 都读盘一次。
        """
        # Step 1: 已加载则直接复用缓存；加载中（flag 已置但模板尚未写入）必须等锁，
        # 否则并行首块会拿到 None 并静默跳过 LLM 精修。
        if self._prompt_loaded and self._prompt is not None:
            return self._prompt

        # Step 2: 加锁做双重检查，避免并行首块重复读盘。
        with self._init_lock:
            if self._prompt_loaded:
                return self._prompt
            self._prompt_loaded = True

            # Step 3: 解析路径并判存在；相对路径锚定仓库根。
            prompt_path: Path = resolve_path(self._prompt_path)
            if not prompt_path.is_file():
                logger.warning("ChunkRefiner prompt not found: %s, using rules only", prompt_path)
                self._prompt = None
                return None

            # Step 4: 按 utf-8 读取（模板含中文说明），失败按缺失处理。
            try:
                template = prompt_path.read_text(encoding="utf-8")
            except OSError as exc:
                logger.warning("ChunkRefiner prompt read failed (%s): %s", prompt_path, exc)
                self._prompt = None
                return None

            # Step 5: 校验占位符——没有 {text} 的模板无法注入正文。
            if "{text}" not in template:
                logger.warning("ChunkRefiner prompt missing '{text}' placeholder: %s", prompt_path)
                self._prompt = None
                return None

            # Step 6: 缓存并返回。
            self._prompt = template
            return self._prompt
