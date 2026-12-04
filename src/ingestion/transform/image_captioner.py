"""图片打标器：用 Vision LLM 为 chunk 内引用的图片生成文字描述（Stage 4c）。

为什么存在这个模块
------------------
图片里的信息（架构图、截图里的文字、图表趋势）无法被文本 embedding 直接理解：
若只保留 ``[IMAGE: id]`` 占位符，检索时"这张架构图讲了什么"永远搜不到。本模块把图片
送进多模态模型生成描述，并把描述**就地追加到占位符之后**，于是同一段 chunk 的文本
向量同时编码了"正文 + 图片语义"。

它在流水线中的位置
------------------
    MetadataEnricher -> List[Chunk] -> **ImageCaptioner** -> BatchProcessor
    （图片文件本身由 PdfLoader 在 Stage 2 落盘；本模块只负责"看图和写字"）

设计原则：
- **Vision 不可用绝不阻塞摄取**：没配置、被禁用、初始化失败都退化为 no-op，
  返回原 chunks，后续编码照常进行。
- **按需打标**：只处理被 chunk 文本真正引用的图片，不做全文档图片打标。
- **缓存 + 并行**：同一图片在多个 chunk 中只调一次模型；3 路并发（低于文本 LLM 的 5 路，
  因为视觉请求更重、更容易触发限流）。
- **就地修改**：直接给 ``chunk.text`` 赋值（不新建 Chunk），因为下游不再需要"打标前"
  文本，且 pipeline 的快照已单独保存了 text_before 供 trace 对比。

注意事项：
- 本模块**自身不调用** ``trace.record_stage``（规格 9.4.3）：统计只写日志，
  避免与 pipeline 的 transform 阶段埋点重复计数。
- 占位符替换格式固定为 ``[IMAGE: id]\\n(Description: caption)``，ImageCaptioner 与
  ChunkRefiner 的 prompt 都要求保留 ``[IMAGE: id]`` 原样，改动格式会破坏该约定。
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
from src.libs.llm import LLMFactory
from src.libs.llm.base_vision_llm import ImageInput
from src.observability.logger import get_logger, log_progress, progress_step

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查期需要
    from src.libs.llm import BaseVisionLLM

logger = get_logger(__name__)

# 图片占位符正则：与 DocumentChunker / Loader 的格式保持一致。
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\[IMAGE:\s*([^\]]+)\]")

# Vision 并发上限：视觉请求成本高、限流严，3 路是稳定与吞吐的折中。
DEFAULT_MAX_WORKERS = 3

# prompt 文件路径（相对仓库根）；整段 prompt 作为多模态消息的 text，不含变量占位符。
PROMPT_PATH = "config/prompts/image_captioning.txt"

# prompt 缺失时的硬编码兜底：至少要能拿到一句可用的英文描述。
FALLBACK_PROMPT = "Describe this image in detail for indexing purposes."


class ImageCaptioner(BaseTransform):
    """为 chunk 引用的图片生成描述并写回文本。

    Attributes:
        _settings: 全量配置。
        llm: Vision LLM 客户端；未配置/禁用/初始化失败时为 None（此时本层整体 no-op）。
        _prompt: 送模型的提示词（文件缺失时用硬编码兜底）。
        _caption_cache: ``image_id -> caption`` 缓存，每次 transform 开始时清空。
        _cache_lock: 保护缓存的锁（并行线程会同时读写）。

    Example:
        >>> captioner = ImageCaptioner(settings)  # doctest: +SKIP
        >>> chunks = captioner.transform(chunks, trace)  # doctest: +SKIP
        >>> "(Description:" in chunks[-1].text  # doctest: +SKIP
        True

    Note:
        初始化异常只 ``logger.error`` 不抛出：一张图片打标失败/一个模型端点不可用，
        都不应让整篇文档无法入库。
    """

    def __init__(self, settings: Settings) -> None:
        """按配置决定是否创建 Vision LLM（失败即降级为 no-op）。

        Args:
            settings: 全量配置；``settings.vision_llm`` 可能为 None（未配置）。

        Returns:
            None。

        Raises:
            无。工厂初始化异常被捕获并降级。

        Note:
            开关语义由本类实现（``enabled``），``LLMFactory.create_vision_llm`` 本身
            不检查该字段（规格 8.1.5），因此这里必须先判 ``enabled`` 再建客户端。
        """
        # Step 1: 基类保存配置引用。
        super().__init__(settings)

        # Step 2: 先加载 prompt（纯本地文件读取，失败有硬编码兜底）。
        self._prompt: str = self._load_prompt()

        # Step 3: 初始化缓存与锁——即使 no-op 也保持属性完整，便于调用方检查。
        self._caption_cache: dict[str, str] = {}
        self._cache_lock = threading.Lock()

        # Step 4: 未配置或禁用 → 直接 no-op，并给出一次明确的 warning。
        vision_settings = getattr(settings, "vision_llm", None)
        if vision_settings is None or not getattr(vision_settings, "enabled", False):
            logger.warning("ImageCaptioner disabled: vision_llm not configured or disabled")
            self.llm: BaseVisionLLM | None = None
            return

        # Step 5: 尝试创建客户端；任何异常都只记录，绝不让初始化失败冒泡。
        try:
            self.llm = LLMFactory.create_vision_llm(settings)
        except Exception as exc:  # noqa: BLE001 - Vision 不可用必须降级
            logger.error("ImageCaptioner vision LLM init failed, captioning disabled: %s", exc)
            self.llm = None

    def transform(
        self, chunks: list[Chunk], trace: TraceContext | None = None
    ) -> list[Chunk]:
        """为 chunk 中引用的图片生成描述并就地写回文本（六步流程）。

        Args:
            chunks: 输入块列表。
            trace: 可选链路追踪上下文；本模块**不**写阶段埋点，仅透传给图生文调用。

        Returns:
            原列表（对象同一批，``chunk.text`` 可能被就地改写）；Vision 不可用时原样返回。

        Raises:
            无。单图失败只记日志并跳过该图。

        Note:
            两遍扫描是必要的：第一遍先收集**全文档唯一**的图片集合，才能并发、
            去重地调用模型；第二遍才把 caption 写回各自的 chunk（避免边调模型边改文本）。
        """
        # Step 1: Vision 不可用 → 整层 no-op（不做任何 IO/正则工作）。
        if self.llm is None:
            return chunks

        # Step 2: 从所有 chunk 的 metadata["images"] 建 id -> 图片信息 的查找表。
        # 同一图片可能被多个 chunk 引用，以首个出现的元数据为准（它们本应一致）。
        image_lookup: dict[str, dict[str, Any]] = {}
        for chunk in chunks:
            for image in chunk.metadata.get("images") or []:
                if not isinstance(image, dict):
                    continue
                image_id = str(image.get("id") or "").strip()
                if image_id and image_id not in image_lookup:
                    image_lookup[image_id] = image

        # Step 3: 清空缓存——一次 transform 对应一篇新文档，旧的 caption 不应复用。
        with self._cache_lock:
            self._caption_cache.clear()

        # Step 4: 第一遍扫描：收集全文档唯一、且有落盘路径的待打标图片。
        pending: list[tuple[str, str]] = []
        seen: set[str] = set()
        for chunk in chunks:
            for match in IMAGE_PLACEHOLDER_PATTERN.finditer(chunk.text):
                image_id = match.group(1).strip()
                if not image_id or image_id in seen:
                    continue
                seen.add(image_id)
                image_info = image_lookup.get(image_id)
                image_path = str((image_info or {}).get("path") or "").strip()
                # 没有 path 的图片（元数据缺失）无法送模型，跳过但保留占位符原文。
                if image_path:
                    pending.append((image_id, image_path))

        # Step 5: 并行生成描述（单图失败仅日志，返回的 dict 里自然缺该 image_id）。
        # 打一行"开始 + 并发度"，让用户在日志里知道这一步会跑多久、有多少图。
        logger.info(
            "ImageCaptioner: captioning %d image(s) with %d worker(s)",
            len(pending),
            min(DEFAULT_MAX_WORKERS, len(pending)) if pending else 0,
        )
        captions = self._generate_captions_parallel(pending, trace)

        # Step 6: 第二遍扫描：把有 caption 的占位符就地展开，并登记到 metadata。
        for chunk in chunks:
            applied: list[str] = []

            def _replace(match: re.Match[str]) -> str:
                """把单个占位符替换为"占位符 + 描述"。

                Args:
                    match: 占位符匹配对象（group(1) 为图片 id）。

                Returns:
                    展开后的文本；无可用 caption 时返回占位符原文。

                Raises:
                    无。
                """
                # Step 6a: 统一 strip，与收集阶段使用同一个规范化 id。
                image_id = match.group(1).strip()
                caption = captions.get(image_id)
                if not caption:
                    return match.group(0)
                # Step 6b: 记住本 chunk 实际用到的图片，稍后写 metadata。
                if image_id not in applied:
                    applied.append(image_id)
                return f"[IMAGE: {image_id}]\n(Description: {caption})"

            # Step 6c: 就地改写文本（有意不新建 Chunk，见模块 docstring）。
            chunk.text = IMAGE_PLACEHOLDER_PATTERN.sub(_replace, chunk.text)

            # Step 6d: 写入 image_captions；保留已有值并追加，避免覆盖上游字段。
            if applied:
                existing = chunk.metadata.get("image_captions")
                captions_list = existing if isinstance(existing, list) else []
                for image_id in applied:
                    captions_list.append({"id": image_id, "caption": captions[image_id]})
                chunk.metadata["image_captions"] = captions_list

        # Step 7: 统计只写日志（本模块不写 trace 埋点）。
        logger.info(
            "ImageCaptioner: %d referenced image(s), %d caption(s) generated",
            len(pending),
            len(captions),
        )
        return chunks

    def _generate_captions_parallel(
        self, images: list[tuple[str, str]], trace: TraceContext | None = None
    ) -> dict[str, str]:
        """并行为一组图片生成描述。

        Args:
            images: ``[(image_id, image_path), ...]``，调用方已去重。
            trace: 可选链路追踪上下文，透传给 ``chat_with_image``。

        Returns:
            ``image_id -> caption`` 映射；失败/空描述的图片不会出现在结果里。

        Raises:
            无。线程异常被捕获并记录。

        Note:
            并行度取 ``min(DEFAULT_MAX_WORKERS, N)``：图片少于 3 张时不必开满线程，
            也避免空任务提交。
        """
        # Step 1: 无待打标图片时直接返回空映射，不创建线程池。
        if not images:
            return {}

        # Step 2: 控制并发度并记录起始时间（仅用于日志耗时）。
        max_workers = min(DEFAULT_MAX_WORKERS, len(images))
        started = time.monotonic()
        captions: dict[str, str] = {}

        # Step 3: 提交任务；结果按 image_id 回填（顺序无关，最终由文本位置决定展示）。
        step = progress_step(len(images))
        completed = 0
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="image-captioner"
        ) as pool:
            future_to_image = {
                pool.submit(self._get_caption, image_id, image_path, trace): image_id
                for image_id, image_path in images
            }
            for future in as_completed(future_to_image):
                image_id = future_to_image[future]
                try:
                    caption = future.result()
                except Exception as exc:  # noqa: BLE001 - 单图失败不得中断整批
                    logger.error("ImageCaptioner worker failed for %s: %s", image_id, exc)
                    caption = None
                if caption:
                    captions[image_id] = caption

                # 每处理约 10% 打一行进度：大文档（近百张图）也能在日志里看到推进。
                completed += 1
                if completed % step == 0 or completed == len(images):
                    log_progress(
                        logger,
                        "captioning",
                        completed,
                        len(images),
                        f"ok={len(captions)} failed={completed - len(captions)}",
                    )

        # Step 4: 记录耗时与成功率，便于排查限流/模型降级（INFO：这是用户最关心的阶段）。
        logger.info(
            "ImageCaptioner parallel done: requested=%d succeeded=%d failed=%d elapsed=%.1fs",
            len(images),
            len(captions),
            len(images) - len(captions),
            time.monotonic() - started,
        )
        return captions

    def _get_caption(
        self, image_id: str, image_path: str, trace: TraceContext | None = None
    ) -> str | None:
        """获取单张图片的描述（优先命中缓存）。

        Args:
            image_id: 图片 ID。
            image_path: 图片落盘路径（相对路径经 resolve_path 解析）。
            trace: 可选链路追踪上下文，透传给 ``chat_with_image``。

        Returns:
            描述文本；缓存命中、路径失效、模型失败或空响应时返回 None/缓存值。

        Raises:
            无。所有异常都转成 None 并记录日志。

        Note:
            缓存是"进程内 + 单次文档"级别：图片内容由文件哈希决定，同一文档内复用安全；
            跨文档复用不做，避免文件被覆盖后拿到旧描述。
        """
        # Step 0: 熔断检查——余额不足已触发熔断时直接跳过。
        from src.core import llm_guard

        if llm_guard.is_open():
            return None

        # Step 1: 缓存命中直接返回（锁内读，防止读到半写入状态）。
        with self._cache_lock:
            cached = self._caption_cache.get(image_id)
        if cached:
            return cached

        # Step 2: 校验文件存在性；相对路径先用 resolve_path 锚定仓库根。
        path = Path(image_path).expanduser()
        if not path.is_absolute():
            path = resolve_path(path)
        if not path.is_file():
            logger.warning("ImageCaptioner skipped missing image %s: %s", image_id, path)
            return None

        # Step 3: 调用多模态模型；图片以 ImageInput 传入，prompt 作为 text。
        # 先取本地引用：`self.llm` 是 Optional，局部变量能让类型收窄且避免并发时读到 None。
        vision = self.llm
        if vision is None:  # pragma: no cover - transform 入口已拦截
            return None
        try:
            response = vision.chat_with_image(
                text=self._prompt,
                image=ImageInput(path=str(path)),
                trace=trace,
            )
        except Exception as exc:  # noqa: BLE001 - 单图失败只记录
            if llm_guard.note_failure(exc):
                logger.error(
                    "Vision balance exhausted; disabling captions for the rest of this file (%s)",
                    llm_guard.status_text(),
                )
            logger.error("ImageCaptioner failed for %s: %s", image_id, exc)
            return None

        # 成功一次即清零连续失败计数。
        llm_guard.note_success()

        # 记录图片打标的真实 token 用量（用于费用对账）。
        from src.observability.usage import record_usage

        record_usage(
            "vision",
            getattr(response, "model", None),
            getattr(response, "usage", None),
        )

        # Step 4: 取描述并判空；空描述视为失败（避免写入无意义的 "(Description: )"）。
        content = getattr(response, "content", None) if response is not None else None
        caption = content.strip() if isinstance(content, str) else ""
        if not caption:
            logger.warning("ImageCaptioner got empty caption for %s", image_id)
            return None

        # Step 5: 写入缓存并返回。
        with self._cache_lock:
            self._caption_cache[image_id] = caption
        return caption

    def _load_prompt(self) -> str:
        """读取图片打标 prompt；文件缺失时回退硬编码文本。

        Args:
            无。

        Returns:
            提示词文本（非空）。

        Raises:
            无。读取失败一律回退，保证构造不会失败。

        Note:
            该 prompt 不含任何变量占位符：图片本身通过多模态消息传入，
            text 参数只承载"怎么描述"的指令（规格 9.9.3）。
        """
        # Step 1: 解析路径；相对路径锚定仓库根。
        prompt_path: Path = resolve_path(PROMPT_PATH)

        # Step 2: 文件不存在 → warning + 兜底文本。
        if not prompt_path.is_file():
            logger.warning(
                "ImageCaptioner prompt not found: %s, using fallback", prompt_path
            )
            return FALLBACK_PROMPT

        # Step 3: 读取失败（编码/权限）同样回退，不让构造期抛错。
        try:
            content = prompt_path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            logger.warning("ImageCaptioner prompt read failed (%s): %s", prompt_path, exc)
            return FALLBACK_PROMPT

        # Step 4: 空文件等价于缺失。
        return content or FALLBACK_PROMPT
