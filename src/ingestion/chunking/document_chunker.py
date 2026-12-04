"""文档分块器：把 Loader 产出的 ``Document`` 切成可编码的 ``Chunk``。

为什么存在这个模块
------------------
分块是"检索质量"的第一道闸门：块太大，向量被若干主题平均掉，召回不精准；块太小，
上下文被切断，LLM 拿到的是残句。本模块把"切多长、按什么分隔符切"完全交给可插拔的
``SplitterFactory``（配置驱动），自己只负责**把字符串片段升级为带契约的 Chunk**：
确定性 ID（幂等 upsert 的根基）、继承文档级元数据、把本块真正引用到的图片元数据
挂到块上（ImageCaptioner 后续据此取图片路径）。

它在流水线中的位置
------------------
    PdfLoader.load() ──> Document ──DocumentChunker.split_document()──> List[Chunk]
    List[Chunk] ──> ChunkRefiner / MetadataEnricher / ImageCaptioner ──> BatchProcessor

设计原则：
- **单一职责**：只切文本、只组装 Chunk；不做清洗（Transform 的事）、不做编码（Embedding 的事）。
- **确定性**：chunk.id 由 ``doc_id + 序号 + 内容哈希`` 决定，同一文档重复摄取得到同一组 ID，
  下游 Chroma 的 upsert 才能真正幂等。
- **元数据最小充分**：删除文档级 ``images`` 全量列表，只保留本块引用到的图片，
  避免每个 chunk 都背上整篇文档的图片清单（Chroma metadata 会被逐条复制）。
- **可追溯**：``chunk_index`` / ``source_ref`` / ``page_num`` 三个键让检索结果能回到原文位置。

注意事项：
- ``document.metadata`` 必须含 ``source_path``（``Document.__post_init__`` 已保证），
  Chunk 构造时 ``Chunk.__post_init__`` 会再次校验，因此这里直接复制即可。
- 图片占位符的格式由 Loader 与 ImageCaptioner 共同约定为 ``[IMAGE: {image_id}]``；
  这里的正则必须与之完全一致，否则图片永远挂不到 chunk 上。
- 本模块不设置 ``start_offset`` / ``end_offset``：LangChain 的切分器只返回字符串，
  强行反查偏移在重复文本下会得到错误位置，宁可留 None 也不提供错误数据。
"""

from __future__ import annotations

import hashlib
import re

from src.core.settings import Settings
from src.core.types import Chunk, Document, Metadata
from src.libs.splitter import SplitterFactory
from src.observability.logger import get_logger

logger = get_logger(__name__)

# 图片占位符正则：与 Loader 的写入格式、ImageCaptioner 的匹配格式三方一致。
# 允许冒号后任意空白（``[IMAGE:id]`` 与 ``[IMAGE: id]`` 都能识别），
# 捕获组只取 id 本身，尾部空白由调用方 strip。
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\[IMAGE:\s*([^\]]+)\]")

# 单个 chunk 允许的图片占位符上限（配置缺省时使用）。
# 图片描述会显著放大 chunk：6 张 × 约 324 字符 + 正文 1000 ≈ 3000 字符，
# 稳定低于 embedding 的 4000 字符安全线与模型 8192 token 上限。
DEFAULT_MAX_IMAGES_PER_CHUNK = 6


class DocumentChunker:
    """把一个 ``Document`` 切成 ``List[Chunk]``，并补齐全部块级元数据。

    Attributes:
        _settings: 全量配置（切分参数由 SplitterFactory 内部读取）。
        _splitter: 已构造的切分器实例（``BaseSplitter`` 实现，见 8.4）。
        _splitter_name: 切分器 provider 名，trace 的 ``split.method`` 字段使用。

    Example:
        >>> chunker = DocumentChunker(settings)  # doctest: +SKIP
        >>> chunks = chunker.split_document(document)  # doctest: +SKIP
        >>> chunks[0].id  # doctest: +SKIP
        'doc_ab12cd34ef56gh78_0000_c0535e4b'

    Note:
        切分器实例在构造期创建一次并复用：``RecursiveSplitter`` 内部持有 LangChain 对象，
        每次分块都重建既浪费又会让"同配置不同结果"成为可能。
    """

    def __init__(self, settings: Settings) -> None:
        """构造分块器并创建切分器。

        Args:
            settings: 全量配置；``settings.ingestion`` 必须存在（切分参数来源）。

        Returns:
            None。

        Raises:
            ValueError: ``settings.ingestion`` 为 None 时——没有 chunk_size/overlap
                就无法切分，继续下去只会在 SplitterFactory 里抛出更难懂的异常。
        """
        # Step 1: 切分参数完全来自 ingestion 段，缺失时立即给出可操作的错误信息。
        if settings.ingestion is None:
            raise ValueError(
                "DocumentChunker requires settings.ingestion (chunk_size/chunk_overlap/splitter)"
            )
        self._settings: Settings = settings

        # Step 2: 通过工厂路由具体切分器；换实现只需改 settings，本模块零改动。
        self._splitter = SplitterFactory.create(settings)

        # Step 3: 记录 provider 名供 trace 展示（工厂可能返回不同实现，不能写死）。
        self._splitter_name: str = str(settings.ingestion.splitter or "recursive")

        # Step 4: 图片感知拆分阈值——图片描述会把 chunk 撑大，必须限制单块图片数。
        # 非正配置在 Settings 校验期就会被拒绝；这里再兜一层，保证直接构造也安全。
        configured = int(settings.ingestion.max_images_per_chunk or 0)
        self._max_images_per_chunk: int = (
            configured if configured > 0 else DEFAULT_MAX_IMAGES_PER_CHUNK
        )

    @property
    def splitter_name(self) -> str:
        """返回当前切分器的 provider 名。

        Args:
            无。

        Returns:
            形如 ``"recursive"`` 的字符串，供 pipeline 写入 trace 的 ``split.method``。

        Raises:
            无。
        """
        # 直接返回构造期解析结果，避免 pipeline 再去读一遍 settings 造成两处真相。
        return self._splitter_name

    def split_document(self, document: Document) -> list[Chunk]:
        """把文档正文切成 Chunk 列表（顺序与原文一致）。

        Args:
            document: Loader 产出的文档；``text`` 必须非空白。

        Returns:
            ``List[Chunk]``，至少一个元素；每个 chunk 的 ``id`` 由确定性算法生成，
            ``metadata`` 继承文档级字段并注入 ``chunk_index`` / ``source_ref`` /
            被引用图片子集 / ``page_num``。

        Raises:
            ValueError: 文档正文为空（或只有空白），或切分器返回空列表时。

        Note:
            空白片段会被过滤：LangChain 在分隔符边界上偶尔产出纯空白串，
            这种块送进 DenseEncoder 会触发"空文本"校验，属于无效数据而非业务错误。
        """
        # Step 1: 空文本校验——没有正文的文档不可能产出有意义的块，直接失败比产出空块好。
        if not document.text or not document.text.strip():
            raise ValueError(f"Document {document.id!r} has empty text; cannot split")

        # Step 2: 交给可插拔切分器；其内部已做参数校验与异常包装（见 8.4）。
        segments = self._splitter.split_text(document.text)

        # Step 3: 过滤纯空白片段，保持顺序；全被过滤掉等价于切分失败。
        segments = [segment for segment in segments if segment and segment.strip()]
        if not segments:
            raise ValueError(f"Splitter {self._splitter_name!r} returned no usable chunks")

        # Step 3b: 图片感知拆分——按字符切分时，连续的图片占位符可能只有几百字符，
        # 不会被切分器拆开；但打标后每张图会追加约 300 字符描述，足以撑爆 embedding。
        # 这里按"占位符边界"再切一次，保证单块图片数不超过上限（绝不切断描述）。
        segments = self._split_by_image_budget(segments)

        # Step 4: 逐片段组装 Chunk——ID 与元数据都必须在这里一次到位，
        # 下游 Transform 只追加字段，不再改动这两项契约。
        chunks: list[Chunk] = []
        for index, segment in enumerate(segments):
            chunk_id = self._generate_chunk_id(document.id, index, segment)
            metadata = self._inherit_metadata(document, index, segment)
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=segment,
                    metadata=metadata,
                    source_ref=document.id,
                )
            )

        # Step 5: 记录一条调试日志，方便排查"块数异常"时对比切分器输出。
        logger.debug(
            "Split document %s into %d chunks with %s",
            document.id,
            len(chunks),
            self._splitter_name,
        )
        return chunks

    def _split_by_image_budget(self, segments: list[str]) -> list[str]:
        """按"单块图片数上限"拆分切分器产出的片段（不切断占位符）。

        Args:
            segments: 切分器产出的片段列表（已过滤纯空白）。

        Returns:
            拆分后的片段列表：顺序不变、占位符总数守恒、每块图片数 <= 上限。

        Raises:
            无。纯字符串处理；占位符正则来自模块级常量，失败只可能返回原片段。

        Note:
            - 切点只落在**占位符结束位置**，不会切进 ``[IMAGE: id]`` 或正文句子中间；
            - 组内图片之间的正文随所在组走，不会丢字；
            - 拆分后重叠会消失（重叠只作用于文本，重复 caption 没有意义）。
        """
        if self._max_images_per_chunk <= 0:  # pragma: no cover - 构造期已兜底
            return segments

        expanded: list[str] = []
        for segment in segments:
            matches = list(IMAGE_PLACEHOLDER_PATTERN.finditer(segment))
            # 图片数未超限 → 原样保留（绝大多数正文块走这条路径）。
            if len(matches) <= self._max_images_per_chunk:
                expanded.append(segment)
                continue

            # 按每 max_images 个占位符一组切开；最后一组不足也单独成块。
            start = 0
            for index in range(0, len(matches), self._max_images_per_chunk):
                group = matches[index : index + self._max_images_per_chunk]
                end = group[-1].end()
                piece = segment[start:end].strip()
                if piece:
                    expanded.append(piece)
                start = end
            tail = segment[start:].strip()
            if tail:
                expanded.append(tail)

        if len(expanded) != len(segments):
            logger.info(
                "Image-aware split: %d segment(s) -> %d chunk(s), max_images_per_chunk=%d",
                len(segments),
                len(expanded),
                self._max_images_per_chunk,
            )
        return expanded

    @staticmethod
    def _generate_chunk_id(doc_id: str, index: int, text: str) -> str:
        """生成确定性 chunk ID（规格 9.3 的精确算法）。

        Args:
            doc_id: 父文档 ID（``doc_{hash16}``）。
            index: 该块在文档内的 0 基序号。
            text: 块正文（用于内容哈希）。

        Returns:
            形如 ``"{doc_id}_{index:04d}_{sha256(text)[:8]}"`` 的字符串。

        Raises:
            无。纯字符串运算；``index`` 超出 9999 时 ``%04d`` 会自然扩位，
            不会抛错（也意味着 ID 仍然唯一）。

        Note:
            内容哈希只取前 8 位十六进制（32 bit）：块数以万计时碰撞概率仍可忽略，
            而 ID 更短、更易读。若未来出现碰撞，``doc_id + index`` 前缀已足以兜底，
            因为同一文档同一序号只可能对应一个内容。
        """
        # Step 1: 先算块正文的 SHA256，取前 8 位作为"内容指纹"。
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]

        # Step 2: 拼成 ``doc_id_序号_指纹``——序号定位置、指纹定内容，两者共同保证唯一。
        return f"{doc_id}_{index:04d}_{content_hash}"

    def _inherit_metadata(
        self, document: Document, chunk_index: int, chunk_text: str
    ) -> Metadata:
        """从文档级元数据派生块级元数据。

        Args:
            document: 父文档；其 ``metadata["images"]`` 为文档内全部图片元数据。
            chunk_index: 该块在文档内的 0 基序号。
            chunk_text: 块正文，用于提取 ``[IMAGE: id]`` 引用。

        Returns:
            新的 metadata dict：继承文档字段，剔除文档级 ``images``，
            并注入 ``chunk_index`` / ``source_ref``；若块内引用了图片，
            再注入被引用图片的**完整元数据**与 ``page_num``。

        Raises:
            无。``document.metadata`` 已在 ``Document`` 构造期保证是 dict。

        Note:
            必须 ``copy()`` 后再改：Loader 返回的 metadata 会被同一文档的多个 chunk
            共享，原地 pop 会让后续 chunk 的全部图片信息凭空消失。
            文档级 ``images`` 一律 pop 掉（哪怕本块没引用）——"本块引用了哪些图"才是
            chunk 级事实，全量清单属于文档级，冗余进每个 chunk 只会放大存储与 trace。
        """
        # Step 1: 浅拷贝文档元数据——Transform 只会往块级新增键，浅拷贝足以隔离。
        metadata: Metadata = dict(document.metadata)

        # Step 2: 剔除文档级图片全量列表：本块只应看到自己引用到的图片（见 Note）。
        document_images = metadata.pop("images", None) or []

        # Step 3: 注入块级定位字段：chunk_index 供排序/trace，source_ref 供 MCP 回查父文档。
        metadata["chunk_index"] = chunk_index
        metadata["source_ref"] = document.id

        # Step 4: 从正文提取图片引用 id（可能为空）；引用是"本块与图片"的唯一关联依据。
        image_refs = [match.strip() for match in IMAGE_PLACEHOLDER_PATTERN.findall(chunk_text)]

        # Step 5: 只有"确实引用了图片"且"文档确实带图片元数据"时才做匹配。
        if image_refs and document_images:
            # Step 5a: 按 id 在文档图片清单里查找；保持文档原顺序，便于 page_num 取首图。
            referenced_images = [
                image
                for image in document_images
                if isinstance(image, dict) and str(image.get("id")) in image_refs
            ]
            # Step 5b: 命中的图片挂完整元数据（ImageCaptioner 需要其中的 path）。
            if referenced_images:
                metadata["images"] = referenced_images
                # Step 5c: 页面号取"首个被引用图片"的页码，供检索结果按页展示。
                first_page = referenced_images[0].get("page")
                if first_page is not None:
                    metadata["page_num"] = first_page

        # Step 6: 返回派生结果；调用方直接用它构造 Chunk，不再二次修改。
        return metadata
