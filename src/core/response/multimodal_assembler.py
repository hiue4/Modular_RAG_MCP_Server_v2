"""多模态装配：从检索结果中提取图片引用，读盘、编码为 base64，并转成 MCP 内容块。

为什么存在这个模块
------------------
RAG 的答案不应该只有文字。PDF 里的架构图、流程图、截图往往比正文更能回答问题。
本模块负责把"chunk 里提到的图片"变成 MCP 客户端可渲染的 ``ImageContent``：解析图片引用
（结构化 metadata 或文本占位符）→ 三级路径解析 → 读盘 + MIME 探测 → base64 编码。
图片失败绝不破坏文本响应：任一图片加载失败只 warning 并跳过。

它在流水线中的位置
------------------
    RetrievalResult.metadata["images"] / text 中的 ``[IMAGE: id]``
        └── MultimodalAssembler.extract_image_refs()
              ├── resolve_image_path()（三级：显式路径 → ImageStorage → 约定目录）
              ├── load_image()（读字节 → MIME → base64）
              └── assemble()/assemble_for_result() → List[types.ImageContent | TextContent]
        └── ResponseBuilder.build() → MCPToolResponse.image_contents

设计原则：
- **文本优先**：图片是增强项，任何异常都降级为"没有这张图"，不影响 Markdown 正文。
- **三级路径解析**：兼容 Loader 记录的绝对/相对路径、ImageStorage 的 SQLite 索引、
  以及约定目录 ``data/images/{collection}/{image_id}.{ext}``。
- **跨结果去重**：同一张图可能出现在多个 chunk（同一 PDF 的不同页/不同块），
  用 base64 前 100 字符的哈希去重，避免响应里重复塞同一张图。
- **MIME 双重探测**：优先扩展名，扩展名不可靠时用 magic bytes 兜底，最后回退 image/png。

注意事项：
- 本模块的 ``ImageContent`` 是**项目自定义 dataclass**，不是 ``mcp.types.ImageContent``；
  只有 ``to_mcp_content()`` 才产出 SDK 类型。这样内部可以携带 caption 等附加信息。
- 占位符统一追加在全文末尾是 Loader 的简化实现（见 8.3.3），因此 ``text_offset``
  只用于定位展示，不代表图片在视觉上真的位于该位置。
"""

from __future__ import annotations

import base64
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import types

from src.core.settings import resolve_path
from src.core.types import RetrievalResult
from src.observability.logger import get_logger

logger = get_logger("modular-rag.response.multimodal_assembler")

# 扩展名 → MIME。键统一小写，查询前对后缀做 lower()。
MIME_TYPE_MAP: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
}

# 文件头 → MIME。按顺序匹配，前缀越短越容易误判的放后面。
# RIFF 容器可能是 WebP/AVI/WAV，这里按项目实际支持的图片场景归为 WebP。
MAGIC_BYTES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"RIFF", "image/webp"),
    (b"BM", "image/bmp"),
)

# 文本占位符：``[IMAGE: doc_ab12_1_1]``。group(1) 是 image_id，允许内部含空格时 strip。
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\[IMAGE:\s*([^\]]+)\]")

# 约定目录的三级解析只尝试这些图片后缀；顺序影响命中优先级（png 最常见）。
_CONVENTION_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")

# 跨结果去重时取 base64 前缀长度。100 字符足以区分不同图片，又避免对整段 base64 做哈希。
_DEDUPE_PREFIX_LENGTH = 100


@dataclass
class ImageReference:
    """一条图片引用（来自 metadata 或文本占位符）。

    Attributes:
        image_id: 图片唯一标识（Loader 生成，如 ``doc_hash_1_1``）。
        file_path: 图片落盘路径；占位符解析出的引用通常为 None。
        page: 图片所在页码（1 基）；未知为 None。
        text_offset: 占位符在 chunk 文本中的起始字符位置；未知为 None。
        text_length: 占位符字符串长度；未知为 None。
        caption: 图片说明（来自 ``metadata.image_captions`` 或结构化项）；无则 None。

    Example:
        >>> ref = ImageReference(image_id="img_1", file_path="data/images/default/img_1.png")
        >>> ref.caption is None
        True

    Note:
        ``file_path`` 可能是相对路径；真正读盘前会经 ``resolve_path`` 锚定到仓库根。
    """

    image_id: str
    file_path: str | None = None
    page: int | None = None
    text_offset: int | None = None
    text_length: int | None = None
    caption: str | None = None


@dataclass
class ImageContent:
    """项目自定义的图片内容（内部表示，非 MCP SDK 类型）。

    Attributes:
        image_id: 图片唯一标识。
        data: base64 编码后的图片字节（UTF-8 字符串）。
        mime_type: MIME 类型，如 ``"image/png"``。
        caption: 图片说明；无则 None。

    Example:
        >>> content = ImageContent(image_id="i1", data="aGVsbG8=", mime_type="image/png")
        >>> content.to_mcp_content().type
        'image'

    Note:
        内部保留 ``image_id`` / ``caption`` 是为了在 ``assemble_for_result`` 里追加
        caption 文本块；SDK 的 ImageContent 只有 data/mimeType。
    """

    image_id: str
    data: str
    mime_type: str
    caption: str | None = None

    def to_mcp_content(self) -> types.ImageContent:
        """转换为 MCP SDK 的 ``ImageContent``。

        Args:
            无。
        Returns:
            ``types.ImageContent(type="image", data=self.data, mimeType=self.mime_type)``。

        Raises:
            无。

        Note:
            SDK 的字段名是驼峰 ``mimeType``，这是 MCP 协议 schema 的要求，不能写成
            ``mime_type``。
        """
        return types.ImageContent(type="image", data=self.data, mimeType=self.mime_type)


class MultimodalAssembler:
    """把检索结果中的图片引用装配成 MCP 内容块。

    职责：
    - 从结构化 metadata 或文本占位符提取图片引用；
    - 三级路径解析定位图片文件；
    - 读盘、MIME 探测、base64 编码；
    - 生成 ImageContent（可选追加 caption 文本块），并跨结果去重。

    设计原则：
    - 图片失败一律降级：warning + 跳过，绝不抛出；
    - 数量可控：``max_images_per_result`` 防止单条结果携带几十张图撑爆响应；
    - caption 可选：``include_captions=False`` 时只发图片，不发说明文字。

    Attributes:
        _image_storage: 可注入的 ImageStorage（提供 ``get_image_path``）；可为 None。
        _max_images_per_result: 单条结果最多装配的图片数。
        _include_captions: 是否追加 caption 文本块。

    Example:
        >>> assembler = MultimodalAssembler(max_images_per_result=2)
        >>> result = RetrievalResult(chunk_id="c1", score=1.0, text="[IMAGE: i1]", metadata={})
        >>> assembler.count_images([result])
        1

    Note:
        本类不缓存已读图片：一次查询生命周期很短，缓存带来的收益小于跨查询失效的复杂度。
    """

    def __init__(
        self,
        image_storage: Any | None = None,
        max_images_per_result: int = 5,
        include_captions: bool = True,
    ) -> None:
        """构造多模态装配器。

        Args:
            image_storage: 可选 ImageStorage；需提供 ``get_image_path(image_id)``。
            max_images_per_result: 单条结果最多处理的图片数；必须为正整数。
            include_captions: 是否在有 caption 时追加文本块。

        Returns:
            None。

        Raises:
            ValueError: ``max_images_per_result`` 不是正整数时。

        Note:
            ``image_storage`` 用 ``Any`` 标注而不是具体类型，是为了避免 core.response
            依赖 ingestion.storage 的导入环；只需要鸭子类型 ``get_image_path``。
        """
        if (
            isinstance(max_images_per_result, bool)
            or not isinstance(max_images_per_result, int)
            or max_images_per_result < 1
        ):
            raise ValueError("max_images_per_result must be a positive integer")
        self._image_storage = image_storage
        self._max_images_per_result = max_images_per_result
        self._include_captions = bool(include_captions)

    @property
    def max_images_per_result(self) -> int:
        """返回单条结果的图片上限。

        Args:
            无。
        Returns:
            构造时配置的正整数。

        Raises:
            无。

        Note:
            暴露只读属性便于 ResponseBuilder / 测试断言当前策略。
        """
        return self._max_images_per_result

    def extract_image_refs(self, result: RetrievalResult) -> list[ImageReference]:
        """从单条检索结果中提取图片引用。

        Args:
            result: 检索结果；读取其 ``metadata["images"]`` 与 ``text``。

        Returns:
            :class:`ImageReference` 列表；优先使用结构化 metadata，若无有效项则解析
            文本占位符，数量受 ``max_images_per_result`` 限制。

        Raises:
            无。metadata 结构异常时返回空列表。

        Note:
            结构化引用优先是规格要求：metadata 里有 page/file_path 等丰富信息，
            占位符只能提供 image_id。两者同时存在时不会重复解析。
        """
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        caption_map = metadata.get("image_captions")
        if not isinstance(caption_map, dict):
            caption_map = {}

        # 第一优先级：结构化 images 列表。它通常由 Loader 生成，信息最完整。
        structured_refs = self._refs_from_metadata(metadata, caption_map)
        if structured_refs:
            return structured_refs

        # 第二优先级：文本占位符。没有结构化引用时（如文本被 Transform 改写后）兜底。
        text = result.text if isinstance(result.text, str) else ""
        return self._refs_from_placeholders(text, caption_map)

    def _refs_from_metadata(
        self,
        metadata: dict[str, Any],
        caption_map: dict[str, Any],
    ) -> list[ImageReference]:
        """从 ``metadata["images"]`` 构造引用列表。

        Args:
            metadata: 结果元数据。
            caption_map: ``metadata["image_captions"]``（image_id → caption）。

        Returns:
            :class:`ImageReference` 列表；无结构化图片或全部非法时返回空列表。

        Raises:
            无。

        Note:
            ``images`` 项兼容 dict 与纯字符串两种形态：旧数据可能只存了 image_id。
        """
        raw_images = metadata.get("images")
        if not isinstance(raw_images, list) or not raw_images:
            return []
        refs: list[ImageReference] = []
        for item in raw_images:
            # 达到单结果上限就停止：后面的图片即使有效也不装配，防止响应膨胀。
            if len(refs) >= self._max_images_per_result:
                break
            if isinstance(item, str):
                image_id = item.strip()
                if not image_id:
                    continue
                refs.append(
                    ImageReference(
                        image_id=image_id,
                        caption=self._lookup_caption(caption_map, image_id),
                    )
                )
                continue
            if not isinstance(item, dict):
                logger.warning("Skipping malformed image metadata: %r", item)
                continue
            raw_image_id = item.get("id") or item.get("image_id")
            if not raw_image_id:
                logger.warning("Skipping image metadata without id: %r", item)
                continue
            image_id = str(raw_image_id)
            # 路径键在不同 Loader/旧版本里叫法不一，依次尝试。
            file_path = item.get("path") or item.get("file_path") or item.get("image_path")
            caption = item.get("caption") or self._lookup_caption(caption_map, image_id)
            refs.append(
                ImageReference(
                    image_id=image_id,
                    file_path=str(file_path) if file_path else None,
                    page=self._coerce_int(item.get("page")),
                    text_offset=self._coerce_int(item.get("text_offset")),
                    text_length=self._coerce_int(item.get("text_length")),
                    caption=str(caption) if caption else None,
                )
            )
        return refs

    def _refs_from_placeholders(
        self,
        text: str,
        caption_map: dict[str, Any],
    ) -> list[ImageReference]:
        """从文本中的 ``[IMAGE: id]`` 占位符构造引用列表。

        Args:
            text: chunk 正文。
            caption_map: image_id → caption 的映射。

        Returns:
            引用列表；无占位符时返回空列表。

        Raises:
            无。

        Note:
            ``finditer`` 而不是 ``findall``：需要 ``match.start()/end()`` 记录占位符位置，
            供前端高亮"图片在这个 chunk 的哪个位置"。
        """
        refs: list[ImageReference] = []
        for match in IMAGE_PLACEHOLDER_PATTERN.finditer(text):
            if len(refs) >= self._max_images_per_result:
                break
            image_id = match.group(1).strip()
            if not image_id:
                continue
            refs.append(
                ImageReference(
                    image_id=image_id,
                    text_offset=match.start(),
                    text_length=len(match.group(0)),
                    caption=self._lookup_caption(caption_map, image_id),
                )
            )
        return refs

    @staticmethod
    def _lookup_caption(caption_map: dict[str, Any], image_id: str) -> str | None:
        """从 caption 映射中取说明文本。

        Args:
            caption_map: image_id → caption 的 dict。
            image_id: 图片标识。

        Returns:
            caption 字符串；不存在或为空时返回 None。

        Raises:
            无。

        Note:
            空字符串按"没有 caption"处理，避免在响应里追加空的 Caption 文本块。
        """
        caption = caption_map.get(image_id)
        if caption is None:
            return None
        text = str(caption).strip()
        return text or None

    @staticmethod
    def _coerce_int(value: Any) -> int | None:
        """把可选的页码/偏移量转换为 int。

        Args:
            value: 原始值（int / str / None）。

        Returns:
            转换成功返回 int；None 或无法转换返回 None。

        Raises:
            无。

        Note:
            bool 是 int 子类，True 会变成 1，但页码字段不会出现 bool，交给 int() 处理即可。
        """
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def resolve_image_path(
        self,
        ref: ImageReference,
        collection: str | None = None,
    ) -> Path | None:
        """三级解析图片文件路径。

        Args:
            ref: 图片引用。
            collection: 集合名，用于约定目录回退；None 时用 ``"default"``。

        Returns:
            存在的图片 ``Path``；三级都失败时返回 None。

        Raises:
            无。路径拼接/存在性检查的异常都被捕获并降级。

        Note:
            三级顺序（规格 7.10）：① ref.file_path 直接存在；② ImageStorage
            ``get_image_path``；③ ``data/images/{collection}/{image_id}{ext}``。
            顺序不能反：Loader 记录的路径最准确，约定目录只是最后兜底。
        """
        # 第一级：显式路径。相对路径经 resolve_path 锚定仓库根，保证 CWD 无关。
        if ref.file_path:
            try:
                explicit = resolve_path(ref.file_path)
                if explicit.is_file():
                    return explicit
            except Exception as exc:  # noqa: BLE001 - 路径异常降级到下一级
                logger.warning("Invalid image path %r: %s", ref.file_path, exc)

        # 第二级：ImageStorage 的 SQLite 索引。它可能返回 str/Path，统一转 Path 校验。
        if self._image_storage is not None:
            try:
                indexed = self._image_storage.get_image_path(ref.image_id)
                if indexed:
                    indexed_path = Path(indexed)
                    if not indexed_path.is_absolute():
                        indexed_path = resolve_path(indexed_path)
                    if indexed_path.is_file():
                        return indexed_path
            except Exception as exc:  # noqa: BLE001 - 仓储查询失败不影响下一级
                logger.warning("ImageStorage lookup failed for %s: %s", ref.image_id, exc)

        # 第三级：约定目录。逐个后缀尝试，命中即返回；全部不存在则 None。
        active_collection = collection or "default"
        for extension in _CONVENTION_EXTENSIONS:
            conventional = resolve_path(
                f"data/images/{active_collection}/{ref.image_id}{extension}"
            )
            if conventional.is_file():
                return conventional

        logger.warning("Image %s not found in any storage location", ref.image_id)
        return None

    def load_image(self, file_path: str | Path) -> ImageContent | None:
        """读取图片文件并编码为内部 :class:`ImageContent`。

        Args:
            file_path: 图片路径（绝对或相对仓库根）。

        Returns:
            内部 ``ImageContent``；文件不存在/为空/读取异常时返回 None。

        Raises:
            无。**图片失败绝不破坏文本响应**，因此这里捕获所有异常。

        Note:
            返回对象的 ``image_id`` 取自文件名 stem、``caption`` 为 None；真正装配时
            ``_collect_images`` 会用具名引用里的 image_id/caption 重建对象。
        """
        path = Path(file_path)
        # 相对路径统一按仓库根解析，避免从不同 CWD 启动时找不到同一张图。
        if not path.is_absolute():
            path = resolve_path(path)
        try:
            if not path.is_file():
                logger.warning("Image file does not exist: %s", path)
                return None
            data = path.read_bytes()
            if not data:
                logger.warning("Image file is empty: %s", path)
                return None
            mime_type = self._detect_mime_type(path, data)
            encoded = base64.b64encode(data).decode("utf-8")
            return ImageContent(
                image_id=path.stem,
                data=encoded,
                mime_type=mime_type,
                caption=None,
            )
        except Exception as exc:  # noqa: BLE001 - 图片失败只降级
            logger.warning("Failed to load image %s: %s", path, exc)
            return None

    @staticmethod
    def _detect_mime_type(file_path: Path, data: bytes) -> str:
        """探测图片 MIME 类型。

        Args:
            file_path: 图片路径（用于扩展名判断）。
            data: 文件字节（用于 magic bytes 判断）。

        Returns:
            MIME 字符串；无法识别时回退 ``"image/png"``。

        Raises:
            无。

        Note:
            扩展名优先是因为它最便宜且通常正确；但下载/重命名的文件可能后缀错误，
            因此再用 magic bytes 兜底。RIFF 容器只有 ``data[8:12] == b"WEBP"`` 才是
            WebP，其余 RIFF（AVI/WAV）按项目场景仍归 WebP，属于可接受的简化。
        """
        # 第一优先级：扩展名。
        suffix = file_path.suffix.lower()
        if suffix in MIME_TYPE_MAP:
            return MIME_TYPE_MAP[suffix]

        # 第二优先级：magic bytes。只读文件头，成本极低。
        for magic, mime_type in MAGIC_BYTES:
            if data.startswith(magic):
                return mime_type

        # 兜底：未知格式按 PNG 处理（MCP 客户端至少有机会尝试解码）。
        return "image/png"

    def _collect_images(
        self,
        result: RetrievalResult,
        collection: str | None = None,
    ) -> list[ImageContent]:
        """解析并加载单条结果中的全部图片。

        Args:
            result: 检索结果。
            collection: 集合名，用于约定目录回退。

        Returns:
            内部 ``ImageContent`` 列表（已带 image_id/caption）；失败图片被跳过。

        Raises:
            无。

        Note:
            这是 ``assemble`` 与 ``assemble_for_result`` 的共用内核：分离"读图"与
            "生成内容块"，让跨结果去重可以在内部对象上做，而不必解码 MCP 块。
        """
        images: list[ImageContent] = []
        for ref in self.extract_image_refs(result):
            resolved = self.resolve_image_path(ref, collection)
            if resolved is None:
                continue
            loaded = self.load_image(resolved)
            if loaded is None:
                continue
            # 用引用里的 image_id/caption 重建：文件名 stem 可能被重命名，引用才是权威。
            images.append(
                ImageContent(
                    image_id=ref.image_id,
                    data=loaded.data,
                    mime_type=loaded.mime_type,
                    caption=ref.caption,
                )
            )
        return images

    def assemble_for_result(
        self,
        result: RetrievalResult,
        collection: str | None = None,
    ) -> list[types.ImageContent | types.TextContent]:
        """装配单条结果的内容块（图片 + 可选 caption）。

        Args:
            result: 检索结果。
            collection: 集合名，用于图片路径回退。

        Returns:
            MCP 内容块列表：每张图片一个 ``types.ImageContent``；``include_captions``
            为 True 且有 caption 时，紧跟一个 ``types.TextContent``。

        Raises:
            无。

        Note:
            caption 文本块放在图片之后，客户端按顺序渲染时先看到图、再看到说明。
        """
        blocks: list[types.ImageContent | types.TextContent] = []
        for image in self._collect_images(result, collection):
            blocks.append(image.to_mcp_content())
            if self._include_captions and image.caption:
                blocks.append(
                    types.TextContent(
                        type="text",
                        text=f"**Image Caption ({image.image_id}):** {image.caption}",
                    )
                )
        return blocks

    def assemble(
        self,
        results: list[RetrievalResult],
        collection: str | None = None,
    ) -> list[types.ImageContent | types.TextContent]:
        """聚合多条结果的图片，并按 base64 前缀哈希跨结果去重。

        Args:
            results: 检索结果列表。
            collection: 集合名，用于图片路径回退。

        Returns:
            MCP 内容块列表：去重后的图片 + 其 caption 文本块，顺序按结果/引用出现顺序。

        Raises:
            无。单条结果解析失败只跳过该结果。

        Note:
            去重键是 ``base64[:100]`` 的 SHA256：同一张图在多个 chunk 中重复出现时只
            发送一次，避免响应体积翻倍。caption 不参与去重（同一张图在不同 chunk 的
            caption 可能不同，按首次出现的 caption 展示）。
        """
        blocks: list[types.ImageContent | types.TextContent] = []
        seen_digests: set[str] = set()
        if not isinstance(results, list):
            return blocks
        for result in results:
            for image in self._collect_images(result, collection):
                digest = hashlib.sha256(
                    image.data[:_DEDUPE_PREFIX_LENGTH].encode("utf-8")
                ).hexdigest()
                if digest in seen_digests:
                    continue
                seen_digests.add(digest)
                blocks.append(image.to_mcp_content())
                if self._include_captions and image.caption:
                    blocks.append(
                        types.TextContent(
                            type="text",
                            text=f"**Image Caption ({image.image_id}):** {image.caption}",
                        )
                    )
        return blocks

    def has_images(self, result: RetrievalResult) -> bool:
        """判断单条结果是否包含图片引用。

        Args:
            result: 检索结果。

        Returns:
            True 表示 metadata.images 非空或文本中存在 ``[IMAGE: ...]`` 占位符。

        Raises:
            无。

        Note:
            只做快速判定，不解析路径、不读盘；ResponseBuilder 用它决定是否创建装配器。
        """
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        raw_images = metadata.get("images")
        if isinstance(raw_images, (list, tuple)) and raw_images:
            return True
        if isinstance(result.text, str) and IMAGE_PLACEHOLDER_PATTERN.search(result.text):
            return True
        return False

    def count_images(self, results: list[RetrievalResult]) -> int:
        """统计结果列表中引用的图片总数（未去重）。

        Args:
            results: 检索结果列表。

        Returns:
            所有结果 ``extract_image_refs`` 数量之和；非列表输入返回 0。

        Raises:
            无。

        Note:
            统计的是"引用数"而非"可加载数"：调用方若需要实际可加载数量，应使用
            ``assemble`` 的长度。
        """
        if not isinstance(results, list):
            return 0
        total = 0
        for result in results:
            total += len(self.extract_image_refs(result))
        return total
