"""PDF Loader：用 MarkItDown 把 PDF 转成 Markdown，并把内嵌图片抽取落盘。

为什么存在这个模块
------------------
PDF 是知识库的主要输入，但它是二进制排版格式，既不能直接切分也不能直接编码。本模块是
摄取流水线 Stage 2（load）的唯一 PDF 入口，一次完成两件事：

    PDF ──MarkItDown──> 规范化 Markdown 文本
        └──PyMuPDF ──> 原始图片文件 + 文中 [IMAGE: image_id] 占位符

文本交给 Splitter 切分，图片交给 ImageCaptioner 打标、MultimodalAssembler 做多模态
召回；两者通过 ``metadata["images"]`` 与占位符建立对应关系。

设计原则：
- **依赖分层**：MarkItDown 是硬依赖（没有它就无法解析 PDF，构造期即 ImportError）；
  PyMuPDF 是软依赖（缺失只降级为纯文本并 warning）；PIL 仅用于读尺寸，失败置 (0,0)。
- **降级不阻断**：图片提取整体失败只 warning，仍然返回可用的纯文本——图片是增强项，
  不是摄取成功的必要条件。
- **内容寻址**：``doc_id`` 与图片子目录都由文件 SHA256 派生，同一文件重复摄取落到同一
  目录、同一 ID，与 FileIntegrity 共同保证幂等。
- **原始字节不转码**：PDF 内嵌图可能是 JPEG/PNG/...，转码既损失质量又无必要，直接按
  原始扩展名落盘；压缩是 Vision 层的职责。

注意事项：
- MarkItDown 的导入放在模块级 try/except 中：缺包时**模块本身仍可导入**，只有真正
  构造 ``PdfLoader()`` 时才抛 ImportError。否则 ``src.libs.loader`` 包会连带导入失败，
  测试也无法用 mock 替换解析器。
- 「占位符统一追加到全文末尾」是规格 8.3.3 的既定简化：不按真实页边界插入。因此
  ``text_offset`` 表示"该占位符在最终 text 中的追加位置"，而不是"图片在原 PDF 中的
  字符位置"。
- 本模块的 SHA256 用 **8KB** 分块；FileIntegrity 用 **64KB** 分块（规格 8.9 第 9 条）。
  两者算的都是全文哈希、结果一致，分块大小不同是规格要求，**不要统一**。
- 图片 ID 的页码与页内序号都是 **1 基**（规格 8.9 第 10 条）；``position["index"]``
  则是 0 基页内序号，两者并存是既定契约。
"""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path
from typing import Any

from PIL import Image

from src.core.settings import resolve_path
from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader
from src.observability.logger import get_logger

logger = get_logger("modular-rag.libs.loader.pdf")

# 计算文档哈希时的读取分块：8KB（规格 8.3.3）。大 PDF 不整块读入内存。
_HASH_CHUNK_SIZE = 8192

# 默认图片根目录（相对路径）；pipeline 会传入 data/images/{collection} 覆盖它。
_DEFAULT_IMAGE_STORAGE_DIR = "data/images"

# 标题提取的扫描行数：优先在前 20 行找一级标题，找不到再回退前 10 行的首个非空行。
_TITLE_HEADING_LINES = 20
_TITLE_FALLBACK_LINES = 10

# Markdown 一级标题前缀（注意 "# " 带空格，避免把 "#hashtag" 误判为标题）。
_HEADING_PREFIX = "# "


# ---------------------------------------------------------------------------
# 依赖探测（模块级）
#
# MarkItDown 是硬依赖，但导入失败**不能**让模块导入失败——否则 src.libs.loader 整包
# 不可用，测试无法 mock，环境缺包时的报错也会变成难以定位的 ImportError 链。
# 因此这里只记录可用性标志，真正的 ImportError 推迟到 PdfLoader.__init__。
# ---------------------------------------------------------------------------
try:
    from markitdown import MarkItDown

    MARKITDOWN_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - 仅在未安装 markitdown[pdf] 时命中
    MarkItDown = None  # type: ignore[assignment,misc]
    MARKITDOWN_AVAILABLE = False


# PyMuPDF 是软依赖：缺失时只跳过图片提取。规格写的是 ``fitz``，但新版本推荐
# ``import pymupdf``，因此先试 fitz、再退回 pymupdf，两者都失败才禁用它。
# fitz 1.28 导入时会发 FutureWarning（提示改用 pymupdf），这里局部静默——否则每次
# 启动都会在 MCP 的 stderr 日志里刷一条与业务无关的弃用警告。
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        import fitz as _fitz

    PYMUPDF_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - 只有两个包都缺失时才走这里
    try:
        import pymupdf as _fitz

        PYMUPDF_AVAILABLE = True
    except ImportError:
        _fitz = None  # type: ignore[assignment]
        PYMUPDF_AVAILABLE = False


class PdfLoader(BaseLoader):
    """把 PDF 解析为 Markdown 正文 + 图片占位符的 Loader 实现。

    职责：校验 PDF 路径、计算内容哈希、调用 MarkItDown 抽取文本、按需用 PyMuPDF 抽取
    内嵌图片并写入 ``{image_storage_dir}/{doc_hash}/``，最终组装成 :class:`Document`。

    设计原则：
    - **文本优先**：文本解析失败才是致命的（RuntimeError）；图片失败一律降级为纯文本。
    - **内容寻址**：``doc_id = doc_<sha256前16位>``，图片目录用完整 64 位哈希，重复摄取
      不会产生第二份数据。
    - **可配置**：是否抽图、图片落盘根目录都由构造函数注入，pipeline 按 collection
      传入 ``resolve_path("data/images/{collection}")``。

    Attributes:
        extract_images: 是否抽取 PDF 内嵌图片；False 时只输出文本。
        image_storage_dir: 图片根目录的绝对路径；实际落盘为
            ``<image_storage_dir>/<doc_hash>/<image_id>.<ext>``。

    Example:
        >>> loader = PdfLoader(extract_images=False)
        >>> doc = loader.load("documents/demo.pdf")  # doctest: +SKIP
        >>> doc.metadata["doc_type"]  # doctest: +SKIP
        'pdf'
        >>> doc.id.startswith("doc_")  # doctest: +SKIP
        True

    Note:
        图片元数据项的字段是跨模块契约（MultimodalAssembler 依赖）::

            {"id": str, "path": str, "page": int, "text_offset": int,
             "text_length": int,
             "position": {"width": int, "height": int, "page": int, "index": int}}

        ``page`` 为 1 基页码，``position["index"]`` 为 0 基页内图序号。
    """

    def __init__(
        self,
        extract_images: bool = True,
        image_storage_dir: str | Path = _DEFAULT_IMAGE_STORAGE_DIR,
    ) -> None:
        """构造 PDF Loader。

        Args:
            extract_images: 是否抽取内嵌图片，默认 True；False 时完全跳过 PyMuPDF。
            image_storage_dir: 图片根目录；相对路径经 :func:`resolve_path` 解析，
                绝对路径原样使用。实际图片写入其下的 ``<doc_hash>/`` 子目录。

        Returns:
            无（构造函数返回实例本身）。

        Raises:
            ImportError: MarkItDown 未安装时（PDF 解析的硬依赖，缺失无法工作）。

        Note:
            PyMuPDF / PIL 缺失不会在这里抛错，只会在抽取图片时降级：
            PyMuPDF 缺失整段跳过，PIL 读尺寸失败则宽高记为 0。
        """
        # Step 1: 硬依赖检查——MarkItDown 缺失时给出可操作的安装命令，而不是后续神秘报错。
        if not MARKITDOWN_AVAILABLE:
            raise ImportError(
                "MarkItDown is required by PdfLoader but is not installed. "
                "Install it with: pip install 'markitdown[pdf]'"
            )

        # Step 2: 保存配置；图片目录锚定仓库根，保证从任意 CWD 启动都落到同一位置。
        self.extract_images: bool = bool(extract_images)
        self.image_storage_dir: Path = resolve_path(image_storage_dir)

        # Step 3: 构造 MarkItDown 转换器（初始化有少量开销，只做一次）。
        self._markitdown: Any = MarkItDown()

        # Step 4: 软依赖缺失只 warning——纯文本解析仍然可用，不能让构造失败。
        if not PYMUPDF_AVAILABLE:
            logger.warning("PyMuPDF is not available; PDF image extraction is disabled")

    def load(self, file_path: str | Path) -> Document:
        """解析 PDF 并返回 Document（严格按规格 8.3.3 的八步顺序）。

        Args:
            file_path: PDF 文件路径；相对路径按仓库根解析。

        Returns:
            :class:`Document`。``metadata`` 固定含 ``source_path`` / ``doc_type`` /
            ``doc_hash``；提取到标题时含 ``title``；图片非空时含 ``images``。

        Raises:
            FileNotFoundError: 文件不存在时。
            ValueError: 路径不是常规文件，或扩展名不是 ``.pdf`` 时。
            RuntimeError: MarkItDown 解析失败时（文本解析失败是致命的）。

        Note:
            图片提取是"尽力而为"：``_extract_and_process_images`` 内部已处理大部分异常，
            这里再包一层 try/except 作为双保险，保证图片问题永远不会拖垮文本摄取。
        """
        # Step 1: 校验文件存在且是常规文件，然后强制 PDF 后缀（大小写不敏感）。
        path = self._validate_file(file_path)
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Unsupported file format '{path.suffix}': PdfLoader only accepts .pdf")

        # Step 2: 内容哈希是 doc_id 与图片目录的共同来源；取前 16 位做可读的 doc_id。
        doc_hash = self._compute_file_hash(path)
        doc_id = f"doc_{doc_hash[:16]}"

        # Step 3: MarkItDown 文本解析——失败即致命，包装成 RuntimeError 并保留原始堆栈。
        try:
            result = self._markitdown.convert(str(path))
            # 新版 MarkItDown 返回带 text_content 的结果对象；旧版/异常实现退化为 str()。
            text = result.text_content if hasattr(result, "text_content") else str(result)
        except Exception as exc:
            raise RuntimeError(f"PDF parsing failed: {exc}") from exc

        # Step 4: metadata 初始化——source_path 是 Document 的强制字段，doc_hash 供溯源。
        metadata: dict[str, Any] = {
            "source_path": str(path),
            "doc_type": "pdf",
            "doc_hash": doc_hash,
        }

        # Step 5: 标题提取（前 20 行一级标题 → 前 10 行首个非空行 → 不设 title 键）。
        title = self._extract_title(text)
        if title:
            metadata["title"] = title

        # Step 6: 图片提取整体包 try/except——任何异常只 warning，继续用纯文本。
        images: list[dict[str, Any]] = []
        if self.extract_images:
            try:
                text, images = self._extract_and_process_images(path, text, doc_hash)
            except Exception as exc:
                logger.warning(
                    f"Image extraction failed for '{path}', falling back to text-only: {exc}"
                )
                images = []

        # Step 7: 只有真的抽到图片才写 images 键，避免下游看到空列表时误判"支持但无图"。
        if images:
            metadata["images"] = images

        # Step 8: 组装 Document。id 来自内容哈希，同一文件任何时候都是同一个 id。
        return Document(id=doc_id, text=text, metadata=metadata)

    @staticmethod
    def _compute_file_hash(file_path: str | Path) -> str:
        """计算 PDF 文件的 SHA256（8KB 分块流式读取）。

        Args:
            file_path: 已解析的 PDF 路径。

        Returns:
            64 位小写十六进制摘要。

        Raises:
            OSError: 文件读取失败时（``IOError`` 即 ``OSError`` 的别名）。

        Note:
            与 FileIntegrityChecker 的 64KB 分块不同（规格 8.9 第 9 条），但两者都是
            全文哈希，对同一文件返回一致结果。
        """
        # Step 1: 增量哈希，避免把整个 PDF 读进内存。
        hasher = hashlib.sha256()
        with Path(file_path).open("rb") as handle:
            # Step 2: iter 的哨兵是空字节串，读到文件末尾自动停止。
            for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE), b""):
                hasher.update(chunk)

        # Step 3: hexdigest 小写定长，可直接用于目录名与 ID 前缀。
        return hasher.hexdigest()

    @staticmethod
    def _extract_title(text: str) -> str | None:
        """从 Markdown 文本中提取文档标题。

        Args:
            text: MarkItDown 输出的 Markdown 正文。

        Returns:
            标题字符串；两级回退都没有命中时返回 None（调用方据此不写 title 键）。

        Raises:
            无。纯字符串扫描，不抛业务异常。

        Note:
            第一优先级是前 20 行内的首个 ``# `` 一级标题（Markdown 语义最可靠）；
            第二优先级是前 10 行首个非空行（覆盖 MarkItDown 把标题输出成纯文本的情况）。
        """
        lines = text.splitlines()

        # Step 1: 优先找一级标题——"# " 带空格，排除 "#hashtag" 这类普通文本。
        for line in lines[:_TITLE_HEADING_LINES]:
            candidate = line.strip()
            if candidate.startswith(_HEADING_PREFIX):
                title = candidate[len(_HEADING_PREFIX):].strip()
                # 空标题（"# "）不算命中，继续向后扫描。
                if title:
                    return title

        # Step 2: 回退到前 10 行的首个非空行——很多 PDF 的首行就是标题纯文本。
        for line in lines[:_TITLE_FALLBACK_LINES]:
            candidate = line.strip()
            if candidate:
                return candidate

        # Step 3: 全是空行/空文档 → 不设 title，让下游按"无标题"处理。
        return None

    def _extract_and_process_images(
        self, file_path: Path, text: str, doc_hash: str
    ) -> tuple[str, list[dict[str, Any]]]:
        """抽取 PDF 内嵌图片、落盘并追加占位符（规格 8.3.3 图片算法）。

        Args:
            file_path: 已校验的 PDF 绝对路径。
            text: MarkItDown 解析出的 Markdown 正文（图片占位符会追加到其末尾）。
            doc_hash: 文件 SHA256（64 位），决定图片目录与 image_id 前缀。

        Returns:
            ``(new_text, images_metadata)``。任何整体失败都返回**原始** ``text`` 与空列表；
            成功时 ``new_text`` 是追加了若干 ``[IMAGE: id]`` 占位符的正文。

        Raises:
            无。所有异常在方法内降级为 warning，这是"图片失败不阻断摄取"的落点。

        Note:
            占位符统一追加到全文末尾，而不是按真实页边界插入（规格既定简化）。
            ``text_offset`` 在追加**之前**记录为 ``len(text) + 1``，即占位符首字符在
            最终 text 中的 0-based 位置（前面还有一个换行符）。
        """
        # Step 0: 先留住原始文本——整体失败时必须返回"未追加任何占位符"的原文。
        original_text = text

        # Step 1: 软依赖缺失 → 直接返回原文；warning 已在构造期打过，这里保持安静。
        if not PYMUPDF_AVAILABLE:
            return original_text, []

        # Step 2: 图片目录 = {image_storage_dir}/{doc_hash}/，按内容寻址避免重名。
        image_dir = self.image_storage_dir / doc_hash
        try:
            image_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning(f"Cannot create image directory '{image_dir}': {exc}")
            return original_text, []

        # Step 3: 打开 PDF——打不开属于整体失败，返回原文（文本早已解析成功）。
        try:
            document = _fitz.open(str(file_path))
        except Exception as exc:
            logger.warning(f"Cannot open PDF for image extraction '{file_path}': {exc}")
            return original_text, []

        images: list[dict[str, Any]] = []
        try:
            # Step 4: 逐页枚举（page_num 为 0 基，输出时统一 +1 转 1 基）。
            for page_num, page in enumerate(document):
                try:
                    page_images = page.get_images(full=True)
                except Exception as exc:
                    # 单页取图清单失败 → 跳过该页，不影响其他页。
                    logger.warning(
                        f"Failed to list images on page {page_num + 1} of '{file_path}': {exc}"
                    )
                    continue

                # Step 5: 逐图处理（img_index 为页内 0 基序号，image_id 用 1 基）。
                for img_index, image_info in enumerate(page_images):
                    try:
                        # xref 是 PDF 内部对象编号，get_images(full=True) 的第一项即它。
                        xref = image_info[0]
                        image_dict = document.extract_image(xref)
                        image_bytes = image_dict["image"]
                        extension = image_dict.get("ext", "png")

                        # 1 基页码/序号：{doc_hash前8}_{page}_{seq}（规格 8.9 第 10 条）。
                        image_id = f"{doc_hash[:8]}_{page_num + 1}_{img_index + 1}"
                        image_path = image_dir / f"{image_id}.{extension}"

                        # 原始字节直写，不转码——压缩/格式转换交给 Vision 层。
                        image_path.write_bytes(image_bytes)

                        # 尺寸读取失败只影响 position，不影响图片本身。
                        width, height = self._read_image_size(image_path)

                        # Step 6: 占位符统一追加到末尾；offset 必须在追加前计算。
                        placeholder = f"[IMAGE: {image_id}]"
                        text_offset = len(text) + 1
                        text += f"\n{placeholder}\n"

                        # Step 7: 元数据项字段与顺序按 5.1 / 8.3.3 契约组装。
                        images.append(
                            {
                                "id": image_id,
                                "path": self._format_image_path(image_path),
                                "page": page_num + 1,
                                "text_offset": text_offset,
                                "text_length": len(placeholder),
                                "position": {
                                    "width": width,
                                    "height": height,
                                    "page": page_num + 1,
                                    "index": img_index,
                                },
                            }
                        )
                    except Exception as exc:
                        # Step 8: 单图失败（坏对象/写盘失败）只 warning 并继续下一张。
                        logger.warning(
                            f"Failed to extract image {img_index} on page {page_num + 1} "
                            f"of '{file_path}': {exc}"
                        )
                        continue
        except Exception as exc:
            # 整体失败（如 document 迭代器异常）→ 返回原始 text，丢弃已收集的元数据。
            logger.warning(f"Image extraction aborted for '{file_path}': {exc}")
            return original_text, []
        finally:
            # 无论如何都要关闭文档句柄，否则 PDF 文件在 Windows 上会被锁住。
            try:
                document.close()
            except Exception:
                pass

        return text, images

    @staticmethod
    def _read_image_size(image_path: Path) -> tuple[int, int]:
        """用 PIL 读取图片宽高。

        Args:
            image_path: 已落盘的图片路径。

        Returns:
            ``(width, height)``；读取失败返回 ``(0, 0)``。

        Raises:
            无。尺寸只是元数据增强项，任何失败都不应中断图片抽取。

        Note:
            不在这里做解码校验：PIL 已经在 open 时校验文件头，能打开就说明图片基本有效。
        """
        try:
            # Step 1: 上下文管理器确保文件句柄及时释放（Windows 上尤其重要）。
            with Image.open(image_path) as image:
                width, height = image.size

            # Step 2: 统一转 int，避免某些插件返回非内置整数类型污染 metadata。
            return int(width), int(height)
        except Exception as exc:
            # Step 3: 读取失败置 (0,0)——下游只需知道"尺寸未知"，不需要异常。
            logger.warning(f"Failed to read image size for '{image_path}': {exc}")
            return 0, 0

    @staticmethod
    def _format_image_path(image_path: Path) -> str:
        """把图片绝对路径格式化为"优先相对 CWD"的字符串。

        Args:
            image_path: 图片绝对路径。

        Returns:
            相对当前工作目录的路径字符串；跨盘符等无法相对化时返回绝对路径字符串。

        Raises:
            无。``os.path.relpath`` 的 ValueError 在这里被兜底。

        Note:
            相对路径更短、更适合写进 metadata 与 trace；但 Windows 上图片目录与 CWD
            不在同一盘符时 ``relpath`` 会抛 ValueError，此时必须退回绝对路径。
        """
        try:
            # Step 1: 优先返回相对 CWD 的表示（Dashboard 展示更友好）。
            return os.path.relpath(image_path, Path.cwd())
        except (OSError, ValueError):
            # Step 2: 跨盘符/异常路径 → 绝对路径，保证信息不丢失。
            return str(image_path)
