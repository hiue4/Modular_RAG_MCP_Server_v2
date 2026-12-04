"""生成"博主介绍"测试 PDF（含中文正文、头像图片、数据卡片与统计表）。

为什么存在这个脚本
------------------
PDF Loader 需要一份**版式简单、文本连续**的样例来验证"文本抽取 + 图片占位符注入"：
博客介绍页正好符合——标题、个人简介、几段正文、一张头像图、一个统计表格。
它也是 Dashboard 演示与 `test_loader_pdf_contract` 的默认素材。

设计原则：
- **CWD 无关**：输出目录由 ``Path(__file__).resolve().parent`` 推导，从任意目录运行
  都落到 ``tests/fixtures/sample_documents/``。
- **无外部素材**：头像/装饰图用 PyMuPDF 的 Pixmap 现场绘制，仓库不存二进制图片。
- **中文字体内置**：使用 PyMuPDF 自带的 ``china-s``（Droid Sans Fallback），不依赖系统字体。
- **可重复执行**：同名输出直接覆盖，脚本幂等。

注意事项：
- PDF 是**派生测试素材**，不要提交进仓库（体积）；需要时运行本脚本生成，用完删除。
- 脚本允许 ``print`` 进度（规格 2.4 的禁令只针对 MCP Server 进程内 stdout）。
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pymupdf

# 输出文件名（与 golden_test_set / conftest 的 sample_documents 约定一致）。
OUTPUT_NAME = "blogger_intro.pdf"

# A4 尺寸（单位 pt，1pt = 1/72 inch）。
PAGE_WIDTH = 595
PAGE_HEIGHT = 842

# 中文字体在 PDF 内部的资源名（先 insert_font，再用它写文本）。
CJK_FONT_NAME = "china-s"

# 页面配色（RGB 0-1 浮点，PyMuPDF 绘图 API 使用）。
_ACCENT = (0.16, 0.42, 0.72)
_ACCENT_LIGHT = (0.90, 0.94, 0.99)
_TEXT_DARK = (0.12, 0.14, 0.18)
_TEXT_MUTED = (0.38, 0.42, 0.48)


def _configure_stdio() -> None:
    """把 stdout/stderr 切到 UTF-8，避免 Windows 控制台把中文进度打成乱码。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。``reconfigure`` 不可用或流已关闭时静默跳过。
    """
    # Step 1: 逐个标准流检查编码；已是 UTF-8 的流（pytest capture / 现代终端）无需重包。
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if encoding == "utf8":
            continue
        # Step 2: 优先用 TextIOWrapper 包底层 buffer（规格 2.4 的 Windows 防乱码写法）。
        buffer = getattr(stream, "buffer", None)
        if buffer is not None:
            try:
                setattr(
                    sys,
                    stream_name,
                    io.TextIOWrapper(
                        buffer,
                        encoding="utf-8",
                        errors="replace",
                        line_buffering=True,
                    ),
                )
                continue
            except (ValueError, OSError):
                pass
        # Step 3: 没有 buffer（StringIO 等）时退化为 reconfigure；再失败就静默跳过。
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


def _output_dir() -> Path:
    """返回样例 PDF 的输出目录（``tests/fixtures/sample_documents``）。

    Args:
        无。

    Returns:
        已 resolve 的绝对目录 Path；不存在时由调用方创建。

    Raises:
        无。
    """
    # 本脚本位于 tests/fixtures/，同级 sample_documents 就是输出目录。
    return Path(__file__).resolve().parent / "sample_documents"


def _build_avatar_pixmap(size: int = 240) -> pymupdf.Pixmap:
    """用纯 RGB 像素块绘制一张"头像"占位图（渐变背景 + 深色边框）。

    Args:
        size: 图片边长（像素）；默认 240，足够 1:1 嵌入头像框。

    Returns:
        可直接传给 ``page.insert_image(..., pixmap=...)`` 的 Pixmap。

    Raises:
        无。PyMuPDF 构造 Pixmap 失败属于环境损坏，交由上层异常暴露。

    Note:
        不引入 Pillow：PyMuPDF 自带的 Pixmap 足以画渐变与色块，减少 fixture 脚本依赖。
    """
    # Step 1: 创建 RGB、无 alpha 的空白位图。
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, size, size), False)
    # Step 2: 逐行填渐变（从浅蓝到深蓝），形成"头像背景"。
    for y_pos in range(size):
        ratio = y_pos / max(size - 1, 1)
        color = (
            int(214 - 120 * ratio),
            int(230 - 120 * ratio),
            int(248 - 90 * ratio),
        )
        pixmap.set_rect(pymupdf.IRect(0, y_pos, size, y_pos + 1), color)
    # Step 3: 画一个深色 "人形" 色块，让图片一眼可辨认为头像而非纯色块。
    pixmap.set_rect(pymupdf.IRect(size // 4, size // 3, size * 3 // 4, size * 4 // 5), (40, 58, 92))
    pixmap.set_rect(pymupdf.IRect(size * 3 // 8, size // 6, size * 5 // 8, size // 3), (238, 226, 214))
    # Step 4: 四周描一圈深色边框，嵌入 PDF 后边界清晰。
    border = max(size // 60, 2)
    pixmap.set_rect(pymupdf.IRect(0, 0, size, border), (24, 32, 48))
    pixmap.set_rect(pymupdf.IRect(0, size - border, size, size), (24, 32, 48))
    pixmap.set_rect(pymupdf.IRect(0, 0, border, size), (24, 32, 48))
    pixmap.set_rect(pymupdf.IRect(size - border, 0, size, size), (24, 32, 48))
    return pixmap


def _embed_cjk_font(page: pymupdf.Page) -> pymupdf.Font:
    """把内置中文字体注册到页面，返回字体对象供后续调用复用。

    Args:
        page: 目标页面。

    Returns:
        已注册的 ``pymupdf.Font``；后续 ``insert_textbox`` 用 ``fontname=CJK_FONT_NAME``。

    Raises:
        无。字体缺失时回退到 Helvetica（英文仍可渲染）。
    """
    # Step 1: 优先使用 PyMuPDF 自带 CJK 字体（跨平台随 wheel 分发）。
    try:
        font = pymupdf.Font(CJK_FONT_NAME)
    except Exception:  # noqa: BLE001 - 字体缺失属于环境差异，降级即可
        font = pymupdf.Font("helv")
    # Step 2: 注册到页面资源字典，之后按名字引用（每页都要注册一次）。
    page.insert_font(fontname=CJK_FONT_NAME, fontbuffer=font.buffer)
    return font


def _write_paragraph(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    *,
    fontsize: float = 10.5,
    color: tuple[float, float, float] = _TEXT_DARK,
) -> float:
    """在给定矩形内写一段自动换行中文文本。

    Args:
        page: 目标页面。
        rect: 文本框（超出部分被 PyMuPDF 自动截断）。
        text: 文本内容，``\\n`` 表示显式换行。
        fontsize: 字号（pt）。
        color: RGB 颜色（0-1 浮点三元组）。

    Returns:
        未被使用的垂直空间（pt）；负数表示文本溢出（PyMuPDF 的约定）。

    Raises:
        无。
    """
    # Step 1: 用 textbox 而非逐行 insert_text，交给 PyMuPDF 处理 CJK 换行。
    return page.insert_textbox(
        rect,
        text,
        fontname=CJK_FONT_NAME,
        fontsize=fontsize,
        color=color,
        lineheight=1.55,
        align=pymupdf.TEXT_ALIGN_LEFT,
    )


def _draw_stat_card(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    label: str,
    value: str,
) -> None:
    """绘制一个统计卡片（浅色底 + 大号数值 + 小号标签）。

    Args:
        page: 目标页面。
        rect: 卡片矩形。
        label: 卡片标签（如"文章数"）。
        value: 卡片主数值（如"128"）。

    Returns:
        None。

    Raises:
        无。
    """
    # Step 1: 底色 + 描边，形成卡片层次。
    page.draw_rect(rect, color=_ACCENT, fill=_ACCENT_LIGHT, width=0.8)
    # Step 2: 主数值居中偏上，标签放底部。
    page.insert_textbox(
        pymupdf.Rect(rect.x0, rect.y0 + 8, rect.x1, rect.y0 + 34),
        value,
        fontname=CJK_FONT_NAME,
        fontsize=18,
        color=_ACCENT,
        align=pymupdf.TEXT_ALIGN_CENTER,
    )
    page.insert_textbox(
        pymupdf.Rect(rect.x0, rect.y1 - 22, rect.x1, rect.y1 - 4),
        label,
        fontname=CJK_FONT_NAME,
        fontsize=9,
        color=_TEXT_MUTED,
        align=pymupdf.TEXT_ALIGN_CENTER,
    )


def _draw_stats_table(page: pymupdf.Page, top_left: pymupdf.Point) -> None:
    """绘制"内容方向 / 更新频率 / 平台"三列统计表。

    Args:
        page: 目标页面。
        top_left: 表格左上角坐标。

    Returns:
        None。

    Raises:
        无。
    """
    # Step 1: 定义列宽、行高与表头/数据行。
    col_widths = (170.0, 150.0, 120.0)
    row_height = 24.0
    rows = [
        ("内容方向", "更新频率", "主要平台"),
        ("RAG 检索与重排", "每周 2 篇", "技术博客"),
        ("MCP 工具集成", "双周 1 篇", "开发者社区"),
        ("向量库与评估", "每月 1 篇", "内部知识库"),
    ]
    # Step 2: 逐行画网格与文本；表头用主题色填充。
    for row_index, row in enumerate(rows):
        y0 = top_left.y + row_index * row_height
        x0 = top_left.x
        for col_index, cell in enumerate(row):
            rect = pymupdf.Rect(
                x0,
                y0,
                x0 + col_widths[col_index],
                y0 + row_height,
            )
            fill = _ACCENT if row_index == 0 else ((0.97, 0.98, 1.0) if row_index % 2 == 0 else None)
            page.draw_rect(rect, color=(0.72, 0.78, 0.86), fill=fill, width=0.6)
            page.insert_textbox(
                pymupdf.Rect(rect.x0 + 6, rect.y0 + 5, rect.x1 - 4, rect.y1 - 2),
                cell,
                fontname=CJK_FONT_NAME,
                fontsize=9 if row_index else 9.5,
                color=(1, 1, 1) if row_index == 0 else _TEXT_DARK,
            )
            x0 += col_widths[col_index]


def build_pdf(output_path: Path) -> Path:
    """生成博主介绍 PDF 并写入磁盘。

    Args:
        output_path: 目标 PDF 路径；父目录会自动创建。

    Returns:
        实际写入的绝对路径。

    Raises:
        OSError: 目录创建或文件写入失败时。
    """
    # Step 1: 建目录并新建文档/页面。
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    _embed_cjk_font(page)

    # Step 2: 顶部主题色页眉 + 标题。
    page.draw_rect(
        pymupdf.Rect(0, 0, PAGE_WIDTH, 96),
        color=_ACCENT,
        fill=_ACCENT,
        width=0,
    )
    page.insert_textbox(
        pymupdf.Rect(56, 26, 420, 60),
        "林知远 · 检索增强生成实践者",
        fontname=CJK_FONT_NAME,
        fontsize=20,
        color=(1, 1, 1),
    )
    page.insert_textbox(
        pymupdf.Rect(56, 62, 460, 88),
        "Modular RAG / MCP / BM25 / RRF / Chroma",
        fontname=CJK_FONT_NAME,
        fontsize=10.5,
        color=(0.86, 0.92, 1.0),
    )

    # Step 3: 头像图片（右上方），并加一个细边框。
    avatar_rect = pymupdf.Rect(452, 118, 540, 206)
    page.insert_image(avatar_rect, pixmap=_build_avatar_pixmap(180), keep_proportion=True)
    page.draw_rect(avatar_rect, color=_ACCENT, width=1.2)

    # Step 4: 个人简介两段文本。
    _write_paragraph(
        page,
        pymupdf.Rect(56, 126, 424, 250),
        "我是一名专注检索增强生成（RAG）的后端工程师，过去三年把一套单体式 RAG 原型"
        "重构为可插拔的模块化系统：加载、切分、嵌入、存储、检索、融合、重排、生成各层"
        "都能独立替换，并用配置驱动 provider 路由。\n\n"
        "近期主要研究中文语料下的 BM25 与稠密检索融合、RRF 排名融合的工程实现，以及"
        "如何用 MCP 协议把检索能力安全地暴露给模型宿主。",
        fontsize=10.5,
    )

    # Step 5: 三张统计卡片。
    card_top = 270.0
    card_width = 150.0
    for index, (label, value) in enumerate(
        (("技术文章", "128"), ("开源项目", "26"), ("评估用例", "540"))
    ):
        card_rect = pymupdf.Rect(
            56 + index * (card_width + 16),
            card_top,
            56 + index * (card_width + 16) + card_width,
            card_top + 62,
        )
        _draw_stat_card(page, card_rect, label, value)

    # Step 6: 正文小标题 + 列表式内容。
    page.insert_textbox(
        pymupdf.Rect(56, 362, 420, 386),
        "一、关注的技术主题",
        fontname=CJK_FONT_NAME,
        fontsize=13,
        color=_ACCENT,
    )
    topics = (
        "1. 混合检索：稠密向量召回 + BM25 稀疏召回，按 RRF 融合排名。\n"
        "2. 重排策略：CrossEncoder 与 LLM 重排的延迟/收益权衡。\n"
        "3. 评估闭环：golden set、hit_rate/MRR 与 RAGAS 指标的组合评估。\n"
        "4. 协议集成：MCP tools 的发现、调用与错误处理。"
    )
    _write_paragraph(page, pymupdf.Rect(56, 392, 500, 482), topics, fontsize=10.5)

    # Step 7: 统计表 + 图注。
    page.insert_textbox(
        pymupdf.Rect(56, 500, 420, 524),
        "二、内容更新节奏",
        fontname=CJK_FONT_NAME,
        fontsize=13,
        color=_ACCENT,
    )
    _draw_stats_table(page, pymupdf.Point(56, 532))
    page.insert_textbox(
        pymupdf.Rect(56, 646, 500, 668),
        "图 1：博主内容统计。数据为演示用途，不代表真实运营指标。",
        fontname=CJK_FONT_NAME,
        fontsize=8.5,
        color=_TEXT_MUTED,
    )

    # Step 8: 页脚与元数据，最后落盘。
    page.draw_line(
        pymupdf.Point(56, 760),
        pymupdf.Point(540, 760),
        color=(0.78, 0.82, 0.88),
        width=0.8,
    )
    page.insert_textbox(
        pymupdf.Rect(56, 768, 540, 790),
        "本文档由 tests/fixtures/generate_blogger_intro_pdf.py 自动生成，用于 PDF Loader 测试。",
        fontname=CJK_FONT_NAME,
        fontsize=8,
        color=_TEXT_MUTED,
    )
    document.set_metadata(
        {
            "title": "林知远 · 博主介绍",
            "author": "Modular RAG MCP Server",
            "subject": "PDF loader fixture with text and image",
            "keywords": "RAG, MCP, BM25, RRF, Chroma",
        }
    )
    document.save(output_path, garbage=4, deflate=True)
    document.close()
    return output_path.resolve()


def main() -> int:
    """脚本入口：生成博主介绍 PDF 并打印路径。

    Args:
        无。

    Returns:
        进程退出码：0 表示成功，1 表示生成失败。

    Raises:
        无。异常被捕获后打印到 stderr 并返回 1。
    """
    # Step 1: 统一 stdout/stderr 编码，保证中文进度可读。
    _configure_stdio()

    # Step 2: 生成并打印结果路径；失败时给出可读错误。
    try:
        output_path = build_pdf(_output_dir() / OUTPUT_NAME)
    except Exception as exc:  # noqa: BLE001 - CLI 顶层需要给出可读错误
        print(f"[ERROR] Failed to generate blogger intro PDF: {exc}", file=sys.stderr)
        return 1
    print(f"[OK] Generated: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
