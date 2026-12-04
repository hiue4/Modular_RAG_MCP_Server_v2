"""在 ``tests/fixtures/sample_documents/`` 下批量生成通用测试 PDF（文本 + 图片 + 表格）。

为什么存在这个脚本
------------------
`tests/conftest.py` 的 ``sample_documents_dir`` 指向本目录，但仓库不提交二进制 PDF。
本脚本是"一键补齐测试素材"的入口：一次生成三种最常用的样例——
- ``sample_text_image.pdf``：纯文本 + 一张图片（验证文本抽取与图片占位符）；
- ``sample_table.pdf``：表格 + 图片（验证表格文本顺序）；
- ``sample_multipage.pdf``：多页混合（验证页码与跨页文本）。

设计原则：
- **CWD 无关**：输出目录就是脚本自身所在目录，从任意工作目录运行结果一致。
- **无外部素材**：图片用 PyMuPDF Pixmap 现场绘制。
- **幂等**：同名文件直接覆盖。
- **可单独运行**：不 import 其它 fixture 脚本，避免 ``tests/fixtures`` 不是包的导入问题。

注意事项：
- 生成物是派生测试素材，验证后请删除；仓库只保留本脚本与本目录的 README。
- 脚本允许 ``print`` 进度；MCP Server 进程内的 stdout 禁令不适用于 fixture 脚本。
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pymupdf

# 输出文件名（与 README 的说明保持一致）。
TEXT_IMAGE_NAME = "sample_text_image.pdf"
TABLE_NAME = "sample_table.pdf"
MULTIPAGE_NAME = "sample_multipage.pdf"

# A4 尺寸（pt）。
PAGE_WIDTH = 595
PAGE_HEIGHT = 842

# 中文字体资源名。
CJK_FONT_NAME = "china-s"

# 配色。
_ACCENT = (0.14, 0.38, 0.66)
_TEXT_DARK = (0.10, 0.12, 0.16)
_TEXT_MUTED = (0.42, 0.46, 0.52)
_GRID = (0.78, 0.82, 0.88)


def _configure_stdio() -> None:
    """把 stdout/stderr 切到 UTF-8，避免 Windows 控制台中文乱码。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。
    """
    # 逐个标准流检查编码；已是 UTF-8 的流（pytest capture / 现代终端）无需重包。
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if encoding == "utf8":
            continue
        # 优先用 TextIOWrapper 包底层 buffer（规格 2.4 的 Windows 防乱码写法）。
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
        # 没有 buffer 时退化为 reconfigure；再失败就静默跳过。
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


def _output_dir() -> Path:
    """返回本脚本所在目录（即 sample_documents 目录）。

    Args:
        无。

    Returns:
        绝对目录 Path。

    Raises:
        无。
    """
    # 输出目录与脚本同目录，保证"从仓库根运行"与"从目录内运行"结果一致。
    return Path(__file__).resolve().parent


def _embed_cjk_font(page: pymupdf.Page) -> pymupdf.Font:
    """给页面注册中文字体并返回字体对象。

    Args:
        page: 目标页面。

    Returns:
        已注册字体。

    Raises:
        无。CJK 字体不可用时回退 Helvetica。
    """
    # 优先使用 PyMuPDF 自带 CJK 字体，保证中文提取正确。
    try:
        font = pymupdf.Font(CJK_FONT_NAME)
    except Exception:  # noqa: BLE001 - 环境缺字体时降级
        font = pymupdf.Font("helv")
    page.insert_font(fontname=CJK_FONT_NAME, fontbuffer=font.buffer)
    return font


def _write_text(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    *,
    fontsize: float = 10.0,
    color: tuple[float, float, float] = _TEXT_DARK,
) -> float:
    """在矩形内写自动换行文本。

    Args:
        page: 目标页面。
        rect: 文本框。
        text: 文本内容。
        fontsize: 字号（pt）。
        color: RGB 颜色。

    Returns:
        剩余垂直空间（负值表示溢出）。

    Raises:
        无。
    """
    # textbox 内部处理换行；列表符号用显式 \n 控制。
    return page.insert_textbox(
        rect,
        text,
        fontname=CJK_FONT_NAME,
        fontsize=fontsize,
        color=color,
        lineheight=1.5,
    )


def _build_pixmap(
    width: int,
    height: int,
    *,
    base_color: tuple[int, int, int] = (220, 232, 246),
    accent_color: tuple[int, int, int] = (44, 96, 160),
) -> pymupdf.Pixmap:
    """绘制一张简单的"卡片式"示意图（渐变底 + 色块 + 高光条）。

    Args:
        width: 图片宽（像素）。
        height: 图片高（像素）。
        base_color: 背景基色（0-255 RGB）。
        accent_color: 主题色块（0-255 RGB）。

    Returns:
        可直接嵌入页面的 Pixmap。

    Raises:
        无。
    """
    # Step 1: 空白 RGB 位图 + 纵向渐变背景。
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    for y_pos in range(height):
        ratio = y_pos / max(height - 1, 1)
        color = tuple(int(channel * (0.86 + 0.14 * ratio)) for channel in base_color)
        pixmap.set_rect(pymupdf.IRect(0, y_pos, width, y_pos + 1), color)

    # Step 2: 中间主题色块 + 两条高光条，形成"图表"观感。
    pixmap.set_rect(
        pymupdf.IRect(width // 6, height // 4, width * 5 // 6, height * 3 // 4),
        accent_color,
    )
    pixmap.set_rect(
        pymupdf.IRect(width // 6 + 14, height // 3, width * 5 // 6 - 14, height // 3 + 8),
        (238, 245, 252),
    )
    pixmap.set_rect(
        pymupdf.IRect(width // 6 + 14, height // 2, width * 3 // 5, height // 2 + 6),
        (206, 224, 244),
    )
    return pixmap


def _draw_table(
    page: pymupdf.Page,
    origin: pymupdf.Point,
    headers: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    col_widths: tuple[float, ...],
    row_height: float = 24.0,
) -> float:
    """绘制一个带表头的表格，返回底边 y 坐标。

    Args:
        page: 目标页面。
        origin: 表格左上角。
        headers: 表头文本。
        rows: 数据行。
        col_widths: 每列宽度（pt）。
        row_height: 行高（pt）。

    Returns:
        表格底边 y 坐标。

    Raises:
        ValueError: 某行列数与表头不一致时。
    """
    # Step 1: 列数校验，防止表格错位。
    for row_index, row in enumerate(rows):
        if len(row) != len(headers):
            raise ValueError(
                f"Table row {row_index} has {len(row)} cells, expected {len(headers)}"
            )

    # Step 2: 表头填充主题色。
    y_pos = origin.y
    x_pos = origin.x
    for col_index, header in enumerate(headers):
        rect = pymupdf.Rect(x_pos, y_pos, x_pos + col_widths[col_index], y_pos + row_height)
        page.draw_rect(rect, color=_GRID, fill=_ACCENT, width=0.6)
        page.insert_textbox(
            pymupdf.Rect(rect.x0 + 5, rect.y0 + 5, rect.x1 - 3, rect.y1 - 2),
            header,
            fontname=CJK_FONT_NAME,
            fontsize=9.5,
            color=(1, 1, 1),
        )
        x_pos += col_widths[col_index]

    # Step 3: 数据行隔行浅色底。
    for row_index, row in enumerate(rows):
        y_pos = origin.y + (row_index + 1) * row_height
        x_pos = origin.x
        for col_index, cell in enumerate(row):
            rect = pymupdf.Rect(x_pos, y_pos, x_pos + col_widths[col_index], y_pos + row_height)
            fill = (0.96, 0.98, 1.0) if row_index % 2 == 0 else None
            page.draw_rect(rect, color=_GRID, fill=fill, width=0.5)
            page.insert_textbox(
                pymupdf.Rect(rect.x0 + 5, rect.y0 + 5, rect.x1 - 3, rect.y1 - 2),
                cell,
                fontname=CJK_FONT_NAME,
                fontsize=9,
                color=_TEXT_DARK,
            )
            x_pos += col_widths[col_index]

    # Step 4: 返回最后一行下沿。
    return origin.y + (len(rows) + 1) * row_height


def _add_footer(page: pymupdf.Page, text: str) -> None:
    """写页脚分隔线与说明文本。

    Args:
        page: 目标页面。
        text: 页脚文本。

    Returns:
        None。

    Raises:
        无。
    """
    # 分隔线避免正文与页脚混在一起，也便于 Loader 识别页脚噪声。
    page.draw_line(
        pymupdf.Point(56, PAGE_HEIGHT - 54),
        pymupdf.Point(PAGE_WIDTH - 56, PAGE_HEIGHT - 54),
        color=_GRID,
        width=0.6,
    )
    page.insert_textbox(
        pymupdf.Rect(56, PAGE_HEIGHT - 48, PAGE_WIDTH - 56, PAGE_HEIGHT - 24),
        text,
        fontname=CJK_FONT_NAME,
        fontsize=7.5,
        color=_TEXT_MUTED,
    )


def build_text_image_pdf(output_path: Path) -> Path:
    """生成"文本 + 图片"样例 PDF（两页）。

    Args:
        output_path: 目标路径。

    Returns:
        写入后的绝对路径。

    Raises:
        OSError: 目录/文件写入失败时。
    """
    # Step 1: 建目录与文档。
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()

    # Step 2: 第一页——标题、三段正文、一张图片。
    page1 = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    _embed_cjk_font(page1)
    _write_text(page1, pymupdf.Rect(56, 48, 540, 82), "模块化 RAG 样例文档", fontsize=20, color=_ACCENT)
    _write_text(
        page1,
        pymupdf.Rect(56, 92, 540, 240),
        "第一段：模块化 RAG 把检索增强生成拆成可替换组件。加载器负责把 PDF/Word 等格式"
        "转成 Markdown；切分器按语义边界产出 chunk；编码器把 chunk 转成稠密向量与稀疏向量。\n\n"
        "第二段：检索阶段同时执行稠密召回与 BM25 稀疏召回，再用 RRF 融合排名。融合只依赖"
        "排名而不依赖原始分数，因此不同量纲的检索器可以安全组合。\n\n"
        "第三段：评估阶段使用 golden set 的 hit_rate / MRR 与 RAGAS 的 faithfulness 等指标，"
        "把“检索是否命中”和“回答是否有依据”分开度量。",
        fontsize=10.5,
    )
    page1.insert_image(
        pymupdf.Rect(56, 260, 420, 470),
        pixmap=_build_pixmap(760, 420),
        keep_proportion=True,
    )
    _write_text(
        page1,
        pymupdf.Rect(56, 478, 540, 500),
        "图 1：检索流水线示意图（由 Pixmap 现场绘制，用于验证图片抽取）。",
        fontsize=8.5,
        color=_TEXT_MUTED,
    )
    _add_footer(page1, "sample_text_image.pdf · 第 1 页 / 共 2 页")

    # Step 3: 第二页——列表与结论，验证跨页文本。
    page2 = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    _embed_cjk_font(page2)
    _write_text(page2, pymupdf.Rect(56, 48, 540, 78), "实现要点清单", fontsize=16, color=_ACCENT)
    _write_text(
        page2,
        pymupdf.Rect(56, 92, 540, 300),
        "1. 一切相对路径经 resolve_path 锚定仓库根，保证 CWD 无关。\n"
        "2. 组件通过构造函数注入，工厂只读 settings 的 provider 字段做路由。\n"
        "3. 失败要降级：稠密或稀疏单路失败时用另一路结果并标记 used_fallback。\n"
        "4. 幂等：文件级 SHA256 去重 + chunk 级确定性 ID upsert。\n"
        "5. 可观测：查询与摄取都写 trace，Dashboard 从 JSONL 读取。",
        fontsize=10.5,
    )
    _add_footer(page2, "sample_text_image.pdf · 第 2 页 / 共 2 页")

    # Step 4: 元数据与落盘。
    document.set_metadata(
        {
            "title": "模块化 RAG 样例文档",
            "author": "Modular RAG MCP Server",
            "subject": "Sample PDF with text and image",
        }
    )
    document.save(output_path, garbage=4, deflate=True)
    document.close()
    return output_path.resolve()


def build_table_pdf(output_path: Path) -> Path:
    """生成"表格 + 图片"样例 PDF。

    Args:
        output_path: 目标路径。

    Returns:
        写入后的绝对路径。

    Raises:
        OSError: 目录/文件写入失败时。
    """
    # Step 1: 建文档与页面。
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    _embed_cjk_font(page)

    # Step 2: 标题与说明。
    _write_text(page, pymupdf.Rect(56, 48, 540, 82), "检索策略对比表", fontsize=20, color=_ACCENT)
    _write_text(
        page,
        pymupdf.Rect(56, 92, 540, 132),
        "下表列出四种检索策略的召回率、延迟与适用场景。数值为演示数据，仅用于测试表格抽取。",
        fontsize=10,
    )

    # Step 3: 表格。
    table_bottom = _draw_table(
        page,
        pymupdf.Point(56, 148),
        ("策略", "召回率", "平均延迟", "适用场景"),
        (
            ("Dense", "0.72", "18 ms", "语义相近但用词不同"),
            ("BM25", "0.65", "6 ms", "关键词精确匹配"),
            ("RRF", "0.83", "27 ms", "混合召回"),
            ("RRF + Rerank", "0.88", "96 ms", "精度优先"),
        ),
        (100.0, 80.0, 90.0, 210.0),
    )
    _write_text(
        page,
        pymupdf.Rect(56, table_bottom + 8, 540, table_bottom + 30),
        "表 1：检索策略对比（演示数据）。",
        fontsize=8.5,
        color=_TEXT_MUTED,
    )

    # Step 4: 图片 + 图注。
    page.insert_image(
        pymupdf.Rect(56, table_bottom + 44, 500, table_bottom + 254),
        pixmap=_build_pixmap(820, 380, base_color=(236, 242, 236), accent_color=(50, 120, 86)),
        keep_proportion=True,
    )
    _write_text(
        page,
        pymupdf.Rect(56, table_bottom + 262, 540, table_bottom + 284),
        "图 1：召回率与延迟的权衡示意。",
        fontsize=8.5,
        color=_TEXT_MUTED,
    )
    _add_footer(page, "sample_table.pdf · 表格与图片样例")

    # Step 5: 元数据与落盘。
    document.set_metadata(
        {
            "title": "检索策略对比表",
            "author": "Modular RAG MCP Server",
            "subject": "Sample PDF with table and image",
        }
    )
    document.save(output_path, garbage=4, deflate=True)
    document.close()
    return output_path.resolve()


def build_multipage_pdf(output_path: Path) -> Path:
    """生成四页混合样例 PDF（每页含文本、页码与其中一页的图片）。

    Args:
        output_path: 目标路径。

    Returns:
        写入后的绝对路径。

    Raises:
        OSError: 目录/文件写入失败时。
    """
    # Step 1: 建文档，逐页填充不同内容。
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    sections = (
        ("第 1 页：项目背景", "Modular RAG MCP Server 把检索、生成与协议集成拆成独立模块。"),
        ("第 2 页：组件设计", "加载器、切分器、编码器、向量库、检索器、融合器、重排器均由工厂按配置装配。"),
        ("第 3 页：评估体系", "EvalRunner 读取 golden set，逐 query 检索并调用评估器，最后聚合成报告。"),
        ("第 4 页：运维与观测", "trace 以 JSONL 落盘，Dashboard 读取最近运行记录并展示阶段耗时与指标。"),
    )
    total_pages = len(sections)
    for page_index, (heading, body) in enumerate(sections, start=1):
        page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        _embed_cjk_font(page)
        _write_text(page, pymupdf.Rect(56, 48, 540, 82), heading, fontsize=20, color=_ACCENT)
        _write_text(
            page,
            pymupdf.Rect(56, 96, 540, 260),
            body
            + "\n\n"
            + "本段为多页样例的填充文本，用于验证 Loader 能否按页顺序抽取并保留页码信息。"
            + "同一份文档内的跨页上下文不应被截断成互不相关的片段。",
            fontsize=10.5,
        )
        # 第 2 页放一张图片，其余页放矢量框架图，覆盖"有图页/无图页"两种情况。
        if page_index == 2:
            page.insert_image(
                pymupdf.Rect(56, 286, 470, 486),
                pixmap=_build_pixmap(780, 380),
                keep_proportion=True,
            )
            _write_text(
                page,
                pymupdf.Rect(56, 494, 540, 516),
                "图 1：组件装配示意（位图）。",
                fontsize=8.5,
                color=_TEXT_MUTED,
            )
        else:
            page.draw_rect(
                pymupdf.Rect(56, 300, 480, 420),
                color=_ACCENT,
                fill=(0.92, 0.95, 0.99),
                width=1.0,
            )
            _write_text(
                page,
                pymupdf.Rect(72, 330, 464, 400),
                "矢量占位框：本页没有位图，用于对比“有图页 / 无图页”的解析差异。",
                fontsize=9.5,
                color=_TEXT_MUTED,
            )
        _add_footer(page, f"sample_multipage.pdf · 第 {page_index} 页 / 共 {total_pages} 页")

    # Step 2: 元数据与落盘。
    document.set_metadata(
        {
            "title": "多页混合样例",
            "author": "Modular RAG MCP Server",
            "subject": "Multipage sample PDF with text and image",
        }
    )
    document.save(output_path, garbage=4, deflate=True)
    document.close()
    return output_path.resolve()


def main() -> int:
    """脚本入口：生成三份通用样例 PDF。

    Args:
        无。

    Returns:
        0 成功 / 1 任一份失败。

    Raises:
        无。异常被捕获并打印到 stderr。
    """
    # 统一编码，保证中文进度可读。
    _configure_stdio()
    output_dir = _output_dir()

    # 依次生成；任一失败立即返回非零。
    builders = (
        (build_text_image_pdf, TEXT_IMAGE_NAME),
        (build_table_pdf, TABLE_NAME),
        (build_multipage_pdf, MULTIPAGE_NAME),
    )
    for builder, filename in builders:
        try:
            output_path = builder(output_dir / filename)
        except Exception as exc:  # noqa: BLE001 - CLI 顶层错误需要可读信息
            print(f"[ERROR] Failed to generate {filename}: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Generated: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
