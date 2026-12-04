"""生成"复杂排版"测试 PDF：多页、双栏、表格、图片、旋转文字与矢量图形。

为什么存在这个脚本
------------------
只用纯段落 PDF 测不出 Loader 的真实鲁棒性。真实语料里表格、图片、页眉页脚、旋转标注
和双栏排版随处可见；如果 Loader 只对单栏纯文本有效，线上就会出现"文字顺序错乱、图片
丢失、表格被压成一行"的静默退化。本脚本刻意把这些元素塞进 3 页，作为 Loader 的
"压力样例"。

设计原则：
- **元素覆盖**：文本 / 表格 / 位图 / 矢量图 / 旋转文字 / 页码 / 元数据全部出现。
- **无外部素材**：图片与图表用 Pixmap 现场绘制，仓库不存二进制。
- **确定性**：不依赖随机数、时间、网络；每次生成内容一致。
- **CWD 无关**：输出目录由 ``__file__`` 推导。

注意事项：
- PDF 属于派生测试素材，验证后请删除，不要提交。
- 复杂排版不追求视觉美观，只追求"每种元素都能被解析器遇到"。
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pymupdf

# 输出文件名（golden_test_set 的 expected_sources 引用了它）。
OUTPUT_NAME = "complex_layout.pdf"

# A4 尺寸（pt）。
PAGE_WIDTH = 595
PAGE_HEIGHT = 842

# 中文字体资源名。
CJK_FONT_NAME = "china-s"

# 主题色。
_ACCENT = (0.13, 0.36, 0.62)
_ACCENT_2 = (0.78, 0.35, 0.16)
_TEXT_DARK = (0.10, 0.12, 0.16)
_TEXT_MUTED = (0.40, 0.44, 0.50)
_GRID = (0.76, 0.80, 0.86)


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
    """返回样例 PDF 的输出目录（``tests/fixtures/sample_documents``）。

    Args:
        无。

    Returns:
        绝对目录 Path。

    Raises:
        无。
    """
    # 本脚本在 tests/fixtures/ 下，sample_documents 是同级目录。
    return Path(__file__).resolve().parent / "sample_documents"


def _embed_cjk_font(page: pymupdf.Page) -> pymupdf.Font:
    """给页面注册中文字体并返回字体对象。

    Args:
        page: 目标页面。

    Returns:
        已注册字体。

    Raises:
        无。CJK 字体不可用时回退 Helvetica。
    """
    # 优先 PyMuPDF 内置 CJK 字体，保证跨平台一致。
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
    fontsize: float = 9.5,
    color: tuple[float, float, float] = _TEXT_DARK,
    align: int = pymupdf.TEXT_ALIGN_LEFT,
) -> float:
    """在矩形内写自动换行文本。

    Args:
        page: 目标页面。
        rect: 文本框。
        text: 文本内容。
        fontsize: 字号（pt）。
        color: RGB 颜色。
        align: 对齐方式常量。

    Returns:
        剩余垂直空间（负值表示溢出）。

    Raises:
        无。
    """
    # 统一走 textbox，交给 PyMuPDF 处理换行与中文断行。
    return page.insert_textbox(
        rect,
        text,
        fontname=CJK_FONT_NAME,
        fontsize=fontsize,
        color=color,
        lineheight=1.5,
        align=align,
    )


def _build_bar_chart_pixmap(width: int = 420, height: int = 220) -> pymupdf.Pixmap:
    """绘制一张柱状图（浅灰背景 + 坐标轴 + 一组蓝色柱子）。

    Args:
        width: 图片宽（像素）。
        height: 图片高（像素）。

    Returns:
        可直接嵌入页面的 Pixmap。

    Raises:
        无。

    Note:
        柱高使用固定的演示数值；图片本身不参与评分，只用于验证"图片抽取"路径。
    """
    # Step 1: 空白位图 + 浅色背景。
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pixmap.clear_with(0xF5F7FA)
    # Step 2: 画坐标轴（深灰细线）。
    axis_color = (90, 100, 115)
    pixmap.set_rect(pymupdf.IRect(40, 10, 43, height - 30), axis_color)
    pixmap.set_rect(pymupdf.IRect(40, height - 33, width - 10, height - 30), axis_color)
    # Step 3: 逐根柱子画矩形；数值只影响高度，不写标签（文字由 PDF 页面负责）。
    bars = (0.42, 0.68, 0.55, 0.86, 0.75, 0.62)
    bar_width = 42
    gap = 18
    for index, ratio in enumerate(bars):
        left = 62 + index * (bar_width + gap)
        top = int((height - 40) - ratio * (height - 70))
        pixmap.set_rect(
            pymupdf.IRect(left, top, left + bar_width, height - 33),
            (42, 104, 168),
        )
        # 柱顶加一条浅色高光，视觉上更像真实图表。
        pixmap.set_rect(
            pymupdf.IRect(left, top, left + bar_width, top + 3),
            (120, 176, 228),
        )
    return pixmap


def _build_pipeline_pixmap(width: int = 430, height: int = 170) -> pymupdf.Pixmap:
    """绘制一张"检索流水线"示意图（方框 + 箭头 + 标注色块）。

    Args:
        width: 图片宽（像素）。
        height: 图片高（像素）。

    Returns:
        可直接嵌入页面的 Pixmap。

    Raises:
        无。
    """
    # Step 1: 背景与边框。
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pixmap.clear_with(0xFFFFFF)
    pixmap.set_rect(pymupdf.IRect(0, 0, width, 2), (30, 60, 100))
    pixmap.set_rect(pymupdf.IRect(0, height - 2, width, height), (30, 60, 100))
    # Step 2: 四个流水线方框，颜色从蓝到橙渐变。
    box_width = 86
    box_height = 54
    gap = 18
    colors = ((58, 110, 180), (70, 140, 160), (120, 150, 90), (190, 120, 50))
    for index, color in enumerate(colors):
        left = 18 + index * (box_width + gap)
        top = 44
        pixmap.set_rect(
            pymupdf.IRect(left, top, left + box_width, top + box_height),
            color,
        )
        # 方框内的浅色"文字条"，模拟示意图中的标签。
        pixmap.set_rect(
            pymupdf.IRect(left + 10, top + 18, left + box_width - 10, top + 24),
            (245, 248, 252),
        )
        pixmap.set_rect(
            pymupdf.IRect(left + 10, top + 30, left + box_width - 22, top + 35),
            (225, 232, 242),
        )
        # 方框之间的箭头（用窄矩形模拟）。
        if index < len(colors) - 1:
            arrow_left = left + box_width + 4
            pixmap.set_rect(
                pymupdf.IRect(arrow_left, top + box_height // 2 - 2, arrow_left + gap - 8, top + box_height // 2 + 2),
                (110, 120, 132),
            )
    # Step 3: 底部注释色带。
    pixmap.set_rect(pymupdf.IRect(18, height - 38, width - 18, height - 22), (232, 238, 246))
    return pixmap


def _draw_table(
    page: pymupdf.Page,
    origin: pymupdf.Point,
    headers: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    col_widths: tuple[float, ...],
    row_height: float = 22.0,
) -> float:
    """绘制带表头填充的表格，返回表格底部 y 坐标。

    Args:
        page: 目标页面。
        origin: 表格左上角。
        headers: 表头单元格文本。
        rows: 数据行（每行长度需与 headers 一致）。
        col_widths: 每列宽度（pt）。
        row_height: 行高（pt）。

    Returns:
        表格底边的 y 坐标，便于紧接着写图注。

    Raises:
        ValueError: 某行列数与表头不一致时。

    Note:
        表格用"矩形 + 文本"手绘而非 PDF 表格对象：对 Loader 来说它就是普通文本 + 线，
        正好覆盖最难的"表格文本顺序"场景。
    """
    # Step 1: 校验列数，避免生成错位表格。
    for row_index, row in enumerate(rows):
        if len(row) != len(headers):
            raise ValueError(
                f"Table row {row_index} has {len(row)} cells, expected {len(headers)}"
            )

    # Step 2: 先画表头（主题色填充 + 白字）。
    y_pos = origin.y
    x_pos = origin.x
    for col_index, header in enumerate(headers):
        rect = pymupdf.Rect(
            x_pos,
            y_pos,
            x_pos + col_widths[col_index],
            y_pos + row_height,
        )
        page.draw_rect(rect, color=_GRID, fill=_ACCENT, width=0.6)
        page.insert_textbox(
            pymupdf.Rect(rect.x0 + 5, rect.y0 + 4, rect.x1 - 3, rect.y1 - 2),
            header,
            fontname=CJK_FONT_NAME,
            fontsize=9,
            color=(1, 1, 1),
        )
        x_pos += col_widths[col_index]

    # Step 3: 再画数据行，隔行浅色底提升可读性。
    for row_index, row in enumerate(rows):
        y_pos = origin.y + (row_index + 1) * row_height
        x_pos = origin.x
        for col_index, cell in enumerate(row):
            rect = pymupdf.Rect(
                x_pos,
                y_pos,
                x_pos + col_widths[col_index],
                y_pos + row_height,
            )
            fill = (0.96, 0.98, 1.0) if row_index % 2 == 0 else None
            page.draw_rect(rect, color=_GRID, fill=fill, width=0.5)
            page.insert_textbox(
                pymupdf.Rect(rect.x0 + 5, rect.y0 + 4, rect.x1 - 3, rect.y1 - 2),
                cell,
                fontname=CJK_FONT_NAME,
                fontsize=8.5,
                color=_TEXT_DARK,
            )
            x_pos += col_widths[col_index]

    # Step 4: 返回底边坐标（最后一行下沿）。
    return origin.y + (len(rows) + 1) * row_height


def _add_page_number(page: pymupdf.Page, current: int, total: int) -> None:
    """在页脚居中写 ``current / total`` 页码。

    Args:
        page: 目标页面。
        current: 当前页码（1-based）。
        total: 总页数。

    Returns:
        None。

    Raises:
        无。
    """
    # 页脚分隔线 + 页码文本，模拟真实报告的页眉页脚噪声。
    page.draw_line(
        pymupdf.Point(56, PAGE_HEIGHT - 46),
        pymupdf.Point(PAGE_WIDTH - 56, PAGE_HEIGHT - 46),
        color=_GRID,
        width=0.6,
    )
    page.insert_textbox(
        pymupdf.Rect(56, PAGE_HEIGHT - 40, PAGE_WIDTH - 56, PAGE_HEIGHT - 20),
        f"第 {current} 页 / 共 {total} 页",
        fontname=CJK_FONT_NAME,
        fontsize=8,
        color=_TEXT_MUTED,
        align=pymupdf.TEXT_ALIGN_CENTER,
    )


def build_pdf(output_path: Path) -> Path:
    """生成三页复杂排版 PDF。

    Args:
        output_path: 目标文件路径；父目录自动创建。

    Returns:
        写入后的绝对路径。

    Raises:
        OSError: 目录/文件写入失败时。
    """
    # Step 1: 建目录、开文档。
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()

    # ==================== 第 1 页：双栏摘要 + 图表 + 表格 ====================
    page1 = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    _embed_cjk_font(page1)
    page1.draw_rect(pymupdf.Rect(0, 0, PAGE_WIDTH, 8), color=_ACCENT, fill=_ACCENT, width=0)
    _write_text(
        page1,
        pymupdf.Rect(56, 32, 540, 66),
        "模块化 RAG 检索流水线：设计与评估",
        fontsize=19,
        color=_TEXT_DARK,
    )
    _write_text(
        page1,
        pymupdf.Rect(56, 68, 540, 88),
        "Modular RAG Retrieval Pipeline: Design and Evaluation · 技术报告（演示样例）",
        fontsize=9,
        color=_TEXT_MUTED,
    )

    # 双栏摘要：左右两个独立文本框，验证阅读顺序。
    left_abstract = (
        "摘要：本文描述一套模块化检索增强生成系统的设计。系统把加载、切分、嵌入、"
        "存储、检索、融合、重排与生成拆成可替换组件，由配置驱动 provider 路由。\n\n"
        "在中文技术语料上，我们比较了稠密检索、BM25 稀疏检索与 RRF 融合三种召回策略。"
        "实验表明，融合策略在保持低延迟的同时显著提升召回稳定性。"
    )
    right_abstract = (
        "关键词：模块化 RAG；BM25；RRF；Chroma；MCP。\n\n"
        "方法：离线构建 chunk 级索引，查询侧并行执行稠密与稀疏召回，按倒数排名融合，"
        "再用 CrossEncoder 精排。评估使用 golden set 的 hit_rate / MRR 与 RAGAS 的"
        "faithfulness 指标。\n\n"
        "结论：组件化让每一项优化都能被独立度量。"
    )
    _write_text(page1, pymupdf.Rect(56, 104, 292, 330), left_abstract, fontsize=9.5)
    _write_text(page1, pymupdf.Rect(308, 104, 540, 330), right_abstract, fontsize=9.5)
    page1.draw_line(pymupdf.Point(300, 104), pymupdf.Point(300, 320), color=_GRID, width=0.6)

    # 柱状图 + 图注。
    chart_rect = pymupdf.Rect(56, 344, 476, 564)
    page1.insert_image(chart_rect, pixmap=_build_bar_chart_pixmap(840, 440), keep_proportion=True)
    _write_text(
        page1,
        pymupdf.Rect(56, 570, 500, 594),
        "图 1：不同召回策略的召回率对比（演示数据，柱高不代表真实实验结论）。",
        fontsize=8.5,
        color=_TEXT_MUTED,
    )

    # 表格。
    _write_text(page1, pymupdf.Rect(56, 608, 300, 628), "表 1：检索策略对比", fontsize=11, color=_ACCENT)
    table_bottom = _draw_table(
        page1,
        pymupdf.Point(56, 634),
        ("策略", "召回率", "延迟(ms)", "备注"),
        (
            ("Dense", "0.72", "18", "语义匹配强"),
            ("BM25", "0.65", "6", "关键词精确"),
            ("RRF", "0.83", "27", "融合更稳"),
            ("RRF + Rerank", "0.88", "96", "精度最高"),
        ),
        (110.0, 80.0, 90.0, 170.0),
    )
    _write_text(
        page1,
        pymupdf.Rect(56, table_bottom + 8, 520, table_bottom + 30),
        "注：以上数值为版式演示用途，仅用于验证 Loader 对表格文本的抽取顺序。",
        fontsize=8,
        color=_TEXT_MUTED,
    )
    _add_page_number(page1, 1, 3)

    # ==================== 第 2 页：旋转文字 + 矢量图形 + 列表 ====================
    page2 = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    _embed_cjk_font(page2)
    _write_text(page2, pymupdf.Rect(56, 36, 540, 66), "2. 系统架构与关键决策", fontsize=16, color=_ACCENT)

    # 左侧旋转侧栏（模拟论文页边的竖排标签）。
    page2.insert_text(
        (38, 380),
        "MODULAR RAG · RETRIEVAL PIPELINE · 2026",
        fontname=CJK_FONT_NAME,
        fontsize=8,
        color=_TEXT_MUTED,
        rotate=90,
    )

    # 架构图（位图）。
    page2.insert_image(
        pymupdf.Rect(92, 86, 522, 256),
        pixmap=_build_pipeline_pixmap(860, 340),
        keep_proportion=True,
    )
    _write_text(
        page2,
        pymupdf.Rect(92, 262, 520, 284),
        "图 2：加载 → 切分 → 嵌入 → 存储 → 检索 → 融合 → 重排 → 生成。",
        fontsize=8.5,
        color=_TEXT_MUTED,
    )

    # 编号列表段落。
    decisions = (
        "2.1 组件边界\n"
        "每个组件只依赖相邻层的抽象类型，不直接 import 具体实现；工厂负责把 yaml 的 "
        "provider 字段映射到实现类。这样替换嵌入模型不会波及检索层。\n\n"
        "2.2 降级策略\n"
        "稠密或稀疏任一路失败时，使用另一路结果并标记 used_fallback；双路失败才抛错。"
        "精排失败则回退原序，保证查询始终有可用结果。\n\n"
        "2.3 幂等摄取\n"
        "文件级 SHA256 去重 + chunk 级确定性 ID upsert，同文件重复摄取不会产生重复数据。"
    )
    _write_text(page2, pymupdf.Rect(92, 300, 520, 520), decisions, fontsize=9.5)

    # 矢量图形：把"融合"抽象成三个相交圆。
    page2.draw_circle(pymupdf.Point(180, 600), 54, color=(0.2, 0.4, 0.7), fill=(0.85, 0.9, 0.98), width=1.0)
    page2.draw_circle(pymupdf.Point(250, 600), 54, color=(0.7, 0.35, 0.2), fill=(0.99, 0.9, 0.84), width=1.0)
    page2.draw_circle(pymupdf.Point(215, 552), 54, color=(0.25, 0.55, 0.35), fill=(0.88, 0.96, 0.9), width=1.0)
    _write_text(
        page2,
        pymupdf.Rect(92, 664, 520, 686),
        "图 3：RRF 把三路排名融合成一个稳定排序（矢量图形测试样例）。",
        fontsize=8.5,
        color=_TEXT_MUTED,
    )

    # 第二张表 + 脚注。
    table2_bottom = _draw_table(
        page2,
        pymupdf.Point(92, 700),
        ("阶段", "耗时占比", "可观测点"),
        (
            ("检索", "38%", "dense/sparse 结果数"),
            ("重排", "47%", "rerank 前后顺序"),
            ("生成", "15%", "首 token 延迟"),
        ),
        (110.0, 100.0, 250.0),
        row_height=20.0,
    )
    _write_text(
        page2,
        pymupdf.Rect(92, table2_bottom + 6, 520, table2_bottom + 26),
        "注：耗时占比为演示值；真实数据由 trace 的 stage timings 汇总。",
        fontsize=8,
        color=_TEXT_MUTED,
    )
    _add_page_number(page2, 2, 3)

    # ==================== 第 3 页：图片网格 + 等宽文本 + 尾注 ====================
    page3 = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    _embed_cjk_font(page3)
    _write_text(page3, pymupdf.Rect(56, 36, 540, 66), "3. 附录：指标快照", fontsize=16, color=_ACCENT)

    # 两张并排图片，验证"同一页多图"的抽取与顺序。
    page3.insert_image(
        pymupdf.Rect(56, 92, 288, 240),
        pixmap=_build_bar_chart_pixmap(600, 380),
        keep_proportion=True,
    )
    page3.insert_image(
        pymupdf.Rect(306, 92, 538, 240),
        pixmap=_build_pipeline_pixmap(600, 380),
        keep_proportion=True,
    )
    _write_text(
        page3,
        pymupdf.Rect(56, 246, 538, 268),
        "图 4 / 图 5：召回对比与流水线示意图（同页多图测试）。",
        fontsize=8.5,
        color=_TEXT_MUTED,
    )

    # 等宽代码块（用 Consolas 风格的 helv 近似，验证非正文文本）。
    page3.draw_rect(
        pymupdf.Rect(56, 292, 538, 452),
        color=(0.82, 0.85, 0.90),
        fill=(0.96, 0.97, 0.99),
        width=0.8,
    )
    code_lines = (
        "from src.core.query_engine.hybrid_search import create_hybrid_search\n"
        "\n"
        "search = create_hybrid_search(settings)\n"
        "results = search.search(query='BM25 与 RRF 如何配合？', top_k=10)\n"
        "for hit in results:\n"
        "    print(hit.chunk_id, round(hit.score, 4), hit.metadata['source_path'])\n"
    )
    page3.insert_textbox(
        pymupdf.Rect(70, 302, 524, 444),
        code_lines,
        fontname="cour",
        fontsize=9,
        color=(0.12, 0.18, 0.26),
        lineheight=1.4,
    )

    # 尾注/参考文献（小字号、长文本，测文本密度）。
    footnote = (
        "附注 A：本报告的所有数值、表名与图注均为测试 fixture 的演示内容，不构成实验结论。\n"
        "附注 B：PDF 由 tests/fixtures/generate_complex_pdf.py 生成；如需复现，运行 "
        "`uv run python tests/fixtures/generate_complex_pdf.py`。\n"
        "附注 C：生成后请删除 PDF，避免把二进制测试素材提交进仓库。"
    )
    _write_text(page3, pymupdf.Rect(56, 478, 538, 570), footnote, fontsize=8.5, color=_TEXT_MUTED)
    _add_page_number(page3, 3, 3)

    # Step 2: 元数据 + 落盘。
    document.set_metadata(
        {
            "title": "复杂排版测试文档",
            "author": "Modular RAG MCP Server",
            "subject": "Complex layout fixture: tables, images, rotated text",
            "keywords": "RAG, tables, images, multi-column",
        }
    )
    document.save(output_path, garbage=4, deflate=True)
    document.close()
    return output_path.resolve()


def main() -> int:
    """脚本入口：生成复杂排版 PDF。

    Args:
        无。

    Returns:
        0 成功 / 1 失败。

    Raises:
        无。异常被捕获并打印到 stderr。
    """
    # 统一编码，保证中文进度可读。
    _configure_stdio()
    try:
        output_path = build_pdf(_output_dir() / OUTPUT_NAME)
    except Exception as exc:  # noqa: BLE001 - CLI 顶层错误需要可读信息
        print(f"[ERROR] Failed to generate complex layout PDF: {exc}", file=sys.stderr)
        return 1
    print(f"[OK] Generated: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
