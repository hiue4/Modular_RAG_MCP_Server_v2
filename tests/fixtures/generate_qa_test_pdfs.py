"""生成一组"问答测试集"PDF：每份含多个 Q/A 对、依据说明与一张示意图。

为什么存在这个脚本
------------------
RAG 的端到端召回回归与 RAGAS 评估需要"问题—答案—来源"三者可核对的中文语料。本脚本
生成 3 份结构一致、主题不同的问答 PDF，覆盖：
- 基础概念（模块化 RAG、MCP）；
- 检索与融合（BM25、RRF）；
- 向量库与评估（Chroma、hit_rate/MRR/RAGAS）。

设计原则：
- **结构一致**：每份 PDF 都是"标题 → 问题 → 答案 → 依据 → 图片图注"的固定版式，
  便于测试按固定预期断言文本顺序。
- **主题隔离**：同一问题只出现在一份 PDF 里，避免评估时来源互相干扰。
- **无外部素材**：示意图用 Pixmap 现场绘制。
- **CWD 无关**：输出目录由 ``__file__`` 推导。

注意事项：
- 这些 PDF 是测试素材，验证后请删除，不要提交。
- 三份文件的命名（qa_test_01/02/03）与 golden_test_set 的 expected_sources 对齐。
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pymupdf

# 输出文件名列表（顺序即生成顺序）。
OUTPUT_NAMES: tuple[str, ...] = ("qa_test_01.pdf", "qa_test_02.pdf", "qa_test_03.pdf")

# A4 尺寸（pt）。
PAGE_WIDTH = 595
PAGE_HEIGHT = 842

# 中文字体资源名。
CJK_FONT_NAME = "china-s"

# 三份文档的主题色（区分文件，同时方便目视核对）。
_THEMES: tuple[tuple[float, float, float], ...] = (
    (0.13, 0.36, 0.62),
    (0.16, 0.48, 0.38),
    (0.58, 0.30, 0.16),
)

_TEXT_DARK = (0.10, 0.12, 0.16)
_TEXT_MUTED = (0.40, 0.44, 0.50)
_GRID = (0.78, 0.82, 0.88)

# 每份 PDF 的 (标题, [(问题, 答案, 依据), ...])。
_DOCUMENTS: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    (
        "问答集 01：模块化 RAG 与 MCP 基础",
        (
            (
                "什么是模块化 RAG？",
                "模块化 RAG 把检索增强生成拆分为加载、切分、嵌入、存储、检索、融合、重排、"
                "生成等可替换组件，由配置与工厂在运行时组合，而不是写死一条单体流水线。",
                "依据：第 1 节“组件边界”；每个组件只依赖相邻层抽象。",
            ),
            (
                "MCP 协议解决了什么问题？",
                "MCP 用标准化的 JSON-RPC 协议描述模型与外部工具之间的能力发现与调用。"
                "宿主只需实现一次协议，就能接入检索、摘要、集合管理等不同工具。",
                "依据：第 2 节“MCP tools”；工具通过 tools/list 与 tools/call 交互。",
            ),
            (
                "为什么评估要使用 golden set？",
                "golden set 提供固定的 query 与期望结果，使不同版本、不同参数的检索策略"
                "可以在同一把尺子上比较，避免“感觉变好了”这类不可复现的判断。",
                "依据：第 3 节“评估闭环”；hit_rate 与 MRR 都依赖标准 ID 集合。",
            ),
        ),
    ),
    (
        "问答集 02：BM25 与 RRF 融合",
        (
            (
                "BM25 的分数由哪些部分组成？",
                "BM25 由词频饱和项、逆文档频率与文档长度归一化三部分组成：高频词的边际收益"
                "被饱和函数压低，稀有词获得更高权重，长文档不会仅因为更长而占优。",
                "依据：第 1 节“BM25 打分公式”；分词一致性是召回的前提。",
            ),
            (
                "为什么 BM25 必须保证索引侧与查询侧分词一致？",
                "BM25 依赖词项精确匹配。如果索引侧把“检索增强”切成一个词，而查询侧切成"
                "“检索”和“增强”，查询词就永远无法命中索引项，召回会被静默破坏。",
                "依据：第 2 节“分词一致性”；两侧共用同一个 tokenizer。",
            ),
            (
                "RRF 如何融合稠密与稀疏结果？",
                "RRF 只使用每个结果在各列表中的排名，贡献为 1/(k+rank)，按 chunk_id 去重后"
                "累加。它不比较原始分数，因此余弦相似度与 BM25 分量纲不同也不会互相压制。",
                "依据：第 3 节“倒数排名融合”；k 默认 60，用于平滑排名差异。",
            ),
        ),
    ),
    (
        "问答集 03：Chroma 与评估指标",
        (
            (
                "Chroma 在项目中承担哪些职责？",
                "Chroma 持久化 chunk 的稠密向量、原文与元数据，支持向量相似度查询、按 ID "
                "回查、按 collection 管理，并通过 persist_directory 落到本地目录。",
                "依据：第 1 节“向量库”；相对路径经 resolve_path 锚定仓库根。",
            ),
            (
                "hit_rate 与 MRR 分别衡量什么？",
                "hit_rate 是二值指标：检索结果与标准 ID 集合有交集记 1，否则 0；MRR 取第一个"
                "命中结果的倒数排名 1/rank，越靠前越高。两者都不需要调用 LLM。",
                "依据：第 2 节“检索指标”；二者都依赖 expected_chunk_ids。",
            ),
            (
                "RAGAS 的 faithfulness 与 answer_relevancy 有什么区别？",
                "faithfulness 衡量回答中的陈述能否被检索上下文支撑，关注“有没有编造”；"
                "answer_relevancy 衡量回答是否切题，关注“是否回答了问题”。二者都需要 Answer。",
                "依据：第 3 节“RAGAS 指标”；reference-free 指标无需人工参考答案。",
            ),
        ),
    ),
)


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
    """返回 QA PDF 的输出目录（``tests/fixtures/sample_documents``）。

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
    # 优先内置 CJK 字体，保证中文可被正确抽取（而非画成方框）。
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
        align: 对齐方式。

    Returns:
        剩余垂直空间（负值表示溢出）。

    Raises:
        无。
    """
    # 使用 textbox 以获得自动换行与中文断行。
    return page.insert_textbox(
        rect,
        text,
        fontname=CJK_FONT_NAME,
        fontsize=fontsize,
        color=color,
        lineheight=1.5,
        align=align,
    )


def _build_qa_pixmap(width: int = 420, height: int = 150, accent: tuple[float, float, float] = _THEMES[0]) -> pymupdf.Pixmap:
    """绘制一张"问答关系"示意图（问题框、箭头、答案框、依据条）。

    Args:
        width: 图片宽（像素）。
        height: 图片高（像素）。
        accent: 主题色（0-1 浮点三元组）。

    Returns:
        可直接嵌入页面的 Pixmap。

    Raises:
        无。
    """
    # Step 1: 白底 + 顶部主题色条。
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pixmap.clear_with(0xFFFFFF)
    accent_rgb = tuple(int(channel * 255) for channel in accent)
    pixmap.set_rect(pymupdf.IRect(0, 0, width, 4), accent_rgb)

    # Step 2: 三个方框：问题（左）、答案（中）、依据（右）。
    box_height = 70
    top = 40
    boxes = (
        (18, accent_rgb),
        (width // 2 - 50, (120, 140, 165)),
        (width - 128, (190, 170, 140)),
    )
    for left, color in boxes:
        pixmap.set_rect(pymupdf.IRect(left, top, left + 110, top + box_height), color)
        # 每个框内两条浅色文字条，模拟标签。
        pixmap.set_rect(pymupdf.IRect(left + 10, top + 16, left + 96, top + 22), (245, 247, 250))
        pixmap.set_rect(pymupdf.IRect(left + 10, top + 30, left + 78, top + 35), (225, 230, 238))

    # Step 3: 框之间画箭头（窄矩形）。
    arrow_y = top + box_height // 2 - 2
    pixmap.set_rect(pymupdf.IRect(132, arrow_y, width // 2 - 56, arrow_y + 4), (140, 148, 160))
    pixmap.set_rect(pymupdf.IRect(width // 2 + 60, arrow_y, width - 134, arrow_y + 4), (140, 148, 160))

    # Step 4: 底部依据色带。
    pixmap.set_rect(pymupdf.IRect(18, height - 28, width - 18, height - 12), (236, 240, 246))
    return pixmap


def _write_qa_document(
    output_path: Path,
    title: str,
    qa_pairs: tuple[tuple[str, str, str], ...],
    accent: tuple[float, float, float],
) -> Path:
    """生成一份问答 PDF（标题 + 多个 Q/A + 依据 + 示意图）。

    Args:
        output_path: 目标 PDF 路径。
        title: 文档标题。
        qa_pairs: ``(问题, 答案, 依据)`` 三元组列表。
        accent: 主题色。

    Returns:
        写入后的绝对路径。

    Raises:
        OSError: 目录/文件写入失败时。
    """
    # Step 1: 建目录与文档。
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    _embed_cjk_font(page)

    # Step 2: 页眉与标题。
    page.draw_rect(pymupdf.Rect(0, 0, PAGE_WIDTH, 84), color=accent, fill=accent, width=0)
    _write_text(
        page,
        pymupdf.Rect(48, 24, 540, 56),
        title,
        fontsize=17,
        color=(1, 1, 1),
    )
    _write_text(
        page,
        pymupdf.Rect(48, 58, 540, 78),
        "测试语料 · 由 generate_qa_test_pdfs.py 生成 · 含文本与图片",
        fontsize=8.5,
        color=(0.88, 0.93, 1.0),
    )

    # Step 3: 逐条写 Q/A，问题用主题色，答案用正文色，依据用弱化色。
    cursor_y = 108.0
    for index, (question, answer, evidence) in enumerate(qa_pairs, start=1):
        question_rect = pymupdf.Rect(48, cursor_y, 540, cursor_y + 24)
        _write_text(
            page,
            question_rect,
            f"Q{index}. {question}",
            fontsize=11.5,
            color=accent,
        )
        answer_rect = pymupdf.Rect(48, cursor_y + 30, 540, cursor_y + 92)
        _write_text(page, answer_rect, f"A{index}. {answer}", fontsize=9.5, color=_TEXT_DARK)
        evidence_rect = pymupdf.Rect(48, cursor_y + 98, 540, cursor_y + 118)
        _write_text(page, evidence_rect, evidence, fontsize=8.5, color=_TEXT_MUTED)
        # 每条问答之间留出固定间距，最后一条后面接图片。
        cursor_y += 138.0

    # Step 4: 示意图 + 图注。
    page.insert_image(
        pymupdf.Rect(70, cursor_y + 6, 500, cursor_y + 176),
        pixmap=_build_qa_pixmap(860, 340, accent),
        keep_proportion=True,
    )
    _write_text(
        page,
        pymupdf.Rect(48, cursor_y + 184, 540, cursor_y + 206),
        f"图 1：{title} 的问答与依据关系示意（演示图片，不参与评分）。",
        fontsize=8,
        color=_TEXT_MUTED,
    )

    # Step 5: 页脚与元数据。
    page.draw_line(
        pymupdf.Point(48, PAGE_HEIGHT - 44),
        pymupdf.Point(PAGE_WIDTH - 48, PAGE_HEIGHT - 44),
        color=_GRID,
        width=0.6,
    )
    _write_text(
        page,
        pymupdf.Rect(48, PAGE_HEIGHT - 38, PAGE_WIDTH - 48, PAGE_HEIGHT - 18),
        "qa_test · 仅用于 Modular RAG MCP Server 的 PDF Loader / 评估测试",
        fontsize=7.5,
        color=_TEXT_MUTED,
        align=pymupdf.TEXT_ALIGN_CENTER,
    )
    document.set_metadata(
        {
            "title": title,
            "author": "Modular RAG MCP Server",
            "subject": "QA test PDF fixture with text and image",
            "keywords": "RAG, QA, BM25, RRF, Chroma",
        }
    )
    document.save(output_path, garbage=4, deflate=True)
    document.close()
    return output_path.resolve()


def main() -> int:
    """脚本入口：生成三份 QA 测试 PDF。

    Args:
        无。

    Returns:
        0 成功 / 1 任一份生成失败。

    Raises:
        无。异常被捕获后打印到 stderr。
    """
    # 统一编码，保证中文进度可读。
    _configure_stdio()
    output_dir = _output_dir()

    # 逐份生成；失败立即返回非零，避免留下"部分成功"的歧义。
    for index, (title, qa_pairs) in enumerate(_DOCUMENTS):
        output_path = output_dir / OUTPUT_NAMES[index]
        try:
            written_path = _write_qa_document(
                output_path,
                title,
                qa_pairs,
                _THEMES[index % len(_THEMES)],
            )
        except Exception as exc:  # noqa: BLE001 - CLI 顶层错误需要可读信息
            print(f"[ERROR] Failed to generate {output_path.name}: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Generated: {written_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
