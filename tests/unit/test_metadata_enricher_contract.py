"""``MetadataEnricher`` 的契约测试（规格 9.4.2）。

覆盖点：

- 规则三件套：标题优先级、摘要句数与 500 字符上限、标签的三类信号与去重排序。
- LLM 固定三行输出（Title / Summary / Tags）的解析与字段兜底。
- LLM 成功（``enriched_by="llm"``）、失败回退规则（``enrich_fallback_reason``）、
  异常兜底（``enriched_by="error"`` + 最小 metadata）。
- 输出与输入等长保序；字段 ``title`` / ``summary`` / ``tags`` 在任何路径都存在。
- trace 的 ``metadata_enricher`` 与 ``llm_enrich`` 埋点。

设计原则：

- 不触网：全部 LLM 调用由假实现或 monkeypatch 替代。
- 规则断言只使用规格里写死的边界（≤100 字符首行、≤150 首句、500 摘要上限等）。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from src.core.settings import Settings, load_settings
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.ingestion.transform.metadata_enricher import MetadataEnricher
from src.libs.llm import ChatResponse

pytestmark = pytest.mark.unit


def _make_settings(*, use_llm: bool, prompt_path: Path | None = None) -> Settings:
    """构造 MetadataEnricher 需要的 Settings。

    Args:
        use_llm: 是否启用 LLM 增强。
        prompt_path: 可选的模板文件路径（绝对路径）。

    Returns:
        覆盖了 ``ingestion.metadata_enricher`` 的 frozen Settings。
    """
    base = load_settings()
    assert base.ingestion is not None
    config: dict[str, object] = {"use_llm": use_llm}
    if prompt_path is not None:
        config["prompt_path"] = str(prompt_path)
    return replace(base, ingestion=replace(base.ingestion, metadata_enricher=config))


def _chunk(text: str, index: int = 0) -> Chunk:
    """构造一个带定位元数据的测试 Chunk。

    Args:
        text: 块正文。
        index: 块序号。

    Returns:
        满足 ``Chunk`` 契约的实例。
    """
    return Chunk(
        id=f"doc_test_{index:04d}_cafebabe",
        text=text,
        metadata={"source_path": "docs/a.pdf", "chunk_index": index},
    )


class FakeLLM:
    """返回固定文本或抛出固定异常的假文本 LLM。"""

    def __init__(self, content: str = "", error: Exception | None = None) -> None:
        """保存假响应。

        Args:
            content: 响应正文。
            error: 非 None 时调用即抛出。
        """
        self.content = content
        self.error = error
        self.calls: list[list[object]] = []

    def chat(self, messages: list[object], **kwargs: object) -> ChatResponse:
        """记录消息并返回预置响应。

        Args:
            messages: 消息列表。
            **kwargs: 预留参数（Enricher 有意不传 trace）。

        Returns:
            预置内容的 ``ChatResponse``。

        Raises:
            Exception: 构造时传入了 ``error`` 则原样抛出。
        """
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return ChatResponse(content=self.content, model="fake")


def _write_prompt(tmp_path: Path) -> Path:
    """写入一个含 ``{chunk_text}`` 占位符的最小模板。

    Args:
        tmp_path: pytest 临时目录。

    Returns:
        模板文件路径。
    """
    prompt = tmp_path / "metadata_enrichment.txt"
    prompt.write_text(
        "Return Title/Summary/Tags for:\n{chunk_text}\n",
        encoding="utf-8",
    )
    return prompt


def test_extract_title_prefers_markdown_heading() -> None:
    """Markdown 标题优先级最高。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))

    assert enricher._extract_title("正文\n\n## 真正的标题\n更多正文") == "真正的标题"  # noqa: SLF001


def test_extract_title_falls_back_to_first_line_then_sentence() -> None:
    """没有 Markdown 标题时用短首行；首行过长/像正文时退到首句。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))

    assert enricher._extract_title("短标题\n正文内容") == "短标题"  # noqa: SLF001

    sentence_text = "This is a long first line that ends with a period.\nSecond line."
    assert (  # noqa: SLF001
        enricher._extract_title(sentence_text)
        == "This is a long first line that ends with a period."
    )


def test_extract_title_final_fallback_and_empty() -> None:
    """首行与首句都过长时截前 100 字符；空文本返回 Untitled。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))
    text = "x" * 200 + ".\n尾行"

    assert enricher._extract_title(text) == "x" * 100  # noqa: SLF001
    assert enricher._extract_title("   ") == "Untitled"  # noqa: SLF001


def test_extract_summary_takes_first_three_sentences() -> None:
    """摘要按 ``. ! ?`` 切句，最多取前三句。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))

    summary = enricher._extract_summary("One. Two. Three. Four.")  # noqa: SLF001

    assert summary == "One. Two. Three."


def test_extract_summary_truncates_at_500_chars() -> None:
    """超长摘要截到 497 字符 + ``...``，总长恰好不超过 500。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))

    summary = enricher._extract_summary("word " * 200)  # noqa: SLF001

    assert len(summary) == 500
    assert summary.endswith("...")


def test_extract_tags_merges_three_signal_types() -> None:
    """大写词 / camelCase / snake_case / 强调词合并、去重并按小写排序。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))
    text = "RAG uses vectorStore and chunk_size plus **important** and API"

    tags = enricher._extract_tags(text)  # noqa: SLF001

    # 去重保留首次出现形态（不改变大小写），仅按小写排序。
    assert tags == ["API", "chunk_size", "important", "RAG", "vectorStore"]


def test_extract_tags_deduplicates_and_caps_at_ten() -> None:
    """大小写不敏感去重，最终最多 10 个。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))
    text = (
        "AB CD EF GH IJ "
        "vectorOne vectorTwo vectorThree vectorFour vectorFive "
        "snake_one snake_two snake_three"
    )

    tags = enricher._extract_tags(text)  # noqa: SLF001

    assert len(tags) == 10
    assert tags == sorted(tags, key=str.lower)
    assert enricher._extract_tags("RAG rag") == ["RAG"]  # noqa: SLF001


def test_parse_llm_response_three_line_format() -> None:
    """固定三行格式必须逐字段解析，Tags 按逗号拆分。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))
    response = (
        "Title: RAG 简介\n"
        "Summary: 这是一个摘要。\n"
        "Tags: rag, retrieval, mcp"
    )

    parsed = enricher._parse_llm_response(response)  # noqa: SLF001

    assert parsed == {
        "title": "RAG 简介",
        "summary": "这是一个摘要。",
        "tags": ["rag", "retrieval", "mcp"],
    }


def test_parse_llm_response_falls_back_for_missing_fields() -> None:
    """缺 Title → Untitled；缺 Summary → 响应前 500 字符；缺 Tags → 空列表。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))

    parsed = enricher._parse_llm_response("just some raw text")  # noqa: SLF001

    assert parsed["title"] == "Untitled"
    assert parsed["summary"] == "just some raw text"
    assert parsed["tags"] == []


def test_rule_transform_fills_all_fields_without_llm() -> None:
    """未启用 LLM 时规则结果必须填满 title/summary/tags 且保留原 metadata。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))
    chunk = _chunk("# 文档标题\n\n第一句。第二句。")

    enriched = enricher.transform([chunk])

    assert len(enriched) == 1
    assert enriched[0].id == chunk.id
    assert enriched[0].text == chunk.text
    assert enriched[0].metadata["title"] == "文档标题"
    assert enriched[0].metadata["summary"]
    assert isinstance(enriched[0].metadata["tags"], list)
    assert enriched[0].metadata["enriched_by"] == "rule"
    assert enriched[0].metadata["source_path"] == "docs/a.pdf"


def test_llm_success_overrides_rule_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """LLM 返回合法三行结果时采用 LLM 值并标记 ``enriched_by="llm"``。"""
    enricher = MetadataEnricher(
        _make_settings(use_llm=True, prompt_path=_write_prompt(tmp_path))
    )
    fake = FakeLLM(
        content="Title: 新标题\nSummary: 新摘要。\nTags: alpha, beta"
    )
    monkeypatch.setattr(MetadataEnricher, "llm", property(lambda self: fake))
    chunk = _chunk("原始正文")

    enriched = enricher.transform([chunk])[0]

    assert enriched.metadata["title"] == "新标题"
    assert enriched.metadata["summary"] == "新摘要。"
    assert enriched.metadata["tags"] == ["alpha", "beta"]
    assert enriched.metadata["enriched_by"] == "llm"
    assert "enrich_fallback_reason" not in enriched.metadata
    assert "原始正文" in fake.calls[0][0].content  # type: ignore[union-attr]


def test_llm_empty_response_falls_back_to_rule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """LLM 空响应 → 规则结果 + ``enrich_fallback_reason="llm_failed"``。"""
    enricher = MetadataEnricher(
        _make_settings(use_llm=True, prompt_path=_write_prompt(tmp_path))
    )
    fake = FakeLLM(content="   ")
    monkeypatch.setattr(MetadataEnricher, "llm", property(lambda self: fake))

    enriched = enricher.transform([_chunk("回退正文")])[0]

    assert enriched.metadata["enriched_by"] == "rule"
    assert enriched.metadata["enrich_fallback_reason"] == "llm_failed"
    assert enriched.metadata["title"] == "回退正文"


def test_missing_prompt_is_caught_as_error_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """prompt 文件缺失抛 FileNotFoundError，由单块兜底转成最小 metadata。"""
    missing = tmp_path / "missing_prompt.txt"
    enricher = MetadataEnricher(
        _make_settings(use_llm=True, prompt_path=missing)
    )
    fake = FakeLLM(content="unused")
    monkeypatch.setattr(MetadataEnricher, "llm", property(lambda self: fake))
    text = "正文" * 80

    enriched = enricher.transform([_chunk(text)])[0]

    assert enriched.id == _chunk(text).id
    assert enriched.metadata["title"] == "Untitled"
    assert enriched.metadata["tags"] == []
    assert enriched.metadata["enriched_by"] == "error"
    assert "prompt not found" in enriched.metadata["enrich_error"]
    assert enriched.metadata["summary"] == f"{text[:100]}..."


def test_rule_exception_is_caught_as_error_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """规则提取抛异常时也不得中断整批，返回 error 元数据。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))

    def _boom(_text: str) -> dict[str, object]:
        raise ValueError("rule boom")

    monkeypatch.setattr(enricher, "_rule_based_enrich", _boom)

    enriched = enricher.transform([_chunk("text")])[0]

    assert enriched.metadata["enriched_by"] == "error"
    assert "rule boom" in enriched.metadata["enrich_error"]
    assert enriched.metadata["title"] == "Untitled"


def test_transform_preserves_length_and_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """多块并行路径下输出等长且 id 顺序不变。"""
    enricher = MetadataEnricher(
        _make_settings(use_llm=True, prompt_path=_write_prompt(tmp_path))
    )
    fake = FakeLLM(content="Title: T\nSummary: S\nTags: a")
    monkeypatch.setattr(MetadataEnricher, "llm", property(lambda self: fake))
    chunks = [_chunk(f"chunk {index}", index) for index in range(4)]

    enriched = enricher.transform(chunks)

    assert [item.id for item in enriched] == [item.id for item in chunks]
    assert all(item.metadata["title"] == "T" for item in enriched)


def test_transform_empty_input_returns_empty() -> None:
    """空输入直接返回空列表。"""
    enricher = MetadataEnricher(_make_settings(use_llm=False))

    assert enricher.transform([]) == []


def test_trace_records_enricher_and_llm_stages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """trace 记录 metadata_enricher 汇总与逐块 llm_enrich 埋点。"""
    enricher = MetadataEnricher(
        _make_settings(use_llm=True, prompt_path=_write_prompt(tmp_path))
    )
    fake = FakeLLM(content="Title: T\nSummary: S\nTags: a")
    monkeypatch.setattr(MetadataEnricher, "llm", property(lambda self: fake))
    trace = TraceContext(trace_type="ingestion")

    enricher.transform([_chunk("one")], trace)

    payload = trace.get_stage_data("metadata_enricher")
    assert payload is not None
    assert payload["total_chunks"] == 1
    assert payload["success_count"] == 1
    assert payload["llm_enhanced_count"] == 1
    assert payload["use_llm"] is True
    llm_payload = trace.get_stage_data("llm_enrich")
    assert llm_payload is not None
    assert llm_payload["success"] is True
    assert llm_payload["response_length"] == len(fake.content)
