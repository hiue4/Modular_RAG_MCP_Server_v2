"""``ChunkRefiner`` 的单元测试（规格 9.4.1）。

覆盖点：

- 规则清洗 7 步的实际效果：代码块保护/还原、页眉页脚与分隔线删除、HTML 注释与标签、
  空白压缩、整体 strip。
- LLM 成功（``refined_by="llm"``）与失败（空输出 / 抛异常 / prompt 缺失）回退规则，
  串行路径写入 ``refine_fallback_reason="llm_failed"``。
- LLM 初始化失败时永久降级为纯规则，不中断摄取。
- 单块异常兜底为 ``refined_by="error"``，且保留原文。
- 输出与输入等长保序，并且不原地修改输入 Chunk。

设计原则：

- 全部 LLM 交互用假实现或 monkeypatch，绝不触网。
- 规则测试只断言规格写死的行为（步骤顺序与保留/删除结果），不依赖正则实现细节。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from src.core.settings import Settings, load_settings
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.ingestion.transform.chunk_refiner import ChunkRefiner
from src.libs.llm import ChatResponse

pytestmark = pytest.mark.unit


def _make_settings(*, use_llm: bool, prompt_path: Path | None = None) -> Settings:
    """构造 ChunkRefiner 需要的 Settings（可注入 prompt 路径）。

    Args:
        use_llm: 是否启用 LLM 精修。
        prompt_path: 可选的模板文件路径（绝对路径）。

    Returns:
        新的 frozen Settings，``ingestion.chunk_refiner`` 已按入参覆盖。
    """
    base = load_settings()
    assert base.ingestion is not None
    config: dict[str, object] = {"use_llm": use_llm}
    if prompt_path is not None:
        config["prompt_path"] = str(prompt_path)
    return replace(base, ingestion=replace(base.ingestion, chunk_refiner=config))


def _chunk(text: str, index: int = 0) -> Chunk:
    """构造一个带定位元数据的测试 Chunk。

    Args:
        text: 块正文。
        index: 块序号，用于生成唯一的 chunk id。

    Returns:
        满足 ``Chunk`` 契约（metadata 含 source_path）的实例。
    """
    return Chunk(
        id=f"doc_test_{index:04d}_deadbeef",
        text=text,
        metadata={"source_path": "docs/a.pdf", "chunk_index": index},
    )


class FakeLLM:
    """可配置返回内容/异常的假文本 LLM。"""

    def __init__(self, content: str = "", error: Exception | None = None) -> None:
        """保存假响应。

        Args:
            content: ``chat`` 返回的 ``ChatResponse.content``。
            error: 非 None 时 ``chat`` 直接抛出该异常。
        """
        self.content = content
        self.error = error
        self.calls: list[dict[str, object]] = []

    def chat(self, messages: list[object], trace: object = None, **kwargs: object) -> ChatResponse:
        """记录调用并返回预置响应。

        Args:
            messages: 消息列表。
            trace: 调用方透传的 trace。
            **kwargs: 预留参数。

        Returns:
            内容为 ``self.content`` 的 ``ChatResponse``。

        Raises:
            Exception: 构造时传入了 ``error`` 则原样抛出。
        """
        self.calls.append({"messages": messages, "trace": trace})
        if self.error is not None:
            raise self.error
        return ChatResponse(content=self.content, model="fake")


def _write_prompt(tmp_path: Path) -> Path:
    """写入一个含 ``{text}`` 占位符的最小 prompt 模板。

    Args:
        tmp_path: pytest 临时目录。

    Returns:
        模板文件路径。
    """
    prompt = tmp_path / "chunk_refinement.txt"
    prompt.write_text("Clean the text below.\n{text}\nRefined:", encoding="utf-8")
    return prompt


def test_rule_refine_applies_all_seven_steps() -> None:
    """综合用例：一次清洗同时命中代码块保护、页眉页脚、HTML、空白与 strip。"""
    refiner = ChunkRefiner(_make_settings(use_llm=False))
    text = (
        "Intro paragraph.\n\n"
        + "─" * 12
        + "\nPage 3 of 12\n"
        + "─" * 12
        + "\n\n"
        "<!-- hidden comment -->\n"
        "<b>Bold</b> text with   multiple    spaces.\n\n\n\n"
        "```python\n"
        "x = 1  # <tag> and   spaces\n"
        "```\n"
        "   \n"
    )

    refined = refiner._rule_based_refine(text)  # noqa: SLF001 - 直接验证规则实现

    assert refined.startswith("Intro paragraph.")
    assert "─" not in refined
    assert "Page 3" not in refined
    assert "hidden comment" not in refined
    assert "<b>" not in refined
    assert "Bold text with multiple spaces." in refined
    assert "multiple    spaces" not in refined
    assert "\n\n\n" not in refined
    assert "```python\nx = 1  # <tag> and   spaces\n```" in refined
    assert refined == refined.strip()


def test_rule_refine_removes_header_footer_and_separators() -> None:
    """页眉页脚块（含页码关键词）与孤立长横线都必须删除，正文保留。"""
    refiner = ChunkRefiner(_make_settings(use_llm=False))
    text = (
        "Body line\n"
        + "─" * 14
        + "\nConfidential\n"
        + "─" * 14
        + "\n"
        + "─" * 20
        + "\nEnd line"
    )

    refined = refiner._rule_based_refine(text)  # noqa: SLF001

    assert "Body line" in refined
    assert "End line" in refined
    assert "Confidential" not in refined
    assert "─" not in refined


def test_rule_refine_removes_html_comment_but_keeps_tag_text() -> None:
    """HTML 注释整段丢弃；HTML 标签只删标签、保留内部文本。"""
    refiner = ChunkRefiner(_make_settings(use_llm=False))

    refined = refiner._rule_based_refine("A<!-- note --><b>B</b><i>C</i>")  # noqa: SLF001

    assert refined == "ABC"


def test_rule_refine_collapses_spaces_and_newlines() -> None:
    """多空格/制表符折叠为一个空格，3+ 换行折叠为 2，行尾空白去掉。"""
    refiner = ChunkRefiner(_make_settings(use_llm=False))

    refined = refiner._rule_based_refine("a   b\t\tc   \n\n\n\nd")  # noqa: SLF001

    assert refined == "a b c\n\nd"


def test_rule_refine_strips_and_handles_empty_input() -> None:
    """首尾空白与空行被 strip；空输入返回空串。"""
    refiner = ChunkRefiner(_make_settings(use_llm=False))

    assert refiner._rule_based_refine("\n\n  hello  \n\n") == "hello"  # noqa: SLF001
    assert refiner._rule_based_refine("") == ""  # noqa: SLF001


def test_llm_success_uses_llm_text_and_keeps_braces_safe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """LLM 返回非空文本时采用它，且正文里的花括号不会击穿 prompt 填充。"""
    refiner = ChunkRefiner(_make_settings(use_llm=True, prompt_path=_write_prompt(tmp_path)))
    fake = FakeLLM(content="  cleaned by llm  ")
    monkeypatch.setattr(ChunkRefiner, "llm", property(lambda self: fake))
    chunk = _chunk("原始 {json: payload} 文本")

    refined = refiner.transform([chunk])

    assert len(refined) == 1
    assert refined[0].text == "cleaned by llm"
    assert refined[0].metadata["refined_by"] == "llm"
    assert "refine_fallback_reason" not in refined[0].metadata
    assert refined[0].id == chunk.id
    # 输入对象不被原地修改（trace 需要清洗前快照）。
    assert chunk.text == "原始 {json: payload} 文本"
    assert "refined_by" not in chunk.metadata
    assert "{json: payload}" in fake.calls[0]["messages"][0].content


def test_llm_empty_response_falls_back_to_rule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """LLM 返回空白文本时回退规则结果，并记录串行 fallback 原因。"""
    refiner = ChunkRefiner(_make_settings(use_llm=True, prompt_path=_write_prompt(tmp_path)))
    fake = FakeLLM(content="   \n ")
    monkeypatch.setattr(ChunkRefiner, "llm", property(lambda self: fake))

    refined = refiner.transform([_chunk("  some   text  ")])

    assert refined[0].text == "some text"
    assert refined[0].metadata["refined_by"] == "rule"
    assert refined[0].metadata["refine_fallback_reason"] == "llm_failed"


def test_runaway_llm_output_falls_back_to_rule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """LLM 输出远超原文（>2 倍且 >2000 字符）视为跑飞，必须回退规则文本。

    这是真实事故的回归：精修模型把 3 个 chunk 扩写到 1 万字符，导致 bge-m3 输入超限、
    整批 embedding 400、整个文件白跑。
    """
    refiner = ChunkRefiner(_make_settings(use_llm=True, prompt_path=_write_prompt(tmp_path)))
    fake = FakeLLM(content="x" * 5000)
    monkeypatch.setattr(ChunkRefiner, "llm", property(lambda self: fake))

    refined = refiner.transform([_chunk("short text")])

    assert refined[0].text == "short text"
    assert refined[0].metadata["refined_by"] == "rule"


def test_llm_exception_falls_back_to_rule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """LLM 调用抛异常时只降级本块，规则文本与 fallback 原因都要写出来。"""
    refiner = ChunkRefiner(_make_settings(use_llm=True, prompt_path=_write_prompt(tmp_path)))
    fake = FakeLLM(error=RuntimeError("api down"))
    monkeypatch.setattr(ChunkRefiner, "llm", property(lambda self: fake))

    refined = refiner.transform([_chunk("  fallback   text  ")])

    assert refined[0].text == "fallback text"
    assert refined[0].metadata["refined_by"] == "rule"
    assert refined[0].metadata["refine_fallback_reason"] == "llm_failed"


def test_missing_prompt_degrades_to_rule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """prompt 文件缺失时 LLM 精修被跳过（返回 None），规则清洗照常产出。"""
    missing = tmp_path / "missing_prompt.txt"
    refiner = ChunkRefiner(_make_settings(use_llm=True, prompt_path=missing))
    fake = FakeLLM(content="should not be used")
    monkeypatch.setattr(ChunkRefiner, "llm", property(lambda self: fake))

    refined = refiner.transform([_chunk("  text  ")])

    assert refined[0].text == "text"
    assert refined[0].metadata["refined_by"] == "rule"
    assert refined[0].metadata["refine_fallback_reason"] == "llm_failed"
    assert fake.calls == []


def test_llm_init_failure_degrades_to_rule_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """LLM 工厂初始化失败时永久关闭 LLM，本次与后续都只走规则。"""

    def _raise(_settings: object) -> None:
        raise RuntimeError("missing api key")

    monkeypatch.setattr(
        "src.ingestion.transform.chunk_refiner.LLMFactory.create", _raise
    )
    refiner = ChunkRefiner(_make_settings(use_llm=True))

    refined = refiner.transform([_chunk("  hello   world  ")])

    assert refiner._use_llm is False  # noqa: SLF001 - 验证降级状态
    assert refined[0].text == "hello world"
    assert refined[0].metadata["refined_by"] == "rule"
    assert "refine_fallback_reason" not in refined[0].metadata


def test_rule_failure_returns_error_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """规则清洗抛异常时返回原文 + ``refined_by="error"``，不中断整批。"""
    refiner = ChunkRefiner(_make_settings(use_llm=False))

    def _boom(_text: str) -> str:
        raise ValueError("rule boom")

    monkeypatch.setattr(refiner, "_rule_based_refine", _boom)
    chunk = _chunk("原始文本")

    refined = refiner.transform([chunk])

    assert len(refined) == 1
    assert refined[0].id == chunk.id
    assert refined[0].text == "原始文本"
    assert refined[0].metadata["refined_by"] == "error"
    assert "rule boom" in refined[0].metadata["refine_error"]


def test_transform_preserves_length_and_order() -> None:
    """纯规则多块路径：输出与输入等长、id 顺序完全一致。"""
    refiner = ChunkRefiner(_make_settings(use_llm=False))
    chunks = [_chunk(f"  chunk   {index}  ", index) for index in range(3)]

    refined = refiner.transform(chunks)

    assert [item.id for item in refined] == [item.id for item in chunks]
    assert [item.text for item in refined] == ["chunk 0", "chunk 1", "chunk 2"]


def test_transform_llm_parallel_preserves_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """启用 LLM 且多块时走并行路径，结果仍必须按输入索引回填。"""
    refiner = ChunkRefiner(_make_settings(use_llm=True, prompt_path=_write_prompt(tmp_path)))
    fake = FakeLLM(content="统一输出")
    monkeypatch.setattr(ChunkRefiner, "llm", property(lambda self: fake))
    chunks = [_chunk(f"raw {index}", index) for index in range(4)]

    refined = refiner.transform(chunks)

    assert [item.id for item in refined] == [item.id for item in chunks]
    assert all(item.text == "统一输出" for item in refined)
    assert all(item.metadata["refined_by"] == "llm" for item in refined)


def test_transform_empty_input_returns_empty() -> None:
    """空输入直接返回空列表（防御性分支）。"""
    refiner = ChunkRefiner(_make_settings(use_llm=False))

    assert refiner.transform([]) == []


def test_trace_records_refiner_summary() -> None:
    """trace 的 chunk_refiner 阶段记录计数与 use_llm/parallel 标志。"""
    refiner = ChunkRefiner(_make_settings(use_llm=False))
    trace = TraceContext(trace_type="ingestion")

    refiner.transform([_chunk("one"), _chunk("two", 1)], trace)

    payload = trace.get_stage_data("chunk_refiner")
    assert payload is not None
    assert payload["total_chunks"] == 2
    assert payload["success_count"] == 2
    assert payload["llm_enhanced_count"] == 0
    assert payload["fallback_count"] == 0
    assert payload["use_llm"] is False
    assert payload["parallel"] is False
    assert trace.elapsed_ms("chunk_refiner") >= 0.0
