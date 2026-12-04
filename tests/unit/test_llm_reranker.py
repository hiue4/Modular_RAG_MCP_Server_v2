"""LLMReranker 单元测试：提示词构造、响应解析、未知 id 丢弃与单候选短路。

为什么需要这个文件
------------------
LLM 精排复用文本 LLM，但 LLM 输出是**不可信输入**：可能带 Markdown 围栏、可能少写字段、
可能编造 passage_id。解析层必须严格（不合格即 ``LLMRerankError``），同时容忍两类常见
"好意"输出（```json 围栏、passage_id 用数字）。本文件把这些边界固化为测试。

设计原则：
- 注入假 LLM（记录 messages、返回可控响应），不构造真实 Provider、不联网。
- 提示词路径显式指向 ``config/prompts/rerank.txt``（真实模板），验证模板加载契约。
- 覆盖成功路径与全部主要失败分支：坏 JSON、根节点非数组、缺字段、非数值 score。

注意事项：
- 单候选短路是规格 8.6 的明确要求：此时不得调用 LLM。
- 未在响应中出现的候选会被丢弃（模型判定为无关），这是既定契约而非 bug。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.libs.llm.base_llm import ChatResponse
from src.libs.reranker.llm_reranker import LLMReranker, LLMRerankError

pytestmark = pytest.mark.unit

PROMPT_PATH = Path(__file__).resolve().parents[2] / "config" / "prompts" / "rerank.txt"


class _FakeLLM:
    """可编程的 LLM 替身，记录 chat 调用并返回预设响应。"""

    def __init__(self, response: Any = "", error: Exception | None = None) -> None:
        """保存响应与可选异常。

        Args:
            response: ``chat`` 的返回值（str 或 ChatResponse）。
            error: 非 None 时 ``chat`` 直接抛出。
        """
        self.response = response
        self.error = error
        self.calls: list[list[Any]] = []

    def chat(self, messages: list[Any], trace: Any = None, **kwargs: Any) -> Any:
        """记录消息并返回预设响应。

        Args:
            messages: 消息列表。
            trace: 忽略。
            **kwargs: 忽略。

        Returns:
            预设响应。

        Raises:
            Exception: ``error`` 非 None 时抛出。
        """
        self.calls.append(list(messages))
        if self.error is not None:
            raise self.error
        return self.response


def _reranker(response: Any = "", error: Exception | None = None) -> tuple[LLMReranker, _FakeLLM]:
    """构造注入假 LLM 的精排器。

    Args:
        response: 假 LLM 的返回值。
        error: 假 LLM 要抛出的异常。

    Returns:
        ``(reranker, fake_llm)`` 二元组。
    """
    llm = _FakeLLM(response=response, error=error)
    return LLMReranker(prompt_path=str(PROMPT_PATH), llm=llm), llm


def _candidates() -> list[dict[str, Any]]:
    """构造三条候选。

    Returns:
        带 id/text/score 的候选列表。
    """
    return [
        {"id": "a", "text": "alpha", "score": 0.9},
        {"id": "b", "text": "beta", "score": 0.8},
        {"id": "c", "text": "gamma", "score": 0.7},
    ]


def test_prompt_template_is_loaded_at_construction() -> None:
    """验证契约：构造期读取真实提示词模板；文件缺失抛 LLMRerankError。"""
    reranker, _ = _reranker()
    assert "score" in reranker.prompt_template.lower()

    with pytest.raises(LLMRerankError):
        LLMReranker(prompt_path=str(PROMPT_PATH.parent / "missing.txt"), llm=_FakeLLM())


def test_empty_prompt_template_raises(tmp_path: Path) -> None:
    """验证契约：模板为空（纯空白）比文件缺失更隐蔽，必须显式报错。"""
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n\t", encoding="utf-8")

    with pytest.raises(LLMRerankError) as excinfo:
        LLMReranker(prompt_path=str(empty), llm=_FakeLLM())

    assert "empty" in str(excinfo.value)


def test_rerank_parses_json_and_sorts_descending() -> None:
    """验证契约：解析 JSON 数组、写 rerank_score、按分数降序返回。"""
    reranker, llm = _reranker(
        '[{"passage_id": "a", "score": 1}, {"passage_id": "b", "score": 3}, '
        '{"passage_id": "c", "score": 2}]'
    )

    results = reranker.rerank("which one?", _candidates())

    assert [item["id"] for item in results] == ["b", "c", "a"]
    assert [item["rerank_score"] for item in results] == [3.0, 2.0, 1.0]
    assert all(item["score"] in (0.7, 0.8, 0.9) for item in results)
    # 提示词必须包含 query 与每条候选文本，且只发一条 user 消息。
    assert len(llm.calls) == 1
    prompt = llm.calls[0][0].content
    assert "which one?" in prompt
    assert "[a] alpha" in prompt
    assert "[b] beta" in prompt
    assert "[c] gamma" in prompt


def test_markdown_code_fences_are_stripped() -> None:
    """验证契约：```json 围栏被剥掉后仍能正常解析。"""
    reranker, _ = _reranker(
        '```json\n[{"passage_id": "a", "score": 2}, {"passage_id": "b", "score": 1}]\n```'
    )

    results = reranker.rerank("q", _candidates())

    assert [item["id"] for item in results] == ["a", "b"]


def test_llm_chat_response_object_is_accepted() -> None:
    """验证契约：LLM 返回带 content 属性的 ChatResponse 时同样可解析。"""
    reranker, _ = _reranker(
        ChatResponse(
            content='[{"passage_id": "c", "score": 3}, {"passage_id": "a", "score": 1}]',
            model="fake",
        )
    )

    results = reranker.rerank("q", _candidates())

    assert [item["id"] for item in results] == ["c", "a"]


def test_unknown_passage_ids_are_dropped() -> None:
    """验证契约：模型编造/多写的 passage_id 静默丢弃，不进入结果。"""
    reranker, _ = _reranker(
        '[{"passage_id": "a", "score": 2}, {"passage_id": "zzz", "score": 3}, '
        '{"passage_id": "b", "score": 1}]'
    )

    results = reranker.rerank("q", _candidates())

    assert [item["id"] for item in results] == ["a", "b"]


def test_duplicate_passage_id_keeps_first_score() -> None:
    """验证契约：同一候选被重复打分时只保留第一条，避免重复结果污染下游。"""
    reranker, _ = _reranker(
        '[{"passage_id": "a", "score": 1}, {"passage_id": "a", "score": 3}, '
        '{"passage_id": "b", "score": 2}]'
    )

    results = reranker.rerank("q", _candidates())

    assert [item["id"] for item in results] == ["b", "a"]
    assert results[1]["rerank_score"] == 1.0


def test_numeric_passage_id_is_normalized_to_string() -> None:
    """验证契约：模型输出数字 passage_id 时按字符串匹配（1 对应 id "1"）。"""
    candidates = [{"id": "1", "text": "one"}, {"id": "2", "text": "two"}]
    reranker, _ = _reranker(
        '[{"passage_id": 1, "score": 3}, {"passage_id": 2, "score": 1}]'
    )

    results = reranker.rerank("q", candidates)

    assert [item["id"] for item in results] == ["1", "2"]


def test_single_candidate_short_circuits_without_llm_call() -> None:
    """验证契约：单候选直接返回浅拷贝，不调用 LLM（规格 8.6）。"""
    reranker, llm = _reranker('[{"passage_id": "a", "score": 3}]')

    single = [{"id": "a", "text": "only", "score": 0.5}]
    results = reranker.rerank("q", single)

    assert results == single
    assert results is not single
    assert llm.calls == []


def test_empty_candidates_short_circuit() -> None:
    """验证契约：空候选返回空列表且不调用 LLM。"""
    reranker, llm = _reranker('[]')

    assert reranker.rerank("q", []) == []
    assert llm.calls == []


@pytest.mark.parametrize(
    "response",
    [
        "not json at all",
        '{"passage_id": "a", "score": 1}',
        '[{"score": 1}]',
        '[{"passage_id": "a"}]',
        '[{"passage_id": "a", "score": "high"}]',
        '[{"passage_id": true, "score": 1}]',
        "[1, 2, 3]",
        "   ",
    ],
)
def test_bad_llm_responses_raise_llm_rerank_error(response: str) -> None:
    """验证契约：非法 JSON/根节点非数组/缺字段/类型错误统一抛 LLMRerankError。"""
    reranker, _ = _reranker(response)

    with pytest.raises(LLMRerankError):
        reranker.rerank("q", _candidates())


def test_parse_response_rejects_non_string_payload() -> None:
    """验证契约：响应解析器只接受字符串；dict 等类型直接抛结构异常。"""
    reranker, _ = _reranker()

    with pytest.raises(LLMRerankError) as excinfo:
        reranker._parse_llm_response({"passage_id": "a"})

    assert "must be a string" in str(excinfo.value)


def test_llm_call_failure_is_wrapped() -> None:
    """验证契约：LLM 客户端异常被包成 LLMRerankError（不内部降级）。"""
    reranker, _ = _reranker(error=RuntimeError("api timeout"))

    with pytest.raises(LLMRerankError) as excinfo:
        reranker.rerank("q", _candidates())

    message = str(excinfo.value)
    assert "LLM rerank call failed" in message
    assert "api timeout" in message


def test_candidates_without_id_use_positional_placeholder() -> None:
    """验证契约：无 id 候选在提示词与映射中使用 passage_{1-based} 兜底。"""
    r_llm = _FakeLLM('[{"passage_id": "passage_1", "score": 2}, '
                     '{"passage_id": "passage_2", "score": 1}]')
    reranker = LLMReranker(prompt_path=str(PROMPT_PATH), llm=r_llm)
    candidates = [{"text": "first"}, {"text": "second"}]

    results = reranker.rerank("q", candidates)

    assert results[0]["text"] == "first"
    assert results[1]["text"] == "second"
    assert "[passage_1] first" in r_llm.calls[0][0].content


def test_invalid_query_or_candidates_raise_value_error() -> None:
    """验证契约：空 query / 非列表候选在 LLM 调用前抛 ValueError。"""
    reranker, llm = _reranker("[]")

    with pytest.raises(ValueError):
        reranker.rerank("  ", _candidates())
    with pytest.raises(ValueError):
        reranker.rerank("q", "not-a-list")  # type: ignore[arg-type]

    assert llm.calls == []
