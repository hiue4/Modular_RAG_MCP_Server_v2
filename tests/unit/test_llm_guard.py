"""LLM 熔断器（src/core/llm_guard.py）的单元测试。

覆盖点：

- 只有"余额不足/402"类错误才计数，普通超时/限流不计；
- 连续 3 次后熔断打开，之后保持打开直到 reset；
- 一次成功调用清零连续计数；
- reset 可在下一个文件开始前恢复。
"""

from __future__ import annotations

from src.core import llm_guard


def _reset() -> None:
    """复位熔断器。"""
    llm_guard.reset()


def test_balance_error_detection() -> None:
    """402 与 Insufficient Balance 都识别。"""
    assert llm_guard.is_insufficient_balance(RuntimeError("HTTP 402: Insufficient Balance"))
    assert llm_guard.is_insufficient_balance(RuntimeError("error code: 402"))
    assert not llm_guard.is_insufficient_balance(RuntimeError("connection timeout"))
    assert not llm_guard.is_insufficient_balance(RuntimeError("HTTP 429 rate limited"))


def test_trips_after_three_consecutive_failures() -> None:
    """连续 3 次余额不足后打开，且只在第三次返回 True。"""
    _reset()
    exc = RuntimeError("HTTP 402 Insufficient Balance")

    assert llm_guard.note_failure(exc) is False
    assert llm_guard.note_failure(exc) is False
    assert llm_guard.note_failure(exc) is True
    assert llm_guard.is_open() is True
    # 已打开后继续失败不再重复"刚刚触发"。
    assert llm_guard.note_failure(exc) is False


def test_non_balance_errors_do_not_trip() -> None:
    """普通错误不计数、不熔断。"""
    _reset()

    for _ in range(5):
        assert llm_guard.note_failure(RuntimeError("timeout")) is False

    assert llm_guard.is_open() is False


def test_success_resets_counter() -> None:
    """成功一次后连续计数清零，需要重新累计 3 次才熔断。"""
    _reset()
    exc = RuntimeError("HTTP 402")

    llm_guard.note_failure(exc)
    llm_guard.note_failure(exc)
    llm_guard.note_success()
    assert llm_guard.note_failure(exc) is False
    assert llm_guard.note_failure(exc) is False
    assert llm_guard.is_open() is False
    assert llm_guard.note_failure(exc) is True


def test_reset_closes_breaker() -> None:
    """reset 后熔断关闭，新文件可以重新尝试。"""
    _reset()
    exc = RuntimeError("HTTP 402")
    for _ in range(3):
        llm_guard.note_failure(exc)
    assert llm_guard.is_open() is True

    llm_guard.reset()

    assert llm_guard.is_open() is False
    assert "closed" in llm_guard.status_text()
