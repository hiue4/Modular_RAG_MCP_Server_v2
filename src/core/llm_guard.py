"""LLM 熔断器：余额不足时快速停用 LLM，避免"每个 chunk 撞一次 402"的日志风暴与时间浪费。

为什么需要它
------------
DeepSeek 余额耗尽后，每个 chunk 的精修/元数据、每张图的打标都会各发一次请求并拿到
`HTTP 402 Insufficient Balance`。上游的降级逻辑是正确的（回退规则法 / 跳过打标），
但会产生上千行告警、并把本可以 20 秒跑完的文件拖成几分钟。

本模块提供一个**进程级、按连续失败计数**的熔断器：
- 任何调用点捕获到"余额不足"类错误时调用 :func:`note_failure`；
- 连续 3 次后熔断打开，后续调用方先查 :func:`is_open` 直接跳过（不再发请求）；
- 一次成功调用会清零计数（说明余额恢复/换 key 了）；
- CLI 在每个文件开始前 :func:`reset`，让下一个文件仍有机会尝试。

设计原则：
- **只识别"余额不足"**：限流、超时、鉴权失败都不应触发熔断（它们的恢复语义不同）。
- **线程安全**：图片打标是多线程，计数必须加锁。
- **零依赖**：纯标准库，任何层可 import。
"""

from __future__ import annotations

import threading

# 连续多少次"余额不足"后熔断。
DEFAULT_THRESHOLD = 3

_lock = threading.Lock()
_consecutive = 0
_open = False


def is_insufficient_balance(exc: BaseException) -> bool:
    """判断异常是否是"余额不足/欠费"类错误。

    Args:
        exc: 调用方捕获到的异常。

    Returns:
        True 表示应计入熔断（HTTP 402 或文本含 Insufficient Balance）。

    Raises:
        无。

    Note:
        同时匹配状态码 ``402`` 与常见文案；不同 provider 的措辞略有差异。
    """
    text = str(exc).lower()
    return "insufficient balance" in text or "402" in text


def note_failure(exc: BaseException) -> bool:
    """记录一次失败；返回"本次是否刚刚触发熔断"。

    Args:
        exc: 捕获到的异常。

    Returns:
        True 表示本次调用让熔断从关闭变为打开（调用方据此只打一条 error 日志）。

    Raises:
        无。

    Note:
        非余额类错误直接返回当前熔断状态，不增加计数。
    """
    global _consecutive, _open

    if not is_insufficient_balance(exc):
        return _open

    with _lock:
        _consecutive += 1
        if not _open and _consecutive >= DEFAULT_THRESHOLD:
            _open = True
            return True
        return False


def note_success() -> None:
    """记录一次成功调用：清零连续失败计数。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。

    Note:
        熔断已打开时保持打开直到 :func:`reset`——避免余额刚恢复就全量重试造成抖动。
    """
    global _consecutive

    with _lock:
        _consecutive = 0


def is_open() -> bool:
    """熔断是否已打开（打开后调用方应跳过 LLM）。

    Args:
        无。

    Returns:
        True 表示本轮不再尝试 LLM/视觉调用。

    Raises:
        无。
    """
    with _lock:
        return _open


def reset() -> None:
    """复位熔断器（CLI 每个文件开始前调用）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。
    """
    global _consecutive, _open

    with _lock:
        _consecutive = 0
        _open = False


def status_text() -> str:
    """返回熔断器状态，供日志展示。

    Args:
        无。

    Returns:
        如 ``"open (consecutive balance failures: 3)"`` 或 ``"closed"``。

    Raises:
        无。
    """
    with _lock:
        if _open:
            return f"open (consecutive balance failures: {_consecutive})"
        return f"closed (consecutive balance failures: {_consecutive})"
