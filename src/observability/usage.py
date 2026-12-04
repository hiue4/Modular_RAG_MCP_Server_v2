"""进程内 token 用量统计：为"这次花了多少钱"提供精确数据。

为什么需要它
------------
费用只能从 API 返回的 ``usage``（prompt/completion tokens）算准；日志里的字符数只是
估算。LLM / Vision / Embedding 的返回都带 usage，但此前代码只用 content、把 usage
丢掉了，导致事后无法对账。

本模块是一个**进程级累加器**：
- 各调用点在拿到响应后 ``record(...)`` 一次（kind 区分 refine / enrich / vision / embedding）；
- CLI 每处理完一个文件就 ``snapshot()`` 并落盘到 ``logs/YYYY-MM-DD/usage.jsonl``；
- ``scripts/cost_report.py`` 读这个文件 + 价目表，输出按文件/按服务的费用。

设计原则：
- **线程安全**：图片打标是多线程的，累加必须加锁。
- **零依赖**：纯标准库，任何层都能 import，不引入循环依赖。
- **失败静默**：统计是旁路，record 绝不抛异常影响业务。

注意事项：
- 只统计"成功拿到响应"的调用；402/400 等失败调用不产生 token 费用，不应计入。
- Ollama 等本地模型没有真实账单，usage 由 provider 自拼，仅作参考。
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from src.core.settings import resolve_path


@dataclass
class UsageEntry:
    """一个 (kind, model) 组合的累计用量。

    Attributes:
        kind: 调用类型：``refine`` / ``enrich`` / ``vision`` / ``embedding`` / ``llm``。
        model: 模型名。
        calls: 成功调用次数。
        prompt_tokens: 输入 token 总数。
        completion_tokens: 输出 token 总数。

    Example:
        >>> UsageEntry(kind="refine", model="deepseek-flash", calls=1, prompt_tokens=100).calls
        1
    """

    kind: str
    model: str
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, prompt: int, completion: int) -> None:
        """累加一次调用。

        Args:
            prompt: 本次输入 token 数（负数按 0 处理）。
            completion: 本次输出 token 数（负数按 0 处理）。

        Returns:
            None。

        Raises:
            无。
        """
        self.calls += 1
        self.prompt_tokens += max(int(prompt), 0)
        self.completion_tokens += max(int(completion), 0)

    def to_dict(self) -> dict[str, Any]:
        """序列化为 dict（写 JSONL 用）。

        Args:
            无。

        Returns:
            含全部字段的 dict。

        Raises:
            无。
        """
        return {
            "kind": self.kind,
            "model": self.model,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


@dataclass
class UsageTracker:
    """线程安全的用量累加器。

    Attributes:
        _entries: ``(kind, model) -> UsageEntry``。
        _lock: 保护并发 record/snapshot。

    Example:
        >>> tracker = UsageTracker()
        >>> tracker.record("refine", "deepseek-flash", 100, 200)
        >>> tracker.totals()["prompt_tokens"]
        100
    """

    _entries: dict[tuple[str, str], UsageEntry] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(
        self,
        kind: str,
        model: str,
        prompt_tokens: Any,
        completion_tokens: Any,
    ) -> None:
        """记录一次成功调用。

        Args:
            kind: 调用类型。
            model: 模型名；None 时记 ``"unknown"``。
            prompt_tokens: 输入 token 数（可为 None/字符串，内部转 int）。
            completion_tokens: 输出 token 数。

        Returns:
            None。

        Raises:
            无。任何类型问题都被吞掉——统计不能影响业务。
        """
        try:
            prompt = int(prompt_tokens or 0)
            completion = int(completion_tokens or 0)
        except (TypeError, ValueError):
            return

        key = (str(kind), str(model or "unknown"))
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = UsageEntry(kind=key[0], model=key[1])
                self._entries[key] = entry
            entry.add(prompt, completion)

    def snapshot(self) -> list[dict[str, Any]]:
        """返回当前累计的副本（不清空）。

        Args:
            无。

        Returns:
            ``[{kind, model, calls, prompt_tokens, completion_tokens}, ...]``。

        Raises:
            无。
        """
        with self._lock:
            return [entry.to_dict() for entry in self._entries.values()]

    def totals(self) -> dict[str, int]:
        """返回跨 kind 的总量。

        Args:
            无。

        Returns:
            ``{calls, prompt_tokens, completion_tokens}``。

        Raises:
            无。
        """
        with self._lock:
            return {
                "calls": sum(entry.calls for entry in self._entries.values()),
                "prompt_tokens": sum(entry.prompt_tokens for entry in self._entries.values()),
                "completion_tokens": sum(
                    entry.completion_tokens for entry in self._entries.values()
                ),
            }

    def reset(self) -> None:
        """清空累计（每个文件开始前调用）。

        Args:
            无。

        Returns:
            None。

        Raises:
            无。
        """
        with self._lock:
            self._entries.clear()


# 进程级单例：各调用点直接 import 这里的函数即可。
_TRACKER = UsageTracker()


def record_usage(
    kind: str,
    model: str | None,
    usage: dict[str, Any] | None,
) -> None:
    """从厂商 usage 字典里取 prompt/completion 并累加。

    Args:
        kind: 调用类型（refine / enrich / vision / embedding / llm）。
        model: 模型名。
        usage: 响应里的 usage 字典，可能含 ``prompt_tokens`` / ``completion_tokens``，
            也可能只有 ``total_tokens``（部分本地实现）。

    Returns:
        None。

    Raises:
        无。

    Note:
        只有 total_tokens 时把它整体记到输入侧，至少能反映规模；不会伪造输出 token。
    """
    if not usage:
        return
    prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
    completion = usage.get("completion_tokens", usage.get("output_tokens"))
    if prompt is None and completion is None:
        prompt = usage.get("total_tokens")
    _TRACKER.record(kind, model or "unknown", prompt, completion)


def snapshot_usage() -> list[dict[str, Any]]:
    """返回当前进程累计用量的副本。

    Args:
        无。

    Returns:
        条目列表。

    Raises:
        无。
    """
    return _TRACKER.snapshot()


def reset_usage() -> None:
    """清空累计（CLI 每文件开始前调用）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。
    """
    _TRACKER.reset()


def usage_totals() -> dict[str, int]:
    """返回当前进程累计总量。

    Args:
        无。

    Returns:
        ``{calls, prompt_tokens, completion_tokens}``。

    Raises:
        无。
    """
    return _TRACKER.totals()


def flush_usage(
    path: str | Path,
    *,
    source_path: str = "",
    collection: str = "",
    extra: dict[str, Any] | None = None,
) -> Path | None:
    """把当前累计写成一 delimited JSONL 行（并保留累计，由调用方决定是否 reset）。

    Args:
        path: 目标文件；相对路径经 resolve_path 解析。
        source_path: 本次处理的文件路径（便于按文件对账）。
        collection: 集合名。
        extra: 额外字段（如 elapsed_ms）。

    Returns:
        写入的文件路径；写失败返回 None。

    Raises:
        无。统计落盘失败只影响对账，不影响摄取。
    """
    entries = _TRACKER.snapshot()
    if not entries:
        return None
    target = resolve_path(path)
    line = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source_path": source_path,
        "collection": collection,
        "entries": entries,
        "totals": _TRACKER.totals(),
        **(extra or {}),
    }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
    except OSError:
        return None
    return target
