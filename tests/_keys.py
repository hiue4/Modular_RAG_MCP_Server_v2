"""测试用密钥探测：区分"真的配了密钥"与"只是把 .env.example 复制过来了"。

为什么需要它
------------
`.env.example` 里的占位符（``sk-xxxx``）会被 python-dotenv 加载进 ``os.environ``，
于是"变量存在"不再等于"能发起真实调用"。若测试只用 ``os.getenv(...)`` 判断，
复制了示例文件但没填真 key 的机器会**不 skip 而直接发网络请求**，最终以 401 失败——
这会把"环境没配好"误报成"代码坏了"。

设计原则：
- **只看形状，不联网**：长度 + 典型占位词启发式，零请求、零副作用。
- **单一实现**：所有测试共用本模块，避免每个文件各写一份判断后逐渐分叉。

注意事项：
- 这是"是否值得尝试真实调用"的闸门，不是安全校验；真实无效 key 仍可能通过这里，
  由用例自身的网络错误兜底。
"""

from __future__ import annotations

import os

# 明显不是真 key 的标记词（与 `.env.example` 的占位符风格对应）。
_PLACEHOLDER_MARKERS = ("xxxx", "your_", "your-", "changeme", "placeholder", "sk-xxx")


def has_real_key(*names: str) -> bool:
    """判断给定的环境变量里是否至少有一个"看起来是真的"密钥。

    Args:
        *names: 候选环境变量名，例如 ``("OPENAI_API_KEY",)``。

    Returns:
        True 表示至少一个变量存在、长度 >= 16 且不含占位词。

    Raises:
        无。

    Example:
        >>> import os
        >>> os.environ["DEMO_KEY"] = "sk-1234567890abcdef"
        >>> has_real_key("DEMO_KEY")
        True
        >>> os.environ["DEMO_KEY"] = "sk-xxxx"
        >>> has_real_key("DEMO_KEY")
        False
    """
    for name in names:
        value = os.environ.get(name, "").strip()
        # 短于 16 字符在主流厂商的 key 里不可能出现，直接视为占位符。
        if len(value) < 16:
            continue
        lowered = value.lower()
        if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
            continue
        return True
    return False
