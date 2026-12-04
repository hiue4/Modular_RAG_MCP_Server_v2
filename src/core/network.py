"""进程级网络代理策略：让 RAG 进程直连，而不影响机器上其它应用。

为什么需要它
------------
很多代理客户端（Clash / v2ray / 公司 VPN）会把 `HTTP_PROXY` / `HTTPS_PROXY` 注入到
新开的终端里，或者设置 Windows 系统代理。前者会让本项目的 httpx / openai SDK 也走代理：

- 视觉/文本请求多绕一跳，单张图从 1.7 秒变成 20+ 秒；
- 代理不稳定时表现为"卡在 SSL read"，看起来像死锁。

但代理本身是用户其它应用（浏览器、IDE）需要的，**不能全局关掉**。本模块的做法是：
只在本进程启动早期、构造任何 HTTP 客户端之前，把代理环境变量从 `os.environ` 里摘掉。
环境变量是**进程私有**的，因此：

- 本进程（含它 fork 出的子进程，如 streamlit）直连；
- 机器上其它进程完全不受影响；
- 退出后无需恢复（改动只存在于本进程内存里）。

设计原则：
- **显式开启**：只有 `MODULAR_RAG_DISABLE_PROXY=1`（或 CLI 的 `--no-proxy`）才生效，
  默认行为与原来完全一致。
- **幂等**：重复调用只摘一次；返回值可用于日志。
- **早于客户端创建**：httpx 在 `Client()` 构造时读取环境变量，openai SDK 同理，
  所以必须在任何 Provider 实例化之前调用（CLI 的 main 开头、MCP 的 server 启动处）。

注意事项：
- 只摘代理相关变量，不动 `NO_PROXY` 以外的任何环境（如 API Key）。
- 若用户的网络**必须**经代理才能出网（例如公司内网白名单），不要开这个开关。
"""

from __future__ import annotations

import os

# 需要摘掉的代理变量（大小写两套，Windows 上两者都可能出现）。
PROXY_ENV_VARS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)

# 开关变量名：设为 1/true/yes/on 时生效。
DISABLE_PROXY_ENV = "MODULAR_RAG_DISABLE_PROXY"

# 记录是否已经执行过（幂等）；同时保存被摘掉的变量名，供日志展示。
_applied = False
_removed: list[str] = []


def is_proxy_disabled() -> bool:
    """判断当前进程是否被要求禁用代理。

    Args:
        无。

    Returns:
        True 表示 `MODULAR_RAG_DISABLE_PROXY` 被设为真值。

    Raises:
        无。

    Example:
        >>> os.environ["MODULAR_RAG_DISABLE_PROXY"] = "1"
        >>> is_proxy_disabled()
        True
    """
    value = os.environ.get(DISABLE_PROXY_ENV, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def disable_proxy_for_process() -> list[str]:
    """从当前进程环境里摘掉代理变量（幂等）。

    Args:
        无。

    Returns:
        本次（或此前）被摘掉的变量名列表；未开启开关时返回空列表。

    Raises:
        无。

    Note:
        同时把 `NO_PROXY` / `no_proxy` 设为 `*`，作为双保险：即使某个库自己缓存了
        `HTTPS_PROXY`（理论上不会），`NO_PROXY=*` 也会让 requests/urllib 直连。
    """
    global _applied, _removed

    # Step 1: 未开启开关 → 什么都不做，保持默认行为。
    if not is_proxy_disabled():
        return []

    # Step 2: 已执行过 → 直接返回上次结果（幂等）。
    if _applied:
        return list(_removed)

    # Step 3: 逐个摘除并记录，供 CLI 打印"本次直连，移除了哪些变量"。
    removed: list[str] = []
    for name in PROXY_ENV_VARS:
        if name in os.environ:
            os.environ.pop(name, None)
            removed.append(name)

    # Step 4: NO_PROXY=* 双保险（部分库会自己解析 NO_PROXY）。
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"

    _applied = True
    _removed = removed
    return list(removed)


def proxy_policy_summary() -> str:
    """返回一句可写进日志的代理策略描述。

    Args:
        无。

    Returns:
        如 ``"proxy disabled (removed: HTTPS_PROXY)"`` 或 ``"proxy env unchanged"``。

    Raises:
        无。

    Note:
        CLI 启动时打一行，事后看日志就能确认"这次到底走没走代理"。
    """
    if not is_proxy_disabled():
        return "proxy env unchanged (direct only if no proxy vars are set)"
    if not _applied:
        return "proxy policy requested but not applied yet"
    if not _removed:
        return "proxy disabled for this process (no proxy env vars were set)"
    return "proxy disabled for this process (removed: " + ", ".join(_removed) + ")"
