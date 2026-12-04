"""MCP Server 进程入口：只做「加载配置 → 委托给 server 层」两件事。

为什么存在这个模块
------------------
MCP 客户端（Claude Desktop / Cursor / MCP Inspector）以**子进程**方式拉起本文件，
并用 stdin / stdout 承载 JSON-RPC 报文：stdout 是协议专线，除了报文不能出现任何字节。
进程启动序列里有两件事必须在协议循环开始之前、并且在**同一个地方**完成：

1. **把全部日志改道 stderr**——否则任何一条库里的 ``print`` 或默认 StreamHandler
   都会弄脏 stdout，客户端直接判定握手失败，症状是"连不上"；
2. **在主线程预导入重型依赖**——chromadb / pydantic / onnxruntime 这类包必须赶在
   anyio 的 stdio 后台线程开始读 stdin 之前导入完毕，否则会踩 Python 全局导入锁
   死锁（详见 ``server._preload_heavy_imports`` 的 20 行说明）。

如果 main 再写一遍"启动协议循环"的逻辑，就会与 server 层形成两套启动序列：谁先谁后、
哪一套漏了日志重定向，只能靠人记；一旦分叉，症状就是"客户端偶尔连不上"这种最难查的
偶发故障。因此 main 只做两件事：**校验配置、委托**。

设计原则：
- **Fail-fast 且可操作**：配置错误在导入 chromadb / mcp 之前就以 stderr 一行说明报出，
  返回码 1；用户看到的是文件路径与字段名，而不是 40 行 traceback。
- **延迟导入**：配置不对时不为重型依赖付导入成本，失败反馈从"数秒后超时"变成"立刻报错"。
- **stdout 圣洁**：本模块不向 stdout 写任何字节。

注意事项：
- 这不是通用 CLI，不要在这里加 argparse 子命令：工具参数由 MCP 客户端通过
  ``tools/call`` 报文提供；人工检索请用 ``scripts/query.py``。
- 退出码语义：0 = 正常结束（客户端关闭 stdin → EOF）；1 = 配置或启动阶段失败。
"""

from __future__ import annotations

import sys

from src.core.settings import SettingsError, load_settings


def main() -> int:
    """加载并校验配置，然后启动 stdio MCP Server（阻塞直到客户端关闭 stdin）。

    Args:
        无。配置文件固定为 ``<repo>/config/settings.yaml``（由 :func:`load_settings`
        的缺省行为决定，相对路径锚定仓库根，与当前工作目录无关）。

    Returns:
        进程退出码：``0`` 表示协议循环正常结束（EOF）；``1`` 表示配置错误或 server 层
        无法导入（缺依赖）。

    Raises:
        无。预期的启动失败被翻译成 stderr 提示 + 返回码——MCP 客户端只能看到退出码与
        stderr 内容，抛 traceback 对最终使用者没有额外价值。

    Note:
        本函数**不**捕获 ``KeyboardInterrupt``：Ctrl+C 交给 Python 默认处理并以 130 退出，
        这符合人工调试时的直觉。``load_settings`` 的返回值刻意不接收——这里只需要
        "配置是否合法"，真正的 Settings 由各工具在自己的初始化路径上按需加载，
        避免在进程入口处长期持有一份可能与工具层重建结果不一致的副本。
    """
    # Step 1: 先校验配置——它是唯一的外部事实来源，配置错了就没必要再导入 chromadb/mcp。
    try:
        load_settings()
    except (SettingsError, FileNotFoundError) as exc:
        # 只写 stderr：stdout 已被 MCP 协议占用，多一个字符都可能让客户端解析失败。
        print(f"[modular-rag-mcp-server] configuration error: {exc}", file=sys.stderr)
        # 给出下一步动作，避免用户面对一行英文异常不知所措。
        print(
            "[modular-rag-mcp-server] fix config/settings.yaml (see README) and retry.",
            file=sys.stderr,
        )
        return 1

    # Step 2: 网络策略——如果启动环境里设置了 MODULAR_RAG_DISABLE_PROXY=1，
    # 就在这里把代理变量从本进程摘掉（只影响本进程，其它应用不受影响）。
    from src.core.network import disable_proxy_for_process, proxy_policy_summary

    disable_proxy_for_process()
    print(f"[modular-rag-mcp-server] {proxy_policy_summary()}", file=sys.stderr)

    # Step 3: 配置通过后才惰性导入 server 层——重依赖的导入成本只在这一刻之后才付。
    try:
        from src.mcp_server.server import run_stdio_server
    except ImportError as exc:  # pragma: no cover - 依赖缺失属于环境问题，无法在此单测
        print(f"[modular-rag-mcp-server] failed to import server layer: {exc}", file=sys.stderr)
        print("[modular-rag-mcp-server] run `uv sync` to install dependencies.", file=sys.stderr)
        return 1

    # Step 3: 全权委托——日志改道、重模块预导入、协议循环都集中在 server 层完成，
    # 保证"启动序列"全项目只有一份实现（这就是本模块存在的全部理由）。
    return run_stdio_server()


if __name__ == "__main__":
    # 用 SystemExit 携带 main() 的返回值，让 shell / MCP 客户端拿到正确退出码。
    raise SystemExit(main())
