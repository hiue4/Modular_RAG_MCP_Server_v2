"""stdio MCP Server 的启动装配：日志改道 → 重模块预导入 → 协议循环。

为什么存在这个模块
------------------
``main.py`` 只做"校验配置 + 委托"，真正的启动序列在这里。之所以把启动序列单独成模块，
是因为它必须**严格有序**，而且每一步出错都是"在我机器上没事、在客户端里偶发连不上"
的类型——必须有一处能一眼读懂的权威实现：

    main()
      └─ run_stdio_server()                    同步封装（asyncio.run）
           └─ run_stdio_server_async()
                ├─ ① 全部日志 → stderr          stdout 是协议专线，必须最先改道
                ├─ ② 主线程预导入重模块         规避 Python 全局导入锁死锁（见下）
                ├─ ③ create_mcp_server(...)     注册三个工具
                └─ ④ mcp.server.stdio.stdio_server()  协议循环（阻塞到 EOF）

设计原则：
- **顺序即正确性**：①②必须在 ④ 之前完成，并且必须在**主线程**里完成；代码顺序就是契约。
- **容忍可选依赖缺失**：预导入失败只记 debug 日志，工具调用时会各自报错；一个可选依赖
  缺失不应该让整个 MCP 服务起不来（``tools/list`` 仍需可用）。
- **单点装配**：测试 / Dashboard 需要同款服务器对象时，调用 ``create_mcp_server``，
  不要复制这段启动序列——复制出来的第二份迟早会漏掉某个步骤。

注意事项：
- 本模块在**导入期**不做任何 I/O：不读配置、不建连接、不预导入重模块。``main`` 保证只有
  配置合法时才会 import 本模块，因此这里的顶层 import 只允许是轻量模块。
- 进程内 **stdout 禁止任何 print / 日志 / 进度条**；调试一律 ``print(..., file=sys.stderr)``。
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import sys

from mcp.server import stdio as mcp_stdio

from src.mcp_server.protocol_handler import create_mcp_server
from src.observability.logger import get_logger

# 服务标识：会出现在 initialize 响应里，客户端据此显示连接的是哪个 Server。
SERVER_NAME = "modular-rag-mcp-server"
SERVER_VERSION = "0.1.0"

# 日志格式与 src/observability/logger.py 保持一致，避免"同一条日志两副面孔"。
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"

# 需要在主线程预导入的模块清单：全部是"首次 import 慢 + 会在工具调用路径上被用到"的模块。
# chromadb 排第一：它是最重的（pydantic + onnxruntime + Rust 绑定），也是死锁的主要来源。
# 工厂类模块（src.libs.*）在导入时会注册各 provider（见规格 8.8），因此必须一并预热：
# 否则第一次查询在工作线程里触发注册，等于把"慢 import"搬到了最危险的位置。
_HEAVY_MODULE_NAMES: tuple[str, ...] = (
    "chromadb",
    "chromadb.config",
    "src.core.query_engine.query_processor",
    "src.core.query_engine.dense_retriever",
    "src.core.query_engine.sparse_retriever",
    "src.core.query_engine.fusion",
    "src.core.query_engine.hybrid_search",
    "src.core.query_engine.reranker",
    "src.core.response.response_builder",
    "src.core.response.citation_generator",
    "src.core.response.multimodal_assembler",
    "src.ingestion.storage.bm25_indexer",
    "src.libs.vector_store",
    "src.libs.embedding",
    "src.libs.reranker",
)


def _redirect_all_loggers_to_stderr() -> None:
    """把 root logger 的控制台输出全部改道 stderr（可重复调用，幂等）。

    Args:
        无。它直接操作 ``logging.getLogger()``（root）。

    Returns:
        None。

    Raises:
        无。handler 操作不会失败；即使某个第三方 handler 的 ``close()`` 抛异常也不影响
        后续启动（本函数不主动 close，见下）。

    Note:
        **为什么必须做**：stdio 传输的 stdout 是 JSON-RPC 专线，一条杂散的 ``print`` 或
        一个指向 stdout 的 StreamHandler 就会把报文流切开，客户端解析到半截 JSON 后直接
        判定连接损坏——而且这种故障通常表现为"客户端说连上了但没有工具"，极难反查。
        子 logger 默认 ``propagate=True``，因此只要清干净 root，全项目的日志都会落到 stderr。

        **为什么遍历 root.handlers[:]**：``removeHandler`` 会原地修改列表，直接遍历
        原列表会跳过元素，漏掉某个仍指向 stdout 的 handler。

        **为什么保留 FileHandler**：它只写文件，不碰 stdout；而 ``FileHandler`` 是
        ``StreamHandler`` 的子类，所以判断顺序必须先看 StreamHandler 再排除 FileHandler。

        **为什么不 close 被摘掉的 handler**：那些 handler 可能仍被调用方（pytest、客户端
        启动器）持有，关掉它们的 stream 会连带把别人的日志打崩；让 GC 处理更安全。

        **为什么天然幂等**：每次调用先把"非文件的 StreamHandler"全部摘掉再挂一个新的，
        重复调用不会出现两个 stderr handler 导致日志重复两遍。
    """
    root = logging.getLogger()

    # Step 1: 遍历快照，摘掉所有会写控制台的 handler（保留写文件的）。
    for handler in root.handlers[:]:
        # FileHandler 是 StreamHandler 的子类，必须先排除它，否则会把日志文件也摘掉。
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.FileHandler
        ):
            root.removeHandler(handler)

    # Step 2: 挂唯一的 stderr handler。级别不设（NOTSET）——由 root.level 统一控制。
    stderr_handler = logging.StreamHandler(stream=sys.stderr)
    stderr_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    root.addHandler(stderr_handler)

    # Step 3: 尽力让 stderr 用 UTF-8：Windows 控制台默认 GBK，中文日志会退化成转义乱码。
    # 某些环境（被 pytest / IDE 捕获）的 stderr 不是 TextIOWrapper，没有 reconfigure，忽略即可。
    reconfigure = getattr(sys.stderr, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (ValueError, OSError):  # pragma: no cover - 流已被替换/关闭时的防御
            pass


def _preload_heavy_imports() -> None:
    """在**主线程**、协议循环开始前预导入全部重型模块（ImportError 静默）。

    Args:
        无。模块名清单来自模块级常量 ``_HEAVY_MODULE_NAMES``。

    Returns:
        None。成功的模块会留在 ``sys.modules`` 里；失败的只记 debug 日志。

    Raises:
        无。``ImportError`` 被吞掉是有意设计：可选依赖缺失应让对应工具在调用时报错，
        而不是让整个 Server 起不来（客户端至少还能拿到 ``tools/list``）。

    Note:
        **这段注释解释的是全项目最隐蔽的一个坑（导入锁死锁），改动前务必读完。**

        1. MCP Python SDK 的 stdio 传输用 anyio 把 stdin 读取放到后台任务里跑：
           ``stdio_server()`` 会为 stdin 建 ``AsyncFile`` 并持续 ``readline``，主线程则在
           ``server.run()`` 里等待消息——也就是说协议循环期间进程里至少两个线程在活动。

        2. CPython 的 import 机制有**全局导入锁**：首次 import chromadb 要执行数百个模块、
           初始化 C 扩展（onnxruntime / Rust 绑定）、可能还要读取本地缓存文件，耗时从
           几百毫秒到数秒。在此期间任何其它线程的 import 都必须在同一把锁上排队。

        3. 死锁形态：线程 A 正在 import（持有导入锁，需要 GIL 继续推进），线程 B 正卡在
           stdin 的阻塞读取上；B 的 IO 完成要回到 Python 层就必须拿 GIL，而 A 拿着导入锁
           在等某个需要 B 让出 GIL 才能完成的操作（某些 C 扩展的初始化会等待工作线程）。
           两个线程互相等待，进程完全静默、CPU 占用接近 0、**不抛任何异常**：客户端只看到
           ``initialize`` 超时。这个症状几乎无法从客户端日志反推，是本项目最贵的坑。

        4. 触发点就在我们的工具 handler 里：``asyncio.to_thread(fn)`` 会把阻塞 I/O 丢到
           工作线程。如果第一次查询时 chromadb 还没被 import 过，那次 import 就发生在
           **工作线程**里，正好踩中上面的形态。

        5. 所以在协议循环开始前，让主线程把这些模块一次性 import 干净。之后任何线程再
           import 它们都只是 ``sys.modules`` 命中，立即返回，完全不参与锁竞争。

        6. 用 ``importlib.import_module`` 而不是模块顶层的 ``import chromadb``：这样
           失败是可控的（可捕获、可静默），也不要求本文件的导入者必须装齐所有依赖。
    """
    # Step 1: 逐个模块尝试导入；每个模块独立 try，一个失败不影响其它模块预热。
    for module_name in _HEAVY_MODULE_NAMES:
        try:
            importlib.import_module(module_name)
        except ImportError:
            # 可选依赖 / 并行开发期尚未落地的模块：不阻止启动，留给工具调用时报错。
            # 只打 debug（不是 warning）：极简部署里缺 chromadb 是预期情况，不该刷屏。
            logging.getLogger("modular-rag.mcp.server").debug(
                "Preload skipped (import failed): %s", module_name
            )


async def run_stdio_server_async() -> int:
    """启动 stdio MCP Server 并阻塞在协议循环上，直到客户端关闭 stdin。

    Args:
        无。服务名/版本来自模块级常量；工具由 ``create_mcp_server`` 注册。

    Returns:
        ``0``：协议循环正常结束（客户端发送 EOF / 主动关闭）。

    Raises:
        无。协议循环内部的异常由 MCP SDK 记录并结束循环；启动期配置错误已在 ``main``
        拦截。若标准流不可用（例如被其它代码替换成非文件对象），SDK 会抛异常，
        该异常向上冒泡给 ``main`` 的调用者——这属于编程错误，应看到完整堆栈。

    Note:
        顺序不可调整：日志改道必须在任何可能产生日志的代码之前；预导入必须在协议循环
        （也就是 anyio 后台读线程起来）之前。这两条是 10.2 节的核心约束。
    """
    # Step 1: 先把日志赶去 stderr——这是后面所有代码安全使用 stdout 的前提。
    _redirect_all_loggers_to_stderr()

    # Step 1b: 网络策略——MCP 客户端可在 env 里设置 MODULAR_RAG_DISABLE_PROXY=1，
    # 让本进程（且仅本进程）绕过系统/终端代理；对其它进程零影响。
    from src.core.network import disable_proxy_for_process

    disable_proxy_for_process()

    # Step 2: 主线程预导入重模块，规避任何io线程与导入锁的竞争（见函数上方长注释）。
    _preload_heavy_imports()

    # Step 3: 以配置里的级别配置日志（get_logger 会设置 root level，其它模块共用）。
    # 注意：规格 10.2 写的是 ``get_logger("INFO")``，但 6.4 定的签名是
    # ``get_logger(name="modular-rag", log_level=None)``——第一个位置参数是 **logger 名**。
    # 若照字面传，会得到一个名叫 "INFO" 的 logger 且 root 仍是 WARNING（INFO 日志全部丢失）。
    # 这里按签名语义传 name + log_level，达到规格想要的"root 级别设为 INFO"效果。
    logger = get_logger("modular-rag.mcp", "INFO")

    # Step 4: 装配服务器（注册三个工具）。装配错误在此刻暴露，早于协议握手。
    server = create_mcp_server(SERVER_NAME, SERVER_VERSION)

    # Step 5: 进入协议循环。stdio_server 把 stdin/stdout 包装成 anyio 流，
    # server.run 内部会发送 initialize 响应并持续处理请求，直到流关闭（EOF）。
    async with mcp_stdio.stdio_server() as (read_stream, write_stream):
        logger.info("MCP server '%s' v%s started (stdio)", SERVER_NAME, SERVER_VERSION)
        await server.run(read_stream, write_stream, server.create_initialization_options())

    # Step 6: 循环退出说明客户端已关闭输入——这是正常生命周期终点，返回 0。
    logger.info("MCP server stopped (stdin closed)")
    return 0


def run_stdio_server() -> int:
    """``run_stdio_server_async`` 的同步封装（供 ``main`` 委托）。

    Args:
        无。

    Returns:
        进程退出码，透传异步实现的返回值（0 = 正常结束）。

    Raises:
        无。``asyncio.run`` 只会重新抛出协程内部未捕获的异常，而那些已在异步实现里处理。

    Note:
        用 ``asyncio.run`` 而不是复用已有事件循环：MCP Server 是独立进程，
        进程内不存在"已有循环"的场景；新建循环也保证关闭时彻底回收 anyio 的后台任务。
    """
    # 唯一职责：建一次事件循环跑完整个生命周期，然后把退出码交回 main。
    return asyncio.run(run_stdio_server_async())
