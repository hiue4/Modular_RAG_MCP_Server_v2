"""E2E：以子进程拉起真实 stdio MCP Server，走完整 JSON-RPC 握手。

为什么这样写
------------
MCP 的 stdio 传输是"协议 + 进程 + 管道"三件事的组合体，最容易出问题的地方恰恰不在
业务逻辑，而在：

1. **stdout 纯净性**——任何一条 print 或默认 StreamHandler 都会让客户端握手失败；
2. **启动顺序**——重依赖（chromadb）必须在 anyio 读 stdin 的线程启动前导入，否则死锁；
3. **失败不崩进程**——业务工具报错必须变成 ``isError=true`` 的 CallToolResult，
   而不是把进程带走。

因此这里不用 SDK 的 ``ClientSession``（它会把 anyio 事件循环也拉进来），而是**直接用
子进程管道发原始 JSON-RPC 行**：既能断言字节级的 stdout 纯净性，也能在 Windows 上稳定
跑（不依赖 select）。

设计原则：
- 只依赖标准库 + 真实 ``main.py``，不 mock 任何协议层。
- 每个断言都对应规格第 10 节的一条契约；耗时断言不引入（CI 机器差异大）。
- 进程一定在 try/finally 里收掉，避免 pytest 结束后留下孤儿进程占端口/句柄。

注意事项：
- 测试会真实导入 chromadb 并可能创建 ``data/db/chroma/``（gitignore 已忽略），
  但不会写入任何密钥，也不需要网络。
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.e2e

# 仓库根：tests/e2e/test_mcp_client.py → parents[2]。
REPO_ROOT = Path(__file__).resolve().parents[2]

# 单次响应等待上限：冷启动要 import chromadb + 构建 BM25 分词器，给足 120 秒。
_RESPONSE_TIMEOUT_S = 120.0


class StdioMCPClient:
    """极简的 stdio MCP 客户端（只支持本测试需要的 4 个报文）。

    Attributes:
        process: 子进程句柄。
        stdout_lines: 从 stdout 读到的全部原始行（用于断言纯净性）。
        stderr_text: 子进程 stderr 内容（进程结束后读取）。

    Example:
        >>> client = StdioMCPClient()  # doctest: +SKIP
        >>> client.initialize()  # doctest: +SKIP
        >>> client.list_tools()["result"]["tools"]  # doctest: +SKIP
    """

    def __init__(self) -> None:
        """启动 ``python main.py`` 子进程并挂上读线程。

        Raises:
            AssertionError: 进程无法启动时（说明入口本身坏了）。

        Note:
            stderr 写到临时文件而不是 PIPE：服务端日志量不小，PIPE 不读会填满并死锁。
        """
        # stderr 落临时文件：既避免管道背压死锁，也能在事后断言"日志确实走了 stderr"。
        self._stderr_file = (REPO_ROOT / "logs" / "_e2e_mcp_stderr.log")
        self._stderr_file.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_handle = self._stderr_file.open("w+", encoding="utf-8")

        self.process = subprocess.Popen(
            [sys.executable, str(REPO_ROOT / "main.py")],
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_handle,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert self.process.stdout is not None

        # stdout 读线程：把每行塞进队列，主线程按 id 匹配响应（可能先收到通知）。
        self._lines: queue.Queue[str | None] = queue.Queue()
        self.stdout_lines: list[str] = []
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()

        self._next_id = 1
        self._stderr_text = ""

    def _read_stdout(self) -> None:
        """读线程主体：逐行读取 stdout，EOF 时投递 None 作为哨兵。

        Returns:
            None。

        Raises:
            无。读异常一律当作 EOF 处理（进程已退出）。
        """
        assert self.process.stdout is not None
        try:
            for line in self.process.stdout:
                self._lines.put(line)
        except (ValueError, OSError):  # pragma: no cover - 进程被杀时的竞态
            pass
        finally:
            self._lines.put(None)

    def send(self, payload: dict[str, Any]) -> None:
        """向子进程 stdin 写一行 JSON。

        Args:
            payload: 完整 JSON-RPC 报文。

        Raises:
            AssertionError: stdin 不可写（进程已退出）时。
        """
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """发送请求并等待同 id 的响应。

        Args:
            method: JSON-RPC 方法名（``initialize`` / ``tools/list`` / ``tools/call``）。
            params: 方法参数；None 表示不带 params。

        Returns:
            服务端响应的完整 dict（含 ``result`` 或 ``error``）。

        Raises:
            AssertionError: 超时未收到响应，或进程提前退出时。
        """
        request_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            payload["params"] = params
        self.send(payload)

        deadline = time.monotonic() + _RESPONSE_TIMEOUT_S
        while time.monotonic() < deadline:
            try:
                line = self._lines.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                raise AssertionError(
                    f"MCP server exited before answering {method}; "
                    f"stderr tail:\n{self.stderr_text[-2000:]}"
                )
            self.stdout_lines.append(line)
            stripped = line.strip()
            if not stripped:
                continue
            try:
                message = json.loads(stripped)
            except json.JSONDecodeError:
                # 非 JSON 出现在 stdout 就是严重违约；这里直接失败并给出原始行。
                raise AssertionError(f"non-JSON bytes on stdout: {stripped!r}")
            if message.get("id") == request_id:
                return message
            # 其它 id / 通知：保留在 stdout_lines 里，继续等自己的响应。
        raise AssertionError(f"timeout waiting for response to {method}")

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """发送通知（无 id、不等待响应）。

        Args:
            method: 通知方法名，如 ``notifications/initialized``。
            params: 可选参数。

        Raises:
            AssertionError: stdin 不可写时。
        """
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self.send(payload)

    def initialize(self) -> dict[str, Any]:
        """执行 MCP 握手（initialize + initialized 通知）。

        Returns:
            服务端 initialize 响应。

        Raises:
            AssertionError: 握手失败时。
        """
        response = self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest-e2e", "version": "1.0"},
            },
        )
        self.notify("notifications/initialized")
        return response

    def list_tools(self) -> dict[str, Any]:
        """调用 ``tools/list``。

        Returns:
            tools/list 响应。

        Raises:
            AssertionError: 超时/非 JSON 时。
        """
        return self.request("tools/list")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """调用 ``tools/call``。

        Args:
            name: 工具名。
            arguments: 工具参数。

        Returns:
            tools/call 响应。

        Raises:
            AssertionError: 超时/非 JSON 时。
        """
        return self.request("tools/call", {"name": name, "arguments": arguments})

    @property
    def stderr_text(self) -> str:
        """读取子进程 stderr 全文（会 flush 文件句柄）。

        Returns:
            stderr 文本；读取失败返回空串。
        """
        try:
            self._stderr_handle.flush()
            self._stderr_text = self._stderr_file.read_text(encoding="utf-8", errors="replace")
        except OSError:  # pragma: no cover
            return self._stderr_text
        return self._stderr_text

    def close(self) -> None:
        """关闭 stdin（触发 EOF 正常退出）、回收进程与临时文件。

        Returns:
            None。

        Raises:
            无。清理是尽力而为，不让后续断言被清理异常掩盖。
        """
        # Step 1: 关 stdin —— 服务端读到 EOF 会正常结束协议循环并退出。
        try:
            if self.process.stdin is not None:
                self.process.stdin.close()
        except OSError:  # pragma: no cover
            pass

        # Step 2: 等进程退出；超时则强杀，避免留下孤儿进程。
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:  # pragma: no cover - 只在服务端挂死时触发
            self.process.kill()
            self.process.wait(timeout=10)

        # Step 3: 关句柄、删临时 stderr 文件（logs/ 下不留测试产物）。
        try:
            self._stderr_handle.close()
        except OSError:  # pragma: no cover
            pass
        self._stderr_file.unlink(missing_ok=True)


@pytest.fixture()
def mcp_client():
    """提供一个已完成握手、退出时自动回收的 MCP 子进程客户端。

    Yields:
        StdioMCPClient 实例。

    Raises:
        无（启动失败由用例内的断言暴露）。

    Note:
        fixture 退出时无论用例是否失败都会 close()，保证不残留进程。
    """
    client = StdioMCPClient()
    try:
        yield client
    finally:
        client.close()


def test_handshake_and_tools_list(mcp_client: StdioMCPClient) -> None:
    """handshake 成功，且 tools/list 恰好暴露 3 个约定工具。"""
    init_response = mcp_client.initialize()

    assert "result" in init_response, init_response
    assert init_response["result"]["serverInfo"]["name"] == "modular-rag-mcp-server"

    tools_response = mcp_client.list_tools()
    tools = tools_response["result"]["tools"]
    names = {tool["name"] for tool in tools}

    assert names == {"query_knowledge_hub", "list_collections", "get_document_summary"}
    # 每个工具都必须有非空 description 与 object 型 inputSchema（客户端据此渲染参数表单）。
    for tool in tools:
        assert tool["description"]
        assert tool["inputSchema"]["type"] == "object"


def test_call_list_collections_never_crashes(mcp_client: StdioMCPClient) -> None:
    """无数据环境下 list_collections 必须返回文本而不是把进程带走。"""
    mcp_client.initialize()

    response = mcp_client.call_tool("list_collections", {"include_stats": False})

    result = response["result"]
    assert result["content"], "CallToolResult.content 不能为空"
    assert result["content"][0]["type"] == "text"
    assert isinstance(result["content"][0]["text"], str)


def test_unknown_tool_returns_error_result(mcp_client: StdioMCPClient) -> None:
    """未注册工具 → isError=true + 可读文本（协议层不崩）。"""
    mcp_client.initialize()

    response = mcp_client.call_tool("definitely_not_a_tool", {})

    result = response["result"]
    assert result.get("isError") is True
    assert "Unknown tool" in result["content"][0]["text"]


def test_server_survives_bad_query_and_keeps_answering(mcp_client: StdioMCPClient) -> None:
    """空 query 触发参数错误后，服务端仍能继续响应后续请求（不被异常带走）。"""
    mcp_client.initialize()

    bad = mcp_client.call_tool("query_knowledge_hub", {"query": "   "})
    assert bad["result"].get("isError") is True

    # 关键断言：进程还活着，第二次 tools/list 依然有响应。
    again = mcp_client.list_tools()
    assert len(again["result"]["tools"]) == 3


def test_stdout_is_json_only_and_logs_go_to_stderr(mcp_client: StdioMCPClient) -> None:
    """整轮交互结束后：stdout 每一行都是合法 JSON，stderr 有启动日志。"""
    mcp_client.initialize()
    mcp_client.list_tools()

    # Step 1: stdout 纯净性——任何一行都必须能 json.loads。
    for line in mcp_client.stdout_lines:
        json.loads(line)

    # Step 2: 日志确实走了 stderr（服务端启动与停止各有一条 INFO）。
    stderr = mcp_client.stderr_text
    assert "MCP server" in stderr
