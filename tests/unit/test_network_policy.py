"""进程级代理策略（src/core/network.py）的单元测试。

覆盖点：

- 未设 ``MODULAR_RAG_DISABLE_PROXY`` 时**完全不动**环境变量（默认行为不变）。
- 设了开关时只摘掉代理变量，其它环境变量（如 API Key）保持原样。
- 幂等：重复调用返回同一批被摘变量，不会误删后续新增的变量。
- ``proxy_policy_summary`` 给出可写日志的一句话。

设计原则：
- 用 ``monkeypatch`` 隔离 os.environ；用 monkeypatch 重置模块级状态，
  避免测试之间互相污染（``_applied`` 是进程级缓存）。
"""

from __future__ import annotations

import pytest

from src.core import network


def _reset_policy(monkeypatch) -> None:
    """把模块内的"已应用"状态复位，模拟全新进程。

    Args:
        monkeypatch: pytest fixture。

    Returns:
        None。

    Raises:
        无。

    Note:
        ``_applied`` / ``_removed`` 是模块级缓存；不重置的话第二个用例会直接
        拿到上一个用例的结果，断言就失去意义。
    """
    monkeypatch.setattr(network, "_applied", False, raising=False)
    monkeypatch.setattr(network, "_removed", [], raising=False)


def test_disabled_by_default_keeps_env(monkeypatch) -> None:
    """开关未设时，代理变量必须原样保留。"""
    _reset_policy(monkeypatch)
    monkeypatch.delenv(network.DISABLE_PROXY_ENV, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:65532")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:65532")

    removed = network.disable_proxy_for_process()

    assert removed == []
    assert network.is_proxy_disabled() is False
    assert "HTTPS_PROXY" in network.os.environ


def test_enabled_removes_proxy_vars_only(monkeypatch) -> None:
    """开关打开时只摘代理变量，API Key 等无关变量不动。

    Note:
        Windows 的环境变量名**大小写不敏感**：``HTTPS_PROXY`` 与 ``https_proxy``
        是同一个变量，因此这里只断言大写形式，避免平台差异导致假失败。
    """
    _reset_policy(monkeypatch)
    monkeypatch.setenv(network.DISABLE_PROXY_ENV, "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:65532")
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:7890")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-keep-me")

    removed = network.disable_proxy_for_process()

    assert set(removed) == {"HTTPS_PROXY", "ALL_PROXY"}
    for name in ("HTTPS_PROXY", "ALL_PROXY"):
        assert name not in network.os.environ
    # 无关变量必须保留。
    assert network.os.environ["DEEPSEEK_API_KEY"] == "sk-keep-me"
    # NO_PROXY 双保险写入 *。
    assert network.os.environ["NO_PROXY"] == "*"


def test_is_idempotent(monkeypatch) -> None:
    """重复调用返回同一批结果，且不会在第二次误删新变量。"""
    _reset_policy(monkeypatch)
    monkeypatch.setenv(network.DISABLE_PROXY_ENV, "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:65532")

    first = network.disable_proxy_for_process()
    # 模拟之后又被别处塞了一个代理变量：幂等语义下不再处理它。
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:65532")
    second = network.disable_proxy_for_process()

    assert first == second == ["HTTPS_PROXY"]
    assert network.os.environ["HTTP_PROXY"] == "http://127.0.0.1:65532"


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
def test_truthy_switch_values(monkeypatch, value: str) -> None:
    """常见真值写法都识别为开启。"""
    monkeypatch.setenv(network.DISABLE_PROXY_ENV, value)

    assert network.is_proxy_disabled() is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off", ""])
def test_falsy_switch_values(monkeypatch, value: str) -> None:
    """假值/空值不开启。"""
    monkeypatch.setenv(network.DISABLE_PROXY_ENV, value)

    assert network.is_proxy_disabled() is False


def test_summary_text(monkeypatch) -> None:
    """摘要文案要能写进日志，且不包含密钥等敏感信息。"""
    _reset_policy(monkeypatch)
    monkeypatch.delenv(network.DISABLE_PROXY_ENV, raising=False)
    assert "unchanged" in network.proxy_policy_summary()

    monkeypatch.setenv(network.DISABLE_PROXY_ENV, "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:65532")
    network.disable_proxy_for_process()
    summary = network.proxy_policy_summary()

    assert "proxy disabled" in summary
    assert "HTTPS_PROXY" in summary
