"""Streamlit Dashboard 入口：注册六个页面并交给 st.navigation 渲染。

为什么存在这个模块
------------------
Streamlit 的多页应用需要唯一的"入口脚本"来声明页面清单与导航顺序。本模块刻意保持
极薄——每个页面只用一个 ``_page_*()`` 包装函数在**函数体内** import 对应页面模块的
``render``。这样做有两个直接收益：

1. **启动快**：``streamlit run app.py`` 时只加载入口与 Streamlit 本身；页面里的
   Chroma/SQLite/评估依赖要到用户真正点开该页才导入。
2. **隔离故障**：某个页面的可选依赖缺失（例如 ragas 未安装）不会阻止整个 Dashboard
   启动，只影响那一页。

它在流水线中的位置
------------------
    streamlit run app.py ──> st.navigation(pages).run() ──> pages/<page>.py::render()
                                                                   └──> services/*

设计原则：
- **函数内 import**：规格 11.1 的硬性要求，入口保持轻量。
- **顺序即信息**：Overview（默认页）→ Data Browser → Ingestion Manager → Ingestion
  Traces → Query Traces → Evaluation Panel，符合"先看全局、再操作、最后分析"的使用路径。
- **双执行模式**：既兼容 ``streamlit run app.py``（``__name__ == "__main__"``），也兼容
  被其它启动器以模块方式执行（``else: main()`` 兜底）。

注意事项：
- Streamlit 把**脚本所在目录**（而不是仓库根）插入 ``sys.path[0]``。因此本文件必须先
  把仓库根补进 ``sys.path``，页面里的 ``from src....`` 绝对导入才能成立。这是
  ``streamlit run src/observability/dashboard/app.py`` 能跑通的关键。
- 普通 ``import``（例如测试收集）也会触发 ``else: main()``；``main()`` 内部先检查
  Streamlit 运行时是否存在，不在运行时直接返回，避免裸跑脚本报错。
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# 仓库根：app.py 位于 <repo>/src/observability/dashboard/app.py，向上四级即仓库根。
# Streamlit 只会把脚本目录加入 sys.path，所以这里必须手动补根，否则 `import src.*` 失败。
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st  # noqa: E402  （必须在 sys.path 修正之后导入）


def _page_overview() -> None:
    """渲染 Overview 页面（函数内 import 保持入口轻量）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。页面内部自行捕获并展示异常。
    """
    # Step 1: 仅在该页被访问时导入页面模块。
    from src.observability.dashboard.pages.overview import render

    # Step 2: 交给页面自己的渲染函数。
    render()


def _page_data_browser() -> None:
    """渲染 Data Browser 页面（函数内 import）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。页面内部自行捕获并展示异常。
    """
    # Step 1: 惰性导入。
    from src.observability.dashboard.pages.data_browser import render

    # Step 2: 渲染。
    render()


def _page_ingestion_manager() -> None:
    """渲染 Ingestion Manager 页面（函数内 import）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。页面内部自行捕获并展示异常。
    """
    # Step 1: 惰性导入。
    from src.observability.dashboard.pages.ingestion_manager import render

    # Step 2: 渲染。
    render()


def _page_ingestion_traces() -> None:
    """渲染 Ingestion Traces 页面（函数内 import）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。页面内部自行捕获并展示异常。
    """
    # Step 1: 惰性导入。
    from src.observability.dashboard.pages.ingestion_traces import render

    # Step 2: 渲染。
    render()


def _page_query_traces() -> None:
    """渲染 Query Traces 页面（函数内 import）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。页面内部自行捕获并展示异常。
    """
    # Step 1: 惰性导入。
    from src.observability.dashboard.pages.query_traces import render

    # Step 2: 渲染。
    render()


def _page_evaluation_panel() -> None:
    """渲染 Evaluation Panel 页面（函数内 import）。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。页面内部自行捕获并展示异常。
    """
    # Step 1: 惰性导入。
    from src.observability.dashboard.pages.evaluation_panel import render

    # Step 2: 渲染。
    render()


def _build_pages() -> list[st.Page]:
    """构建六个页面对象（顺序与图标按规格 11.1）。

    Args:
        无。

    Returns:
        ``st.Page`` 列表，顺序：Overview → Data Browser → Ingestion Manager →
        Ingestion Traces → Query Traces → Evaluation Panel。

    Raises:
        无。``st.Page`` 构造只做参数校验，不执行页面。

    Note:
        ``url_path`` 使用短横线，保证浏览器地址栏可读且与导航标题解耦。
    """
    # Step 1: 逐个注册；Overview 标记 default=True，作为打开 Dashboard 的落地页。
    return [
        st.Page(
            _page_overview,
            title="Overview",
            icon="📊",
            url_path="overview",
            default=True,
        ),
        st.Page(
            _page_data_browser,
            title="Data Browser",
            icon="🔍",
            url_path="data-browser",
        ),
        st.Page(
            _page_ingestion_manager,
            title="Ingestion Manager",
            icon="📥",
            url_path="ingestion-manager",
        ),
        st.Page(
            _page_ingestion_traces,
            title="Ingestion Traces",
            icon="🔬",
            url_path="ingestion-traces",
        ),
        st.Page(
            _page_query_traces,
            title="Query Traces",
            icon="🔎",
            url_path="query-traces",
        ),
        st.Page(
            _page_evaluation_panel,
            title="Evaluation Panel",
            icon="📏",
            url_path="evaluation-panel",
        ),
    ]


def main() -> None:
    """配置页面并启动多页导航。

    Args:
        无。

    Returns:
        None。

    Raises:
        无。非 Streamlit 运行时环境（普通 import）下直接返回。

    Note:
        ``set_page_config`` 必须是脚本中第一个 Streamlit 调用，因此放在 main 的最前面。
    """
    # Step 1: 普通 import / 测试收集时没有 Streamlit 运行时，直接返回避免裸跑报错。
    if not st.runtime.exists():
        return

    # Step 1b: 网络策略——若启动环境设置了 MODULAR_RAG_DISABLE_PROXY=1，
    # 让 Dashboard 进程直连（只影响本进程，浏览器/其它应用照常走代理）。
    from src.core.network import disable_proxy_for_process

    disable_proxy_for_process()

    # Step 2: 全局页面配置（规格 11.1 的字面参数）。
    st.set_page_config(
        page_title="Modular RAG Dashboard",
        page_icon="📊",
        layout="wide",
    )

    # Step 3: 注册页面并交给 Streamlit 渲染当前选中页。
    st.navigation(_build_pages()).run()


# Streamlit 以脚本方式执行时 __name__ == "__main__"；部分启动器以模块方式执行时走 else 兜底。
if __name__ == "__main__":
    main()
else:  # pragma: no cover - 仅为兼容模块方式执行的兜底路径
    main()
