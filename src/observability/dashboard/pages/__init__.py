"""Dashboard 页面集合：六个只读 Streamlit 页面。

为什么存在这个模块
------------------
每个页面是一个独立的 ``render()`` 入口，由 ``app.py`` 通过 ``st.Page`` 注册。页面只做
"取数 → 排版 → 空数据提示"，不包含存储生命周期管理（那属于 services 层）。

它在流水线中的位置
------------------
    app.py (st.navigation) ──> pages/<page>.py::render() ──> services/*

设计原则：
- 每个页面模块可独立 import（不触发任何存储/网络 I/O），便于测试与静态检查。
- 页面内每段重逻辑都包 try/except，异常降级为 ``st.error`` / ``st.warning``。
- 页面函数统一命名为 ``render()``，方便入口用函数内 import 保持轻量。

注意事项：
- 页面模块顶层 ``import streamlit`` 是安全的；真正的渲染只在 Streamlit 运行时发生。
- 所有相对路径都要经 ``resolve_path``，不要直接拼 ``Path.cwd()``。
"""
