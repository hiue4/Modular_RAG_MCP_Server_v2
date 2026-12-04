"""可观测性与运营层：日志、Streamlit Dashboard、评估体系。

模块划分：

- ``logger``：stderr 日志、JSONFormatter、trace 专用 logger、``write_trace`` 直写。
- ``dashboard``：六页面 Streamlit 面板（app + pages + services），只读 traces/Chroma/SQLite。
- ``evaluation``：EvalRunner、Ragas/Composite 评估器与 ragas 导入兼容 shim。

设计原则：
- 本层可以依赖 ``core`` 与重第三方库（streamlit / ragas），但反向依赖禁止。
- Dashboard 页面必须容忍"数据还不存在"（空 trace、空 collection），只提示不崩。
"""
