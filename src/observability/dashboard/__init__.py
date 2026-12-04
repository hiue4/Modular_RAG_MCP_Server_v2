"""Streamlit Dashboard 包：入口、只读服务与六个可视化页面。

为什么存在这个模块
------------------
项目验收 V7/V8/V9 要求"打开 Dashboard 就能看清系统状态"：配置了哪些组件、库里有多少
数据、摄取/查询链路每一步花了多久、评估结果如何。本包把这些只读视图集中在一起，
与业务代码完全解耦——Dashboard 只消费 ``logs/traces.jsonl``、ChromaDB、SQLite 与
Settings，不反向写入任何业务状态（Danger Zone 的显式重置除外）。

它在流水线中的位置
------------------
    MCP Server / CLI ──TraceCollector──> logs/traces.jsonl ──TraceService──┐
    ChromaDB / BM25 / ImageStorage / SQLite ──DataService─────────────────┤
    config/settings.yaml ──ConfigService──────────────────────────────────┴─> Streamlit 页面

设计原则：
- **只读优先**：页面默认不产生副作用；唯一的破坏性操作（Clear All Data）需要二次确认。
- **惰性加载**：重型存储（Chroma / SQLite）只在页面真正取数时才实例化，导入本包零成本。
- **空数据不崩**：任何文件缺失、集合为空、字段缺失都必须降级为提示信息而不是异常。
- **动态渲染**：页面读 trace 里的 ``method`` / ``provider`` 字段展示标签，换组件无需改码。

注意事项：
- 页面模块在导入时会 ``import streamlit``；只有真正的 Streamlit 运行时才应执行 ``render()``。
- 所有相对路径都必须经 :func:`src.core.settings.resolve_path` 解析，保证与 CWD 无关。
"""
