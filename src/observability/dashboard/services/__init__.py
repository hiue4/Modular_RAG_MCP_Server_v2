"""Dashboard 只读服务层：TraceService / ConfigService / DataService。

为什么存在这个模块
------------------
页面只负责渲染，数据获取与"容错"统一收敛到本层。这样做的价值在于：页面代码可以
保持"读一个方法、画一个控件"的直观形态，而 JSONL 解析、Chroma 枚举、四存储组装、
坏数据降级等容易出错的细节集中在三个可单测的服务里。

它在流水线中的位置
------------------
    pages/*.py ──> TraceService / ConfigService / DataService ──> 文件 / Chroma / SQLite / Settings

设计原则：
- **导入零成本**：本包不在导入期连接任何存储；Chroma、SQLite、DocumentManager 全部惰性创建。
- **只读**：除 ``DataService.reset_all()`` 与 ``delete_document()`` 外不写任何数据。
- **失败可预期**：读取类方法尽量返回空结构并记 debug 日志，让页面能降级成提示信息。

注意事项：
- 三个服务之间不互相依赖，避免出现"为了画一张卡片顺带打开数据库"的耦合。
- 重依赖（chromadb / 业务模块）一律在方法内部导入，保证 ``pytest --collect-only`` 或
  ``import src.observability.dashboard.services`` 在任何环境下都不会因可选依赖缺失而失败。
"""
