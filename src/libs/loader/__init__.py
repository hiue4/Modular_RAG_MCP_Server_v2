"""Loader 包入口：导出文件读取抽象、PDF 实现与文件完整性检查器。

为什么存在这个包
----------------
摄取链路的第一、二阶段（integrity → load）都在这里落地：

    FileIntegrityChecker ──> 跳过已成功文件
    BaseLoader ──PdfLoader──> Document（Markdown + 图片占位符）

其它模块只应 ``from src.libs.loader import PdfLoader, SQLiteIntegrityChecker``，
不应深入子模块导入——这样将来新增 Loader / 换存储实现时，调用方无需改动。

设计原则：
- **稳定导出面**：``__all__`` 显式列出公共 API，避免 ``import *`` 把内部模块泄漏出去。
- **导入轻量**：PDF 解析的第三方依赖已在 ``pdf_loader`` 模块内做可用性探测，因此
  导入本包不会因为缺少 MarkItDown / PyMuPDF 而失败（构造 PdfLoader 时才会）。

注意事项：
- ``src.libs.__init__`` 由其它模块维护，这里不修改它；包内导入使用绝对路径，
  避免依赖导入顺序。
- 本包不做任何 I/O：所有目录创建、数据库建表都发生在实例构造或方法调用时。
"""

from __future__ import annotations

from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.file_integrity import FileIntegrityChecker, SQLiteIntegrityChecker
from src.libs.loader.pdf_loader import PdfLoader

__all__ = [
    "BaseLoader",
    "FileIntegrityChecker",
    "PdfLoader",
    "SQLiteIntegrityChecker",
]
