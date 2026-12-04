"""Ingestion 摄取层：六阶段流水线与文档生命周期管理。

为什么存在这个包
----------------
离线摄取是整条 RAG 链路的数据源头：解析 → 切分 → 清洗/增强/打标 → 双路编码 →
四存储落库。本包把这条链路拆成可独立测试的子包（chunking / transform / embedding /
storage），并在 ``pipeline`` 里完成唯一一次"按顺序把它们串起来"的编排；
``document_manager`` 则面向 Dashboard 提供跨四存储的查询与删除。

设计原则：
- **子包自治**：每个子包只依赖 core 与 libs，不反向依赖 pipeline，便于单测。
- **薄导出层**：本文件只 re-export 主要入口，不做实例化、不读配置、不建目录。
- **失败可重试**：摄取失败不写 success 记录；删除失败逐步报告，不留下"删一半"的静默状态。

注意事项：
- 导入本包会间接导入所有子组件（含 Chroma、MarkItDown 等较重依赖）；
  只需要 BM25 索引工具的场景请直接 ``from src.ingestion.storage import BM25Indexer``。
- 本包不创建 TraceContext / TraceCollector：trace 的创建与落盘由调用方（CLI/Dashboard）
  负责，流水线只负责往传入的 trace 里写阶段。
"""

from __future__ import annotations

from src.ingestion.document_manager import (
    CollectionStats,
    DeleteResult,
    DocumentDetail,
    DocumentInfo,
    DocumentManager,
)
from src.ingestion.pipeline import IngestionPipeline, PipelineResult, run_pipeline

__all__ = [
    "CollectionStats",
    "DeleteResult",
    "DocumentDetail",
    "DocumentInfo",
    "DocumentManager",
    "IngestionPipeline",
    "PipelineResult",
    "run_pipeline",
]
