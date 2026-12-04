"""核心查询引擎包：查询解析、双路召回、RRF 融合与精排的统一出口。

为什么存在这个模块
------------------
查询链路由六个职责单一的模块组成（processor / dense / sparse / fusion / hybrid /
reranker）。调用方（MCP 工具、CLI、评估器）不应该逐个 import 内部文件，否则一旦调整
文件布局就会波及全仓库；这里提供稳定的公共 API，并保证 ``from src.core.query_engine
import HybridSearch`` 这种导入方式始终可用。

它在流水线中的位置
------------------
    QueryProcessor → HybridSearch(DenseRetriever ∥ SparseRetriever → RRFFusion)
        → CoreReranker → ResponseBuilder

设计原则：
- **只导出公共符号**：内部辅助函数（``_snapshot_results`` 等）不进入 ``__all__``，
  但仍可从具体模块 import（CoreReranker 即复用该函数）；
- **导入顺序稳定**：先 processor，再两路检索器，再 fusion/hybrid，最后 reranker，
  避免循环 import 时的半初始化模块；
- **零副作用**：本包导入不读配置、不建连接、不加载模型——重依赖全部延迟到工厂调用时。

注意事项：
- ``create_hybrid_search`` 在缺省参数时会真正创建 Embedding/VectorStore，可能触碰网络
  或磁盘；只要显式注入依赖，导入本包本身是纯内存操作。
- ``CoreReranker`` 对 ``NoneReranker`` 采用函数内 import（见 reranker.py 说明），因此
  本包在 ``src.libs.reranker`` 尚未安装的中间态下也能正常导入。
"""

from __future__ import annotations

from src.core.query_engine.dense_retriever import (
    DenseRetriever,
    create_dense_retriever,
)
from src.core.query_engine.fusion import DEFAULT_K, RRFFusion, rrf_score
from src.core.query_engine.hybrid_search import (
    HybridSearch,
    HybridSearchConfig,
    HybridSearchResult,
    create_hybrid_search,
)
from src.core.query_engine.query_processor import (
    CHINESE_STOPWORDS,
    DEFAULT_STOPWORDS,
    ENGLISH_STOPWORDS,
    FILTER_PATTERN,
    QueryProcessor,
    QueryProcessorConfig,
    create_query_processor,
)
from src.core.query_engine.reranker import (
    CoreReranker,
    RerankConfig,
    RerankError,
    RerankResult,
    create_core_reranker,
)
from src.core.query_engine.sparse_retriever import (
    SparseRetriever,
    create_sparse_retriever,
)

__all__ = [
    # 查询预处理
    "QueryProcessor",
    "QueryProcessorConfig",
    "create_query_processor",
    "DEFAULT_STOPWORDS",
    "CHINESE_STOPWORDS",
    "ENGLISH_STOPWORDS",
    "FILTER_PATTERN",
    # 两路召回
    "DenseRetriever",
    "create_dense_retriever",
    "SparseRetriever",
    "create_sparse_retriever",
    # 融合
    "RRFFusion",
    "rrf_score",
    "DEFAULT_K",
    # 编排
    "HybridSearch",
    "HybridSearchConfig",
    "HybridSearchResult",
    "create_hybrid_search",
    # 精排
    "CoreReranker",
    "RerankConfig",
    "RerankResult",
    "RerankError",
    "create_core_reranker",
]
