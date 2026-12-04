"""核心层：配置、数据契约、分词器、查询引擎、响应组装与 trace。

本层是全项目的"公共底座"，只依赖标准库与少量轻量第三方库（yaml / jieba / mcp），
绝不 import chromadb、streamlit 等重依赖——这样单元测试可以只加载本层。

模块划分：

- ``settings``：yaml → frozen dataclass，fail-fast 校验，``resolve_path`` 锚定仓库根。
- ``types``：Document / Chunk / ChunkRecord / ProcessedQuery / RetrievalResult 数据总线。
- ``text_tokenizer``：BM25 索引侧与查询侧共享的分词器（一致性根基）。
- ``query_engine``：QueryProcessor → 双路召回 → RRF 融合 → CoreReranker 编排。
- ``response``：引用生成、Markdown 组装、图片 base64 装配。
- ``trace``：TraceContext 与 JSONL 落盘器。
"""
