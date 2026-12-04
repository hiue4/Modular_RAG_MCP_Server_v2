"""集成测试共享夹具：临时目录环境、假 Embedding、路径重定向、测试 PDF 生成。

为什么需要它
------------
集成测试要跑**真实的 Chroma / BM25 / SQLite / PDF 解析**，但必须满足两个硬约束：

1. **不能污染仓库**：``data/`` 与 ``logs/`` 是运行时目录，测试若直接写进去，会与开发者
   本地数据、Dashboard 视图、其它测试互相干扰。因此统一把 settings 里的路径与
   ingestion 层通过 ``resolve_path`` 拼出的路径重定向到 ``tmp_path``。
2. **不能联网**：Embedding / LLM / Vision 全部替换成确定性假实现；本模块只负责提供这些
   假件，不改变被测代码。

设计原则：
- 所有假件都**继承真实抽象基类**，因此仍然走基类的参数校验，测的是真实契约而不是裸 mock。
- 所有路径都由调用方传入的 ``tmp_path`` 派生，函数本身不持有全局状态。
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

from src.core.settings import Settings, load_settings, resolve_path
from src.core.types import Metadata
from src.ingestion.pipeline import IngestionPipeline  # noqa: F401 - 供类型/文档引用
from src.libs.embedding.base_embedding import BaseEmbedding


class FakeEmbedding(BaseEmbedding):
    """确定性假 Embedding：文本哈希 → 固定维度单位向量。

    设计原则：
    - **确定性**：同一文本永远得到同一向量，因此"摄取时写的向量"与"查询时算的向量"
      一致，DenseRetriever 的相似度才有意义。
    - **维度可控**：默认 16 维，够小够快，又能触发真实的 Chroma 维度校验。

    Example:
        >>> emb = FakeEmbedding(dimension=4)
        >>> len(emb.embed(["hello"])[0])
        4
    """

    def __init__(self, dimension: int = 16) -> None:
        """初始化假 Embedding。

        Args:
            dimension: 输出向量维度，必须为正。

        Raises:
            ValueError: dimension <= 0 时。

        Note:
            不调用 ``super().__init__()`` 的 settings 参数——基类允许无参构造
            （规格 2.4 的"settings 可为 None"）。
        """
        super().__init__(settings=None)
        if dimension <= 0:
            raise ValueError("FakeEmbedding dimension must be positive")
        self._dimension = dimension

    def embed(self, texts: list[str], trace: object = None, **kwargs: object) -> list[list[float]]:
        """把文本映射为确定性单位向量。

        Args:
            texts: 待编码文本列表（基类契约：非空、每项非空白）。
            trace: 可选 TraceContext，假实现忽略。
            **kwargs: 其它参数，忽略。

        Returns:
            与输入等长的向量列表，每项长度 = ``dimension``。

        Raises:
            ValueError: ``texts`` 为空或含空白项时（由基类 ``validate_texts`` 抛出）。

        Note:
            用 sha256 生成字节再映射到 [-1, 1]，最后 L2 归一化，保证点积落在 [-1, 1]，
            与 cosine 度量兼容。
        """
        # Step 1: 复用基类校验，保证假件与真实现的行为一致。
        self.validate_texts(texts)

        vectors: list[list[float]] = []
        for text in texts:
            # Step 2: sha256 提供稳定且分布均匀的字节序列。
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            # Step 3: 截断/重复填充到目标维度，再线性映射到 [-1, 1]。
            raw = [(digest[i % len(digest)] / 127.5) - 1.0 for i in range(self._dimension)]
            # Step 4: L2 归一化，避免零向量导致 cosine 距离无定义。
            norm = sum(value * value for value in raw) ** 0.5 or 1.0
            vectors.append([value / norm for value in raw])
        return vectors

    def get_dimension(self) -> int:
        """返回固定维度。

        Returns:
            ``dimension`` 构造参数。

        Raises:
            无。
        """
        return self._dimension


class FakeEmbeddingFactory:
    """冒充 ``EmbeddingFactory``：``create()`` 返回同一个 FakeEmbedding 实例。

    Example:
        >>> FakeEmbeddingFactory.create(None).get_dimension() > 0
        True
    """

    _INSTANCE: FakeEmbedding | None = None

    @classmethod
    def create(cls, settings: object = None, **kwargs: object) -> FakeEmbedding:
        """返回共享的假 Embedding 实例。

        Args:
            settings: 忽略。
            **kwargs: 忽略。

        Returns:
            进程内单例 FakeEmbedding。

        Raises:
            无。

        Note:
            共享实例保证"摄取侧"与"查询侧"用完全相同的向量函数——这是集成测试能用
            假 Embedding 代替真模型的前提。
        """
        if cls._INSTANCE is None:
            cls._INSTANCE = FakeEmbedding()
        return cls._INSTANCE


def make_integration_settings(tmp_path: Path, collection: str = "itest") -> Settings:
    """在真实配置基础上，把全部可写路径与外部依赖改成测试友好的形态。

    Args:
        tmp_path: pytest 临时目录；所有数据/日志路径都落在这里。
        collection: 目标 collection 名（只用于文档说明，路径本身由调用方拼）。

    Returns:
        新的 ``Settings``（frozen，用 ``dataclasses.replace`` 生成）。

    Raises:
        无。若真实配置缺 ``ingestion`` 段，本函数会显式补一段默认值。

    Note:
        - ``chunk_size`` 故意设得很小（60），让一篇短文也能切出多个块，
          这样才能测到批处理与多块排序。
        - LLM 润色/元数据增强全部关掉：集成测试不允许网络。
        - ``vision_llm.enabled=False``：图片打标走 no-op，但图片提取/存储仍然被覆盖。
    """
    base = load_settings()
    ingestion = base.ingestion or replace_ingestion_defaults()

    # Step 1: 摄取参数——小块 + 关闭 LLM，保证秒级完成且不联网。
    ingestion = replace(
        ingestion,
        chunk_size=60,
        chunk_overlap=10,
        batch_size=2,
        chunk_refiner={"use_llm": False},
        metadata_enricher={"use_llm": False},
    )

    # Step 2: 向量库落临时目录，避免与真实 data/db/chroma 混淆。
    vector_store = replace(
        base.vector_store,
        persist_directory=str(tmp_path / "chroma"),
        collection_name=collection,
    )

    # Step 3: 关闭重排/评估（它们需要模型或 ground truth，不属于本组测试目标）。
    rerank = replace(base.rerank, enabled=False, provider="none")
    evaluation = replace(base.evaluation, enabled=False)

    # Step 4: trace 写临时文件，断言时直接读。
    observability = replace(
        base.observability,
        trace_file=str(tmp_path / "traces.jsonl"),
    )

    # Step 5: Vision 关掉；若原配置没有 vision 段，就保持 None。
    vision = replace(base.vision_llm, enabled=False) if base.vision_llm is not None else None

    return replace(
        base,
        ingestion=ingestion,
        vector_store=vector_store,
        rerank=rerank,
        evaluation=evaluation,
        observability=observability,
        vision_llm=vision,
    )


def replace_ingestion_defaults():
    """构造一份最小 IngestionSettings（仅在真实配置缺该段时兜底）。

    Returns:
        带默认 chunk_size/batch_size 的 IngestionSettings。

    Raises:
        无。

    Note:
        延迟 import 到函数内，避免本 helper 模块在收集期就拖入 settings 子类。
    """
    from src.core.settings import IngestionSettings

    return IngestionSettings(
        chunk_size=60,
        chunk_overlap=10,
        splitter="recursive",
        batch_size=2,
    )


def redirect_pipeline_paths(monkeypatch, tmp_path: Path) -> None:
    """把 ingestion 层通过 ``resolve_path`` 拼出的 data/ 与 logs/ 路径改到 tmp_path。

    Args:
        monkeypatch: pytest 的 monkeypatch fixture。
        tmp_path: 目标临时根目录。

    Returns:
        None。

    Raises:
        无。

    Note:
        - 只重定向 ``data/``、``logs/`` 前缀；``config/prompts`` 等只读路径仍指向仓库，
          这样 Transform 若真的去读 prompt 也能读到真实文件。
        - pipeline 模块是 ``from ... import resolve_path``，所以必须 patch
          ``src.ingestion.pipeline.resolve_path`` 这个名字，而不是 settings 模块里的那个。
    """
    import src.ingestion.pipeline as pipeline_module

    original = pipeline_module.resolve_path

    def _fake_resolve(relative: str | Path) -> Path:
        """把 data/logs 相对路径重定向到临时目录，其余交给真实 resolve_path。"""
        candidate = Path(str(relative))
        if candidate.is_absolute():
            return candidate
        normalized = str(relative).replace("\\", "/")
        if normalized.startswith("data/") or normalized.startswith("logs/"):
            return (tmp_path / normalized).resolve()
        return original(relative)

    monkeypatch.setattr(pipeline_module, "resolve_path", _fake_resolve)


def build_test_pdf(target: Path, title: str = "RAG Integration Test") -> Path:
    """用 pymupdf 生成一份"文字 + 一张图片"的测试 PDF。

    Args:
        target: 输出文件路径（父目录需已存在）。
        title: 文档标题，会写进正文第一行。

    Returns:
        生成的 PDF 路径（与 target 相同，便于链式调用）。

    Raises:
        ImportError: 环境未安装 pymupdf 时。
        OSError: 文件不可写时。

    Note:
        图片用内嵌 PNG 字节写入，确保 PdfLoader 的 ``_extract_and_process_images``
        真的能提取到东西（否则图片链路永远测不到）。
    """
    import io

    import pymupdf
    from PIL import Image

    # Step 1: 用 PIL 现场生成一张最小合法 PNG（避免硬编码字节串出错/依赖外部资源）。
    buffer = io.BytesIO()
    Image.new("RGB", (40, 40), color=(200, 30, 30)).save(buffer, format="PNG")
    png_bytes = buffer.getvalue()

    document = pymupdf.open()
    page = document.new_page()
    # Step 2: 正文写两段，保证切分器能切出多个 chunk。
    page.insert_text((72, 72), title, fontsize=16)
    page.insert_text(
        (72, 110),
        "Retrieval augmented generation combines a retriever with a generator.",
        fontsize=10,
    )
    page.insert_text(
        (72, 130),
        "BM25 is a sparse lexical ranking function used in hybrid search.",
        fontsize=10,
    )
    # Step 3: 插入图片，触发 loader 的图片提取分支。
    page.insert_image(pymupdf.Rect(72, 160, 172, 260), stream=png_bytes)

    document.save(str(target))
    document.close()
    return target


def build_settings_without_llm(tmp_path: Path, collection: str = "itest") -> Settings:
    """``make_integration_settings`` 的别名，语义更直白（集成测试一律不联网）。

    Args:
        tmp_path: 临时目录。
        collection: collection 名。

    Returns:
        Settings。

    Raises:
        无。
    """
    return make_integration_settings(tmp_path, collection)


def plain_metadata(source_path: str) -> Metadata:
    """构造最小合法 metadata（带 source_path）。

    Args:
        source_path: 源文件路径字符串。

    Returns:
        ``{"source_path": source_path}``。

    Raises:
        无。
    """
    return {"source_path": source_path}


# 供测试直接 import 的真实路径解析（保留仓库根语义）。
REPO_ROOT = resolve_path(".").resolve()
