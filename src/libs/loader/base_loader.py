"""Loader 抽象基类：定义"任意源文件 → Document"的统一契约。

为什么存在这个模块
------------------
摄取流水线的第二阶段（load）要把 PDF / Markdown / TXT 等异构源文件转换成全项目共用的
``src.core.types.Document``。如果每个调用点各自解析，metadata 字段名、异常语义、路径
规范都会分叉：上层的 IngestionPipeline 就无法用同一套逻辑判断"这个文件该跳过、该重试，
还是该记 failed 后继续下一个"。

它在流水线中的位置
------------------
    FileIntegrity(去重) ──> **Loader(本模块)** ──> DocumentChunker ──> Transform ...

设计原则：
- **单一职责**：本模块只定义契约与路径校验，不做任何具体格式的解析。
- **fail fast**：所有实现必须在解析前调用 ``_validate_file``，让路径错误在进入昂贵
  解析（PDF 转换、图片提取）之前暴露，避免白跑几十秒才发现文件不存在。
- **CWD 无关**：相对路径一律经 :func:`src.core.settings.resolve_path` 解析到仓库根，
  保证从任意工作目录启动（CLI / Streamlit / MCP client）都指向同一份文件。

注意事项：
- ``Document.metadata`` 必须含 ``source_path``（``Document.__post_init__`` 会强制校验），
  所以任何子类初始化 metadata 时都不能漏掉该键。
- 不要在基类里缓存文件内容或解析器实例：Loader 以单文件为粒度被反复调用，缓存只会让
  内存无谓增长，并让"同一实例处理不同文件"产生隐蔽的状态污染。
- 异常类型是跨模块契约（规格 8.3.1）：``FileNotFoundError`` / ``ValueError`` /
  ``RuntimeError`` 分别对应"文件不存在"、"不是常规文件或格式不支持"、"解析致命失败"。
  上层 IngestionPipeline 依赖该语义决定是否写 failed 记录后继续。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.core.settings import resolve_path
from src.core.types import Document


class BaseLoader(ABC):
    """所有 Loader 实现的抽象基类。

    职责：把一份源文件解析为规范化 Markdown 的 :class:`Document`，并统一路径校验与
    异常语义。

    设计原则：
    - **契约先行**：子类只实现 ``load``，路径存在性/常规文件判断由基类共享，避免
      每个实现各写一遍、语义逐渐漂移。
    - **无状态**：基类不持有任何属性，子类可自由决定是否需要构造函数参数。

    Attributes:
        无。基类不保存任何状态；具体配置（是否抽图、图片目录等）由实现类的构造函数
        持有。

    Example:
        >>> class TextLoader(BaseLoader):
        ...     def load(self, file_path):
        ...         path = self._validate_file(file_path)
        ...         text = path.read_text(encoding="utf-8")
        ...         return Document(
        ...             id="doc_demo",
        ...             text=text,
        ...             metadata={"source_path": str(path), "doc_type": "txt"},
        ...         )
        >>> loader = TextLoader()
        >>> loader.load("README.md").metadata["doc_type"]
        'txt'

    Note:
        子类实现 ``load`` 时，返回的 ``Document.metadata`` 至少要含 ``source_path``；
        推荐再带 ``doc_type``，方便下游按类型分支（例如 PDF 才有的 ``images``）。
    """

    @abstractmethod
    def load(self, file_path: str | Path) -> Document:
        """解析源文件并返回统一的 Document。

        Args:
            file_path: 源文件路径。相对路径按仓库根解析，与进程 CWD 无关。

        Returns:
            :class:`Document`：``metadata`` 至少含 ``source_path``，通常还含
            ``doc_type``；PDF 实现还会带 ``doc_hash`` / ``title`` / ``images``。

        Raises:
            FileNotFoundError: 文件路径不存在时。
            ValueError: 路径存在但不是常规文件，或文件格式不受该实现支持时。
            RuntimeError: 解析过程中出现致命错误（如 PDF 结构损坏、转换库崩溃）时。
        """
        # 抽象方法不提供实现：子类必须覆盖，这里仅作为类型与文档锚点。
        raise NotImplementedError

    @staticmethod
    def _validate_file(file_path: str | Path) -> Path:
        """校验文件路径并返回解析后的绝对路径。

        Args:
            file_path: 待校验的源文件路径；相对路径经 :func:`resolve_path` 解析。

        Returns:
            规范化后的绝对路径 ``Path``（已消解 ``..`` 与符号链接）。

        Raises:
            FileNotFoundError: 解析后的路径不存在时。
            ValueError: 路径存在但不是常规文件（目录、设备文件等）时。

        Note:
            这里只做"存在 + 是文件"两项检查，不检查可读性/扩展名：可读性交给真正的
            打开操作（错误更精确），扩展名由各实现按格式自行校验。
        """
        # Step 1: 相对路径一律锚定仓库根，避免 CWD 不同导致"找不到文件"的假故障。
        path = resolve_path(file_path)

        # Step 2: 不存在 → FileNotFoundError；先判存在再判 is_file，才能给出准确语义。
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        # Step 3: 目录/设备文件不是合法输入 → ValueError，与"格式不支持"归为同类调用方错误。
        if not path.is_file():
            raise ValueError(f"Path is not a regular file: {path}")

        return path
