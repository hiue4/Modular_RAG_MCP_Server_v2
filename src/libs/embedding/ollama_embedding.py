"""Ollama Embedding 实现（httpx 直连本地服务，逐条串行编码）。

为什么存在这个模块
------------------
"本地优先"要求没有云端 Key 的机器也能跑完整链路，其中包括稠密检索。Ollama 的
``/api/embeddings`` 是**旧版单条接口**：一次只接受一个 ``prompt``，没有批量字段，
因此本实现必须显式逐条串行请求——这不是性能疏忽，而是接口本身的能力边界（规格 8.2）。

它在流水线中的位置
-----------------
    DenseEncoder.encode(chunks) ──OllamaEmbedding.embed(texts)──> 逐条 POST ──> 向量列表
    DenseRetriever.retrieve(query) ──embed([query])──> 查询向量

设计原则：
- **整批原子性**：中途任何一条失败就立即抛错、不返回部分结果。返回半批向量会让
  DenseEncoder 的长度校验失败，错误位置离根因更远；不如在这里就中断。
- **维度直给**：Ollama 的响应只返回向量本身、不含维度元信息，因此 ``get_dimension``
  直接返回配置的 ``dimensions``（默认 768，对应 nomic-embed-text）。
- **超时放宽**：本地 CPU 推理慢，沿用 120s（与 OllamaLLM 一致）。
- **无鉴权**：本机回环访问，不需要 Key。

注意事项：
- 端点固定为 ``{base_url}/api/embeddings``，payload 是 ``{"model", "prompt"}``（单条）。
- ``ConnectError`` 的错误信息里写明"确认 ollama serve 在跑 + 模型已 pull"，
  本地部署最常见的两个故障都指向这里。
"""

from __future__ import annotations

import os
from typing import Any

from src.core.settings import Settings
from src.libs.embedding.base_embedding import BaseEmbedding
from src.libs.llm.base_llm import parse_error_response

# 默认本地端点。
DEFAULT_BASE_URL = "http://localhost:11434"

# 兜底模型名与维度：nomic-embed-text 是 Ollama 上最常用的 768 维 embedding 模型。
DEFAULT_MODEL = "nomic-embed-text"
DEFAULT_DIMENSIONS = 768

# 本地推理放宽到 120s（与 OllamaLLM 一致）：CPU 编码长文本时首字节延迟很高。
DEFAULT_TIMEOUT = 120.0


class OllamaEmbedding(BaseEmbedding):
    """基于 httpx 的 Ollama ``/api/embeddings`` 实现（逐条串行）。

    职责：
        把文本列表逐条编码成向量，保证返回数量与输入一致或整批失败。

    设计原则：
        - **串行而不是并发**：本地服务通常单进程推理，并发请求只会互相排队并放大超时；
          串行还能保证失败时"已完成到第几条"这一信息是确定的。
        - **失败整批终止**：不吞异常、不返回部分结果（见模块 docstring）。
        - **维度来自配置**：接口不回维度，配置是唯一可信来源。

    Attributes:
        base_url: 本地端点（显式 → OLLAMA_BASE_URL → 默认）。
        model: 模型名（显式 → embedding.model → 默认）。
        dimensions: 向量维度（显式 → embedding.dimensions → 768）。
        timeout: 单条请求超时（秒）。

    Example:
        >>> embedding = OllamaEmbedding(base_url="http://localhost:11434",
        ...                             model="bge-m3", dimensions=1024)  # 不发请求
        >>> embedding.get_dimension()
        1024

    Note:
        本实现没有 API Key：无密钥环境也能构造，因此工厂在纯本地环境下可用。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化 Ollama embedding 配置（不发起任何网络请求）。

        Args:
            settings: 可选 Settings；None 时全部依赖显式参数与环境变量。
            api_key: 忽略。保留参数只为与其它 Provider 的构造签名统一。
            base_url: 显式端点；None 时取 ``OLLAMA_BASE_URL``，再退到本地默认。
            model: 显式模型名；None 时取 ``settings.embedding.model``，再退到默认。
            dimensions: 显式维度；None 时取 ``settings.embedding.dimensions``，再退到 768。
            **kwargs: 支持 ``timeout``。

        Returns:
            None。

        Raises:
            无。Ollama 无鉴权，因此不会因配置缺失构造失败。

        Note:
            ``api_key`` 被刻意忽略：配置里残留的 Key 不应该让本地链路报错，
            但也不应让人误以为它生效了，故在 docstring 中写明。
        """
        super().__init__(settings=settings, **kwargs)

        # Step 1: 取出 embedding 段配置（可能为 None）。
        embedding_settings = settings.embedding if settings is not None else None

        # Step 2: 端点：显式 → 环境变量 OLLAMA_BASE_URL → 本机默认。
        self.base_url: str = self._resolve_base_url(base_url)

        # Step 3: 模型名：显式 → yaml → 默认。
        self.model: str = (
            model
            or (embedding_settings.model if embedding_settings is not None else None)
            or DEFAULT_MODEL
        )

        # Step 4: 维度：显式 → yaml → 768（接口不返回维度，只能靠配置）。
        self.dimensions: int = int(
            dimensions
            if dimensions is not None
            else (
                embedding_settings.dimensions
                if embedding_settings is not None
                else DEFAULT_DIMENSIONS
            )
        )

        # Step 5: 超时（本地推理 120s）。
        self.timeout: float = float(kwargs.get("timeout") or DEFAULT_TIMEOUT)

    def _resolve_base_url(self, explicit: str | None) -> str:
        """解析 Ollama 端点（显式 → ``OLLAMA_BASE_URL`` → 本地默认）。

        Args:
            explicit: 构造函数传入的端点。

        Returns:
            不带尾部斜杠的端点。

        Raises:
            无。总有本地默认兜底。

        Note:
            不读 ``settings.embedding.base_url``：该字段是给云端网关用的，
            误用会把本地请求发到远端（且通常是 OpenAI 协议端点，必然 404）。
        """
        # Step 1: 显式参数。
        if explicit and str(explicit).strip():
            return str(explicit).strip().rstrip("/")

        # Step 2: 环境变量。
        env_base_url = os.environ.get("OLLAMA_BASE_URL", "").strip()
        if env_base_url:
            return env_base_url.rstrip("/")

        # Step 3: 本机默认端口。
        return DEFAULT_BASE_URL

    def embed(
        self, texts: list[str], trace: Any = None, **kwargs: Any
    ) -> list[list[float]]:
        """逐条调用 ``/api/embeddings`` 编码文本列表。

        Args:
            texts: 非空文本列表。
            trace: 可选 ``TraceContext``；仅保留接口（埋点由调用方做）。
            **kwargs: 预留扩展项，当前实现忽略。

        Returns:
            与 ``texts`` 等长、同序的向量列表。

        Raises:
            ValueError: ``texts`` 不合法时。
            RuntimeError: httpx 缺失、连接失败、HTTP 非 2xx、响应缺少 ``embedding`` 时。

        Note:
            中途失败立即抛出：调用方拿不到"部分成功"的结果，因此不会误以为整批完成。
        """
        # Step 1: 前置校验。
        self.validate_texts(texts)

        # Step 2: 延迟导入 httpx——导入本模块不拉起网络栈。
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError(
                "The 'httpx' package is required for OllamaEmbedding. Install it with "
                "`uv pip install httpx` (or `pip install httpx`)."
            ) from exc

        # Step 3: 端点固定为单条接口；错误信息里带上模型名便于确认是否 pull 过。
        url = f"{self.base_url}/api/embeddings"
        vectors: list[list[float]] = []

        # Step 4: 逐条串行请求（接口本身不支持批量，规格 8.2）。
        with httpx.Client(timeout=self.timeout) as client:
            for index, text in enumerate(texts):
                payload = {"model": self.model, "prompt": text}
                try:
                    response = client.post(url, json=payload)
                except httpx.ConnectError as exc:
                    raise RuntimeError(
                        f"Cannot connect to Ollama at {self.base_url} while embedding "
                        f"text[{index}]. 请确认 `ollama serve` 正在运行（默认端口 11434），"
                        f"且模型 {self.model!r} 已通过 `ollama pull {self.model}` 拉取。"
                        f" 原始错误：{exc}"
                    ) from exc
                except httpx.RequestError as exc:
                    raise RuntimeError(
                        f"Ollama embedding request failed at text[{index}]: {exc}"
                    ) from exc

                # Step 5: 非 2xx → 用统一四级规则解析错误体，再终止整批。
                if response.status_code >= 400:
                    raise RuntimeError(
                        f"Ollama embeddings API returned HTTP {response.status_code} "
                        f"for text[{index}]: {parse_error_response(response)}"
                    )

                # Step 6: 解析 ``embedding`` 字段；结构不符立即失败（不跳过该条）。
                try:
                    payload_data = response.json()
                    embedding = payload_data["embedding"]
                except (ValueError, KeyError, TypeError) as exc:
                    raise RuntimeError(
                        "Unexpected response format from Ollama embeddings API: "
                        f"missing 'embedding' for text[{index}]"
                    ) from exc

                # Step 7: 必须是非空列表，否则 Chroma 会在写入时报出更晦涩的错误。
                if not isinstance(embedding, list) or not embedding:
                    raise RuntimeError(
                        "Unexpected response format from Ollama embeddings API: "
                        f"'embedding' for text[{index}] is not a non-empty list"
                    )

                # Step 8: 统一转 float（JSON 反序列化可能给出 int）。
                vectors.append([float(value) for value in embedding])

        # Step 9: 走到这里说明每条都成功，长度天然等于入参（整批语义）。
        return vectors

    def get_dimension(self) -> int:
        """返回配置的向量维度。

        Args:
            无。

        Returns:
            维度 int（默认 768）。

        Raises:
            无。

        Note:
            规格 8.2：Ollama 接口不返回维度信息，因此直接返回配置值；
            这也是 ``embedding.dimensions`` 在配置里必填的原因之一。
        """
        # Step 1: 配置值即事实——不要把"第一次 embed 的向量长度"当成权威来源（可能还没 embed 过）。
        return self.dimensions
