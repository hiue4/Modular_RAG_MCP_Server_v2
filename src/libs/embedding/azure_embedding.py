"""Azure OpenAI Embedding 实现（openai SDK 的 AzureOpenAI 客户端）。

为什么存在这个模块
------------------
企业内 Azure 部署的 embedding 使用 **deployment 名** 而不是模型名寻址，鉴权与端点也走
Azure 自己的规则（``azure_endpoint`` + ``api_version`` + ``api-key``）。它与"OpenAI 兼容网关"
是两条不同的解析链，混用会得到 404（找不到 deployment）或 401（Key 不匹配），
因此单列一个 Provider，而不是给 OpenAIEmbedding 加分支。

它在流水线中的位置
-----------------
    DenseEncoder.encode(chunks) ──AzureEmbedding.embed(texts)──> List[List[float]]
    DenseRetriever.retrieve(query) ──embed([query])──> 查询向量

设计原则：
- **deployment 即模型**：``model=`` 参数传 deployment 名（规格 8.2）；payload 里没有别的模型标识。
- **维度判定要宽松**：deployment 名常带环境前后缀（``my-...-3-large-prod``），
  因此用"最长优先子串匹配"而不是精确相等，避免维度判断失效。
- **SDK 延迟导入**：与 OpenAIEmbedding 一致，导入模块不依赖 openai 已安装。
- **Key 双环境变量**：先 ``AZURE_OPENAI_API_KEY``，再 ``OPENAI_API_KEY``（规格 8.2 明确允许）。

注意事项：
- ``api_version`` 默认 ``2024-02-01``，**与 LLM 侧的 2024-02-15-preview 不同**：
  两个服务的版本节奏不一样，不要"统一"。
- ``dimensions`` 仅在 deployment 名**包含** ``text-embedding-3`` 时附加；ada-002 传了会 400。
- ``get_dimension()`` 以 deployment 名匹配为准，匹配不到才回退配置维度；这是为了避免
  "配置写错但 deployment 名能认出来"时给出错误维度。
"""

from __future__ import annotations

import os
from typing import Any

from src.core.settings import Settings
from src.libs.embedding.base_embedding import KNOWN_MODEL_DIMENSIONS, BaseEmbedding

# Azure embedding 的 API 版本默认值（与 LLM 侧的 2024-02-15-preview 不同，规格 8.2）。
DEFAULT_API_VERSION = "2024-02-01"

# deployment 名包含该片段时才附加 dimensions 参数。
DIMENSIONS_MARKER = "text-embedding-3"


class AzureEmbedding(BaseEmbedding):
    """基于 openai SDK ``AzureOpenAI`` 的 embedding 实现。

    职责：
        按 deployment 名把文本列表编码成向量，并保证数量与顺序和入参一致。

    设计原则：
        - **配置解析显式化**：Key / endpoint / deployment / api_version 各一条解析方法或注释，
          回退顺序与规格表格逐行对应。
        - **失败统一**：SDK 异常、响应结构异常、数量不匹配都包成 ``RuntimeError``。
        - **维度判定可解释**：最长优先子串匹配 + 配置兜底，两种来源都写清楚优先级。

    Attributes:
        api_key: 密钥（显式 → embedding.api_key → AZURE_OPENAI_API_KEY → OPENAI_API_KEY）。
        azure_endpoint: 资源端点（显式 → embedding.azure_endpoint → AZURE_OPENAI_ENDPOINT）。
        base_url: 与 ``azure_endpoint`` 同值的别名，便于按统一属性名读取端点。
        deployment_name: 部署名（决定 model 参数与维度判定）。
        api_version: API 版本（默认 2024-02-01）。
        dimensions: 配置的向量维度（作为维度判定的兜底）。
        model: 同 deployment_name，便于上层统一读 ``model``。
        timeout: SDK 请求超时（秒）。

    Example:
        >>> embedding = AzureEmbedding(api_key="k", base_url="https://demo.openai.azure.com",
        ...                            deployment_name="my-text-embedding-3-large-prod")
        >>> embedding.get_dimension()
        3072

    Note:
        构造期缺 Key / endpoint / deployment 均抛 ``ValueError``（工厂包成 RuntimeError）。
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
        """初始化 Azure embedding 客户端配置（不 import SDK、不发请求）。

        Args:
            settings: 可选 Settings；None 时全部依赖显式参数与环境变量。
            api_key: 显式密钥，优先级最高。
            base_url: 显式 Azure 资源端点（本类的 base_url 与 azure_endpoint 等价）。
            model: 显式 deployment 名兜底来源之一（层级低于 deployment_name）。
            dimensions: 显式维度；None 时取 ``settings.embedding.dimensions``。
            **kwargs: 支持 ``deployment_name`` / ``api_version`` / ``timeout``。

        Returns:
            None。

        Raises:
            ValueError: Key / endpoint / deployment 任一解析不到时。

        Note:
            deployment 解析链：kwargs 的 deployment_name → embedding.deployment_name →
            显式 model → embedding.model。Azure 用户常把 deployment 起成与模型同名。
        """
        super().__init__(settings=settings, **kwargs)

        # Step 1: 取出 embedding 段配置（可能为 None）。
        embedding_settings = settings.embedding if settings is not None else None

        # Step 2: API Key：显式 → yaml → AZURE_OPENAI_API_KEY → OPENAI_API_KEY。
        self.api_key: str = self._resolve_api_key(api_key, embedding_settings)

        # Step 3: 资源端点：显式 base_url → yaml 的 azure_endpoint → 环境变量。
        self.azure_endpoint: str = self._resolve_endpoint(base_url, embedding_settings)

        # Step 3b: base_url 与 azure_endpoint 同值——统一构造签名收 base_url，统一属性名读 base_url，
        #          这样上层不需要为 Azure 记一个特殊字段名。
        self.base_url: str = self.azure_endpoint

        # Step 4: deployment：kwargs → yaml 的 deployment_name → 显式 model → yaml 的 model。
        deployment = (
            kwargs.get("deployment_name")
            or (
                embedding_settings.deployment_name
                if embedding_settings is not None
                else None
            )
            or model
            or (embedding_settings.model if embedding_settings is not None else None)
        )
        if not deployment or not str(deployment).strip():
            raise ValueError(
                "Azure embedding deployment name not found. Set 'embedding.deployment_name' "
                "(or 'embedding.model') in config/settings.yaml, or pass "
                "deployment_name=/model=... ."
            )
        self.deployment_name: str = str(deployment).strip()
        self.model: str = self.deployment_name

        # Step 5: API 版本：显式 kwargs → yaml → 默认 2024-02-01。
        self.api_version: str = str(
            kwargs.get("api_version")
            or (
                embedding_settings.api_version
                if embedding_settings is not None
                else None
            )
            or DEFAULT_API_VERSION
        )

        # Step 6: 维度：显式 → yaml；主要用于 get_dimension 的兜底。
        self.dimensions: int | None = (
            dimensions
            if dimensions is not None
            else (embedding_settings.dimensions if embedding_settings is not None else None)
        )

        # Step 7: 超时（秒）。
        self.timeout: float = float(kwargs.get("timeout") or 60.0)

        # Step 8: client 延迟构造并缓存。
        self._client: Any | None = None

    def _resolve_api_key(self, explicit: str | None, embedding_settings: Any) -> str:
        """按规格 8.2 的四级链解析 Azure embedding API Key。

        Args:
            explicit: 构造函数传入的密钥。
            embedding_settings: ``EmbeddingSettings`` 或 None。

        Returns:
            非空密钥字符串。

        Raises:
            ValueError: 四级都为空时。

        Note:
            允许回退到通用 ``OPENAI_API_KEY``：部分团队只维护一个 Azure 主 Key，
            把它放在通用变量里（规格 8.2 记录了这一行为）。
        """
        # Step 1: 显式参数。
        if explicit and str(explicit).strip():
            return str(explicit).strip()

        # Step 2: yaml 的 embedding.api_key（空串视为未配置）。
        if (
            embedding_settings is not None
            and getattr(embedding_settings, "api_key", None)
            and str(embedding_settings.api_key).strip()
        ):
            return str(embedding_settings.api_key).strip()

        # Step 3: 环境变量 AZURE_OPENAI_API_KEY。
        env_key = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
        if env_key:
            return env_key

        # Step 4: 环境变量 OPENAI_API_KEY（通用兜底）。
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if openai_key:
            return openai_key

        # Step 5: 全部缺失 → 带修复指引。
        raise ValueError(
            "Azure embedding API key not found. Pass api_key=..., set "
            "'embedding.api_key' in config/settings.yaml, or export "
            "AZURE_OPENAI_API_KEY / OPENAI_API_KEY (e.g. in .env)."
        )

    def _resolve_endpoint(self, explicit: str | None, embedding_settings: Any) -> str:
        """按"显式 → yaml → 环境变量"解析 Azure 资源端点。

        Args:
            explicit: 构造函数传入的 base_url（作为端点）。
            embedding_settings: ``EmbeddingSettings`` 或 None。

        Returns:
            不带尾部斜杠的端点。

        Raises:
            ValueError: 三级都为空时。

        Note:
            与 Vision 侧不同，embedding 的端点**不**回退 ``settings.llm.azure_endpoint``：
            embeddings 资源常与 chat 资源分开部署（配额与区域限制不同）。
        """
        # Step 1: 显式参数。
        if explicit and str(explicit).strip():
            return str(explicit).strip().rstrip("/")

        # Step 2: yaml 的 embedding.azure_endpoint。
        endpoint = (
            getattr(embedding_settings, "azure_endpoint", None)
            if embedding_settings is not None
            else None
        )
        if endpoint and str(endpoint).strip():
            return str(endpoint).strip().rstrip("/")

        # Step 3: 环境变量 AZURE_OPENAI_ENDPOINT。
        env_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()
        if env_endpoint:
            return env_endpoint.rstrip("/")

        # Step 4: 缺失 → 端点缺失无法构造客户端。
        raise ValueError(
            "Azure embedding endpoint not found. Pass base_url=..., set "
            "'embedding.azure_endpoint' in config/settings.yaml, or export "
            "AZURE_OPENAI_ENDPOINT (e.g. in .env)."
        )

    def _get_client(self) -> Any:
        """延迟构造并缓存 ``AzureOpenAI`` 客户端。

        Args:
            无。

        Returns:
            ``openai.AzureOpenAI`` 实例。

        Raises:
            RuntimeError: openai SDK 未安装时，错误信息给出安装命令。

        Note:
            Azure 客户端的三个必填项在这里一次性传入：api_key / azure_endpoint / api_version；
            少了 api_version 时 SDK 会在构造处直接报错，因此默认值很关键。
        """
        # Step 1: 已构造过就复用。
        if self._client is not None:
            return self._client

        # Step 2: 延迟导入 openai。
        try:
            from openai import AzureOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The 'openai' package is required for AzureEmbedding. Install it with "
                "`uv pip install openai` (or `pip install openai`)."
            ) from exc

        # Step 3: 构造并缓存（AzureOpenAI 会自动拼 /openai/deployments/{model} 路径）。
        self._client = AzureOpenAI(
            api_key=self.api_key,
            azure_endpoint=self.azure_endpoint,
            api_version=self.api_version,
            timeout=self.timeout,
        )
        return self._client

    def _supports_dimensions(self) -> bool:
        """判断 deployment 是否属于支持 ``dimensions`` 参数的类型。

        Args:
            无。

        Returns:
            True 表示 deployment 名包含 ``text-embedding-3``。

        Raises:
            无。

        Note:
            用"包含"而不是"以…开头"：Azure 的 deployment 名几乎总是带环境前缀/后缀
            （规格 8.2 的例子 ``my-...-3-large-prod``），前缀判断会全部漏判。
        """
        # Step 1: 大小写不敏感的子串判断。
        return DIMENSIONS_MARKER in self.deployment_name.lower()

    def embed(
        self, texts: list[str], trace: Any = None, **kwargs: Any
    ) -> list[list[float]]:
        """调用 Azure deployment 把文本列表编码成向量。

        Args:
            texts: 非空文本列表。
            trace: 可选 ``TraceContext``；仅保留接口（埋点由调用方做）。
            **kwargs: 预留扩展项，当前实现忽略。

        Returns:
            与 ``texts`` 等长、同序的向量列表。

        Raises:
            ValueError: ``texts`` 不合法时。
            RuntimeError: SDK 未安装、请求失败、响应结构异常、返回数量不一致时。

        Note:
            ``model=`` 传的是 **deployment 名**，不是模型名——Azure 用它在 URL 里路由。
        """
        # Step 1: 前置校验。
        self.validate_texts(texts)

        # Step 2: 构造请求参数；dimensions 仅在 deployment 名包含 text-embedding-3 时附加。
        client = self._get_client()
        request_kwargs: dict[str, Any] = {
            "input": list(texts),
            "model": self.deployment_name,
        }
        if self._supports_dimensions() and self.dimensions is not None:
            request_kwargs["dimensions"] = int(self.dimensions)

        # Step 3: 发起请求并统一包装失败。
        try:
            response = client.embeddings.create(**request_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Azure embedding request failed (deployment={self.deployment_name}): {exc}"
            ) from exc

        # Step 3b: 记录真实 embedding token 用量（费用对账用）。
        usage = getattr(response, "usage", None)
        if usage is not None:
            from src.observability.usage import record_usage

            record_usage(
                "embedding",
                self.deployment_name,
                {"prompt_tokens": getattr(usage, "prompt_tokens", 0)},
            )

        # Step 4: 按 index 排序取向量（SDK 不保证顺序与输入一致）。
        try:
            ordered = sorted(response.data, key=lambda item: getattr(item, "index", 0))
            vectors = [[float(value) for value in item.embedding] for item in ordered]
        except (AttributeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "Unexpected response format from Azure embeddings API"
            ) from exc

        # Step 5: 长度不变量校验。
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Azure embedding returned {len(vectors)} vectors for "
                f"{len(texts)} texts; expected the same count and order."
            )

        return vectors

    def get_dimension(self) -> int | None:
        """按 deployment 名推断向量维度（最长优先子串匹配）。

        Args:
            无。

        Returns:
            维度 int；deployment 名不认识时回退配置的 ``dimensions``，仍无则 None。

        Raises:
            无。

        Note:
            规格 8.2：deployment 名最长优先子串匹配——``my-text-embedding-3-large-prod``
            应命中 3072（而不是被 ``text-embedding-3-small`` 之类的短名抢先命中）。
            实现方式是按模型名长度**降序**遍历，长名优先。
        """
        # Step 1: deployment 名归一化成小写，避免大小写差异导致漏判。
        lowered = self.deployment_name.lower()

        # Step 2: 按名称长度降序遍历，保证"长名优先"（如 3-large 先于更短的候选）。
        for model_name, dimension in sorted(
            KNOWN_MODEL_DIMENSIONS.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if model_name in lowered:
                return dimension

        # Step 3: 名字不认识时回退配置维度（它来自 settings，通常由用户按真实模型填写）。
        if self.dimensions is not None:
            return int(self.dimensions)

        # Step 4: 两条路都没有 → 未知维度。
        return None
