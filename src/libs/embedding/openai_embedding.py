"""OpenAI 兼容 Embedding 实现（openai SDK，支持自定义 base_url 网关与 Azure 兼容模式）。

为什么存在这个模块
------------------
项目默认用硅基流动等"OpenAI 兼容"网关跑 BGE-M3 这类中文强模型。这些网关的
``/embeddings`` 与官方协议一致，因此可以直接用 openai SDK，只需把 ``base_url`` 指向网关。
同一个类也覆盖 Azure 兼容场景（endpoint + deployment + ``api-version`` + ``api-key`` 头），
让"改 yaml 就换供应商"在 embedding 侧同样成立。

它在流水线中的位置
-----------------
    DenseEncoder.encode(chunks) ──embedding.embed(texts)──> List[List[float]]
    DenseRetriever.retrieve(query) ──embedding.embed([query])──> 查询向量

设计原则：
- **SDK 延迟导入**：``from openai import OpenAI`` 在 ``_get_client`` 内部执行；
  导入本模块不会拉起 SDK，也不会因为没装 openai 而让整个服务起不来（除非真的要用它）。
- **客户端复用**：client 在首次调用时构造并缓存；openai SDK 内部维护连接池，
  每次请求重建 client 会浪费握手并可能泄漏连接。
- **dimensions 条件附加**：只有 ``text-embedding-3`` 系模型支持 ``dimensions`` 参数；
  ada-002 传了会直接 400，因此必须按模型名判断（规格 8.2）。
- **维度来源双轨**：优先用配置的 ``dimensions``（必须与真实模型一致），没有配置才查表。

注意事项：
- 配置里的 ``embedding.model`` 可能带网关前缀（如 ``BAAI/bge-m3``），此时无法查表，
  ``get_dimension`` 只能依赖配置值——这正是 ``dimensions`` 在 settings 里是必填项的原因。
- ``dimensions`` 只在模型名以 ``text-embedding-3`` 开头时才附加；对 bge-m3 这类模型传它
  会被网关拒绝。
"""

from __future__ import annotations

import os
from typing import Any

from src.core.settings import Settings
from src.libs.embedding.base_embedding import KNOWN_MODEL_DIMENSIONS, BaseEmbedding

# 官方默认端点与模型兜底值。
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "text-embedding-3-small"

# Azure 兼容模式下缺失 api_version 时的默认值（与 AzureEmbedding 一致，均为 2024-02-01）。
DEFAULT_AZURE_API_VERSION = "2024-02-01"

# 唯一支持 dimensions 参数的模型族前缀（规格 8.2：ada-002 不支持）。
DIMENSIONS_MODEL_PREFIX = "text-embedding-3"


class OpenAIEmbedding(BaseEmbedding):
    """基于 openai SDK 的 embedding 实现（OpenAI 官方 / 兼容网关 / Azure 兼容）。

    职责：
        把文本列表编码成向量列表，并保证"返回数量 == 输入数量、顺序一致"。

    设计原则：
        - **构造期解析配置、运行期才建 client**：构造不 import openai，便于无依赖环境下
          先做配置校验；真正发请求时才检查 SDK 是否安装。
        - **错误语义统一**：SDK 异常、响应结构异常、数量不匹配都包成 ``RuntimeError``，
          上层（DenseEncoder）只需 ``except RuntimeError``。
        - **维度可解释**：``get_dimension`` 优先回配置值，其次查表，都没有返回 None，
          让"未知模型"变成调用方可决策的情况而不是静默错误。

    Attributes:
        api_key: 密钥（显式 → embedding.api_key → OPENAI_API_KEY）。
        base_url: 端点（显式 → Azure 兼容分支 → embedding.base_url → 官方默认）。
        model: 模型名（显式 → embedding.model → 默认）。
        dimensions: 向量维度（显式 → embedding.dimensions → None）。
        azure_endpoint: Azure 兼容模式下的资源端点；非 Azure 模式为 None。
        deployment_name: Azure 兼容模式下的部署名；非 Azure 模式为 None。
        api_version: Azure 兼容模式下的 API 版本。
        timeout: SDK 请求超时（秒）。

    Example:
        >>> embedding = OpenAIEmbedding(api_key="sk-test", model="text-embedding-3-small")
        >>> embedding.get_dimension()
        1536
        >>> OpenAIEmbedding(api_key="k", model="BAAI/bge-m3").get_dimension() is None
        True

    Note:
        构造期缺 Key 抛 ``ValueError``（工厂包成 RuntimeError）；缺 openai SDK 则推迟到
        第一次 ``embed`` 时以 RuntimeError 报出并提示安装命令。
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
        """初始化 embedding 客户端配置（不 import SDK、不发请求）。

        Args:
            settings: 可选 Settings；None 时全部依赖显式参数与环境变量。
            api_key: 显式密钥，优先级最高。
            base_url: 显式端点；None 时依次尝试 Azure 兼容、``embedding.base_url``、官方默认。
            model: 显式模型名；None 时取 ``settings.embedding.model``，再退到默认。
            dimensions: 显式维度；None 时取 ``settings.embedding.dimensions``（通常一定存在）。
            **kwargs: 支持 ``deployment_name`` / ``api_version`` / ``timeout``。

        Returns:
            None。

        Raises:
            ValueError: 三级密钥链都取不到 Key 时。

        Note:
            ``timeout`` 默认 60s：embedding 请求通常是秒级，但网关排队时可能明显变慢。
        """
        super().__init__(settings=settings, **kwargs)

        # Step 1: 取出 embedding 段配置（可能为 None）。
        embedding_settings = settings.embedding if settings is not None else None

        # Step 2: API Key：显式 → yaml 的 embedding.api_key → 环境变量 OPENAI_API_KEY。
        self.api_key: str = self._resolve_api_key(api_key, embedding_settings)

        # Step 3: 模型名：显式 → yaml → 默认（需要在解析 base_url 之前确定，Azure 分支要用它）。
        self.model: str = (
            model
            or (embedding_settings.model if embedding_settings is not None else None)
            or DEFAULT_MODEL
        )

        # Step 4: 维度：显式 → yaml。yaml 里是必填 int，因此有 settings 时基本总有值。
        self.dimensions: int | None = (
            dimensions
            if dimensions is not None
            else (embedding_settings.dimensions if embedding_settings is not None else None)
        )

        # Step 5: Azure 兼容检测（仅当没有显式 base_url 时才考虑）。
        azure_endpoint = (
            embedding_settings.azure_endpoint if embedding_settings is not None else None
        )
        self.azure_endpoint: str | None = (
            str(azure_endpoint).strip().rstrip("/")
            if (base_url is None and azure_endpoint and str(azure_endpoint).strip())
            else None
        )

        # Step 6: 部署名与 api_version 只在 Azure 兼容模式下有意义，但先算出来便于排障。
        deployment_name = (
            kwargs.get("deployment_name")
            or (
                embedding_settings.deployment_name
                if embedding_settings is not None
                else None
            )
            or self.model
        )
        self.deployment_name: str | None = (
            str(deployment_name).strip() if self.azure_endpoint else None
        )
        self.api_version: str | None = str(
            kwargs.get("api_version")
            or (
                embedding_settings.api_version
                if embedding_settings is not None
                else None
            )
            or DEFAULT_AZURE_API_VERSION
        )

        # Step 7: base_url：显式 → Azure 兼容分支（endpoint + deployment）→ yaml → 官方默认。
        self.base_url: str = self._resolve_base_url(
            base_url, embedding_settings, self.azure_endpoint, self.deployment_name
        )

        # Step 8: SDK 请求超时（秒）。
        self.timeout: float = float(kwargs.get("timeout") or 60.0)

        # Step 9: client 延迟构造并缓存——第一次 embed 时才 import openai。
        self._client: Any | None = None

    def _resolve_api_key(self, explicit: str | None, embedding_settings: Any) -> str:
        """按规格 8.2 的三级链解析 embedding API Key。

        Args:
            explicit: 构造函数传入的密钥。
            embedding_settings: ``EmbeddingSettings`` 或 None。

        Returns:
            非空密钥字符串。

        Raises:
            ValueError: 三级都为空时。

        Note:
            embedding 与文本 LLM 共用 ``OPENAI_API_KEY`` 是刻意的：同一个网关账号
            通常既提供 chat 也提供 embeddings。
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

        # Step 3: 环境变量。
        env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_key:
            return env_key

        # Step 4: 缺失 → 带修复指引。
        raise ValueError(
            "OpenAI embedding API key not found. Pass api_key=..., set "
            "'embedding.api_key' in config/settings.yaml, or export OPENAI_API_KEY "
            "(e.g. in .env)."
        )

    def _resolve_base_url(
        self,
        explicit: str | None,
        embedding_settings: Any,
        azure_endpoint: str | None,
        deployment_name: str | None,
    ) -> str:
        """按"显式 → Azure 兼容 → yaml → 官方默认"解析端点。

        Args:
            explicit: 构造函数传入的端点。
            embedding_settings: ``EmbeddingSettings`` 或 None。
            azure_endpoint: 已判定生效的 Azure 端点（None 表示非 Azure 模式）。
            deployment_name: Azure 部署名。

        Returns:
            不带尾部斜杠的端点。

        Raises:
            无。总有默认值兜底。

        Note:
            Azure 兼容分支构造 ``{endpoint}/openai/deployments/{deployment}``，与 LLM 侧
            OpenAILLM 的 Azure 分支保持同一形态；``default_query`` / ``default_headers``
            在 ``_get_client`` 里附加。
        """
        # Step 1: 显式参数最优先。
        if explicit and str(explicit).strip():
            return str(explicit).strip().rstrip("/")

        # Step 2: Azure 兼容分支。
        if azure_endpoint and deployment_name:
            return f"{azure_endpoint}/openai/deployments/{deployment_name}"

        # Step 3: yaml 的 embedding.base_url（兼容网关常见配置）。
        configured = (
            getattr(embedding_settings, "base_url", None)
            if embedding_settings is not None
            else None
        )
        if configured and str(configured).strip():
            return str(configured).strip().rstrip("/")

        # Step 4: 官方默认。
        return DEFAULT_BASE_URL

    def _get_client(self) -> Any:
        """延迟构造并缓存 openai SDK 客户端。

        Args:
            无。

        Returns:
            ``openai.OpenAI`` 实例（Azure 兼容模式下带默认查询参数与 api-key 头）。

        Raises:
            RuntimeError: openai SDK 未安装时，错误信息给出安装命令。

        Note:
            - SDK 在方法内部 import：导入本模块不需要 openai 已安装。
            - Azure 兼容模式传 ``default_headers={"api-key": ...}`` 与
              ``default_query={"api-version": ...}``，SDK 会把它们附加到每个请求上。
        """
        # Step 1: 已构造过就直接复用（SDK 内部有连接池）。
        if self._client is not None:
            return self._client

        # Step 2: 延迟导入 openai；缺失时给出可操作的安装提示。
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The 'openai' package is required for OpenAIEmbedding. Install it with "
                "`uv pip install openai` (or `pip install openai`)."
            ) from exc

        # Step 3: 组装客户端参数；Azure 兼容模式追加默认查询参数与鉴权头。
        client_kwargs: dict[str, Any] = {
            "api_key": self.api_key,
            "base_url": self.base_url,
        }
        if self.azure_endpoint is not None:
            client_kwargs["default_query"] = {"api-version": self.api_version}
            client_kwargs["default_headers"] = {"api-key": self.api_key}
        client_kwargs["timeout"] = self.timeout

        # Step 4: 构造并缓存。
        self._client = OpenAI(**client_kwargs)
        return self._client

    def _supports_dimensions(self) -> bool:
        """判断当前模型是否支持 ``dimensions`` 请求参数。

        Args:
            无。

        Returns:
            True 表示模型属于 ``text-embedding-3`` 系（支持自定义输出维度）。

        Raises:
            无。

        Note:
            判断依据是**模型名前缀**而非 provider：同族的 3-small/3-large 都支持，
            ada-002 与第三方模型（bge-m3 等）都不支持（规格 8.2）。
        """
        # Step 1: 前缀判断，大小写不敏感（网关偶尔会返回大写模型名）。
        return self.model.lower().startswith(DIMENSIONS_MODEL_PREFIX)

    def embed(
        self, texts: list[str], trace: Any = None, **kwargs: Any
    ) -> list[list[float]]:
        """调用 embeddings 接口把文本列表编码成向量。

        Args:
            texts: 非空文本列表。
            trace: 可选 ``TraceContext``；仅保留接口（埋点由调用方做）。
            **kwargs: 预留扩展项，当前实现忽略。

        Returns:
            与 ``texts`` 等长、同序的向量列表（每个元素是 float 列表）。

        Raises:
            ValueError: ``texts`` 不合法时。
            RuntimeError: SDK 未安装、请求失败、响应结构异常、返回数量与入参不一致时。

        Note:
            数量不一致必须报错而不是截断：DenseEncoder 按索引对齐 chunk 与向量，
            少一条就会让后续所有 chunk 错位，属于最难排查的静默数据损坏。
        """
        # Step 1: 前置校验。
        self.validate_texts(texts)

        # Step 2: 构造请求参数；dimensions 仅在支持的模型上附加。
        client = self._get_client()
        request_kwargs: dict[str, Any] = {
            "input": list(texts),
            "model": self.model,
        }
        if self._supports_dimensions() and self.dimensions is not None:
            request_kwargs["dimensions"] = int(self.dimensions)

        # Step 3: 发起请求；SDK 的异常类型很多，统一包成 RuntimeError 交给上层降级。
        try:
            response = client.embeddings.create(**request_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"OpenAI embedding request failed (model={self.model}): {exc}"
            ) from exc

        # Step 3b: 记录真实 embedding token 用量（费用对账用）。
        usage = getattr(response, "usage", None)
        if usage is not None:
            from src.observability.usage import record_usage

            record_usage(
                "embedding",
                self.model,
                {"prompt_tokens": getattr(usage, "prompt_tokens", 0)},
            )

        # Step 4: 按 index 排序后取向量——SDK 不保证 data 顺序与输入一致。
        try:
            ordered = sorted(response.data, key=lambda item: getattr(item, "index", 0))
            vectors = [[float(value) for value in item.embedding] for item in ordered]
        except (AttributeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "Unexpected response format from OpenAI embeddings API"
            ) from exc

        # Step 5: 强制长度不变量，违反即报错（见 docstring 的 Note）。
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"OpenAI embedding returned {len(vectors)} vectors for "
                f"{len(texts)} texts; expected the same count and order."
            )

        return vectors

    def get_dimension(self) -> int | None:
        """返回向量维度（配置优先，其次查表，最后 None）。

        Args:
            无。

        Returns:
            int 维度，或 None（未知模型且未配置维度时）。

        Raises:
            无。

        Note:
            规格 8.2：``dimensions`` 配置直返；否则查
            ``{text-embedding-3-small:1536, text-embedding-3-large:3072,
            text-embedding-ada-002:1536}``；未知返回 None。
        """
        # Step 1: 配置了维度就直接用——它必须与模型真实输出一致，是权威来源。
        if self.dimensions is not None:
            return int(self.dimensions)

        # Step 2: 未配置时按模型名精确查表（网关前缀会让查表失败，这是已知限制）。
        return KNOWN_MODEL_DIMENSIONS.get(self.model, None)
