"""配置加载、强类型建模、校验与仓库根路径解析。

为什么存在这个模块
------------------
整个项目贯彻"配置驱动、换实现零改码"：所有可插拔组件（LLM / Embedding / VectorStore /
Reranker / Evaluator / Splitter）的工厂都只读本模块产出的 ``Settings`` 对象来路由实现。
如果配置以裸 ``dict`` 在系统里流动，任何一个字段拼写错误都要到运行期某个深层调用栈才暴露，
排查成本极高。因此这里把 YAML 一次性转成 **frozen dataclass**，并在加载时 fail-fast 校验。

它在流水线中的位置
------------------
    config/settings.yaml ──load_settings()──> Settings ──> 各 *Factory / Pipeline / Dashboard

设计原则：
- **Fail-fast**：字段缺失、类型不符、必填为空，一律在进程启动时抛 ``SettingsError``，
  而不是等到第一次检索才报 KeyError。
- **Frozen**：配置是进程级只读事实。frozen dataclass 让"某个模块顺手改一下 settings"
  从运行期玄学变成 ``FrozenInstanceError``，也让 Settings 可以安全地被多线程共享。
- **CWD 无关**：所有相对路径必须经 ``resolve_path()`` 拼到仓库根，保证从任意工作目录
  （uv run / dashboard / MCP client 拉起）运行都指向同一份数据。
- **密钥不入 yaml**：yaml 里的 ``api_key`` 只是占位；真实密钥从 ``.env`` / 环境变量读取，
  由各 Provider 自行解析回退链。

注意事项：
- 模块导入时即执行 ``load_dotenv``（不覆盖已存在的环境变量），这样任何下游模块只要
  import 过 settings 就已具备读取密钥的前提，无需重复加载。
- 本模块**不**做任何网络 / 文件系统副作用，只有读 yaml 与解析路径。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# 仓库根：settings.py 位于 <repo>/src/core/settings.py，向上两级即仓库根。
# 全项目所有相对路径都以它为基准，保证与当前工作目录无关（规格 2.4 "路径"）。
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

# .env 是密钥的唯一推荐来源。导入期加载一次；load_dotenv 默认 override=False，
# 因此 CI / 容器里显式注入的环境变量优先级更高，不会被仓库里的 .env 覆盖。
try:  # pragma: no cover - 环境相关，测试中不强制要求 python-dotenv 存在
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:  # pragma: no cover
    # 没有 python-dotenv 时仍允许运行：密钥可完全来自显式环境变量。
    pass


class SettingsError(ValueError):
    """配置错误。

    继承 ``ValueError`` 而非自定义基类，是为了让"配置不合法"天然落进 Python 的
    参数错误语义（调用方一个 ``except ValueError`` 即可兜住），同时又能与
    业务错误区分开。

    Example:
        >>> try:
        ...     load_settings(Path("missing.yaml"))
        ... except SettingsError as exc:
        ...     print(exc)
        Settings file not found: ...
    """


# ---------------------------------------------------------------------------
# 校验辅助函数族
#
# 每个函数都接收 (mapping, key, field_path)，并在失败时抛出携带**字段全路径**的
# SettingsError。全路径（如 ``llm.provider``）是这里唯一的诊断信息，必须准确，
# 否则用户面对一份 100 行的 yaml 无从下手。
# ---------------------------------------------------------------------------

_MISSING = object()


def _full_path(field_path: str, key: str) -> str:
    """拼出字段的完整点号路径（供错误信息使用）。

    Args:
        field_path: 父级路径，如 ``"llm"``；顶层调用时为空串。
        key: 当前字段名，如 ``"provider"``。

    Returns:
        形如 ``"llm.provider"`` 的字符串；父级为空时就是 ``key``。

    Raises:
        无。纯字符串拼接，不做任何校验。
    """
    # 顶层字段没有父路径，直接返回字段名，避免出现 ".provider" 这种畸形路径。
    return f"{field_path}.{key}" if field_path else key


def _require_mapping(data: Any, field_path: str) -> Mapping[str, Any]:
    """校验一个配置段必须是 mapping（YAML 的 dict）。

    Args:
        data: 待校验对象，通常是 yaml.safe_load 后的某个子节点。
        field_path: 该节点的字段全路径，用于错误信息。

    Returns:
        原对象（当作只读 Mapping 使用）。

    Raises:
        SettingsError: 节点不是 dict/mapping 时；信息含字段全路径与期望类型。

    Note:
        YAML 里把 ``llm:`` 写成 ``- provider: x``（列表）时，这里会立刻报错，
        而不是等到后面 ``mapping.get`` 抛 AttributeError。
    """
    if not isinstance(data, Mapping):
        raise SettingsError(
            f"Invalid configuration for '{field_path}': expected a mapping, got {type(data).__name__}"
        )
    return data


def _require_value(
    mapping: Mapping[str, Any], key: str, field_path: str, default: Any = _MISSING
) -> Any:
    """取出字段原始值；必填字段缺失或显式为 null 则报错。

    Args:
        mapping: 父级 mapping。
        key: 字段名。
        field_path: 父级字段全路径。
        default: 缺省值；缺省为内部哨兵 ``_MISSING``，表示该字段必填。

    Returns:
        字段原始值，或已存在的 default。

    Raises:
        SettingsError: 字段缺失/null 且未提供 default 时。
    """
    full = _full_path(field_path, key)
    # 缺失与显式 null 一律视为"未提供"：yaml 中留空（`api_key:`）等价于没写。
    if key not in mapping or mapping[key] is None:
        if default is _MISSING:
            raise SettingsError(f"Missing required field: {full}")
        return default
    return mapping[key]


def _require_str(
    mapping: Mapping[str, Any],
    key: str,
    field_path: str,
    default: Any = _MISSING,
    *,
    allow_empty: bool = False,
) -> str:
    """读取字符串字段（默认要求非空白）。

    Args:
        mapping: 父级 mapping。
        key: 字段名。
        field_path: 父级字段全路径。
        default: 缺省值；``_MISSING`` 表示必填。
        allow_empty: True 时允许空串（仅用于 ``api_key`` 这类占位字段）。

    Returns:
        字段字符串值。

    Raises:
        SettingsError: 类型不是 str，或不允许为空却全是空白时。
    """
    value = _require_value(mapping, key, field_path, default)
    full = _full_path(field_path, key)
    if not isinstance(value, str):
        raise SettingsError(
            f"Invalid type for '{full}': expected str, got {type(value).__name__}"
        )
    # 只有显式声明允许空的字段（密钥占位）才放过空串，其余字段空值往往是漏填。
    if not allow_empty and not value.strip():
        raise SettingsError(f"Field '{full}' must be a non-empty string")
    return value


def _require_int(
    mapping: Mapping[str, Any], key: str, field_path: str, default: Any = _MISSING
) -> int:
    """读取整数字段（严格拒绝 bool 与浮点）。

    Args:
        mapping: 父级 mapping。
        key: 字段名。
        field_path: 父级字段全路径。
        default: 缺省值；``_MISSING`` 表示必填。

    Returns:
        整数值。

    Raises:
        SettingsError: 值不是 int（或为 bool —— 它是 int 的子类，容易误配置）时。
    """
    value = _require_value(mapping, key, field_path, default)
    full = _full_path(field_path, key)
    # bool 是 int 的子类：`top_k: true` 能通过 isinstance(int)，必须显式拦掉。
    if isinstance(value, bool) or not isinstance(value, int):
        raise SettingsError(
            f"Invalid type for '{full}': expected int, got {type(value).__name__}"
        )
    return value


def _require_number(
    mapping: Mapping[str, Any], key: str, field_path: str, default: Any = _MISSING
) -> float:
    """读取数值字段（int/float 都接受，统一转 float）。

    Args:
        mapping: 父级 mapping。
        key: 字段名。
        field_path: 父级字段全路径。
        default: 缺省值；``_MISSING`` 表示必填。

    Returns:
        浮点数值（``temperature`` 等字段用）。

    Raises:
        SettingsError: 值不是数值，或为 bool 时。
    """
    value = _require_value(mapping, key, field_path, default)
    full = _full_path(field_path, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SettingsError(
            f"Invalid type for '{full}': expected number, got {type(value).__name__}"
        )
    return float(value)


def _require_bool(
    mapping: Mapping[str, Any], key: str, field_path: str, default: Any = _MISSING
) -> bool:
    """读取布尔字段（不接受 "true"/1 之类的宽松转换）。

    Args:
        mapping: 父级 mapping。
        key: 字段名。
        field_path: 父级字段全路径。
        default: 缺省值；``_MISSING`` 表示必填。

    Returns:
        布尔值。

    Raises:
        SettingsError: 值不是 bool 时（YAML 中 ``enabled: "true"`` 属常见笔误）。
    """
    value = _require_value(mapping, key, field_path, default)
    full = _full_path(field_path, key)
    if not isinstance(value, bool):
        raise SettingsError(
            f"Invalid type for '{full}': expected bool, got {type(value).__name__}"
        )
    return value


def _require_list(
    mapping: Mapping[str, Any], key: str, field_path: str, default: Any = _MISSING
) -> list[Any]:
    """读取列表字段（浅拷贝后返回，避免外部改写 yaml 解析结果）。

    Args:
        mapping: 父级 mapping。
        key: 字段名。
        field_path: 父级字段全路径。
        default: 缺省值；``_MISSING`` 表示必填。

    Returns:
        列表副本。

    Raises:
        SettingsError: 值不是 list 时。
    """
    value = _require_value(mapping, key, field_path, default)
    full = _full_path(field_path, key)
    if not isinstance(value, list):
        raise SettingsError(
            f"Invalid type for '{full}': expected list, got {type(value).__name__}"
        )
    return list(value)


def _optional_str(mapping: Mapping[str, Any], key: str, field_path: str) -> str | None:
    """读取可选字符串字段：缺失/null 返回 None，存在则必须是 str。

    Args:
        mapping: 父级 mapping。
        key: 字段名。
        field_path: 父级字段全路径。

    Returns:
        字符串或 None（``api_key`` / ``base_url`` / ``azure_endpoint`` 等）。

    Raises:
        SettingsError: 字段存在但不是 str 时。
    """
    # 可选字段允许为空串（占位符语义），因此 allow_empty=True。
    if key not in mapping or mapping[key] is None:
        return None
    # 这里故意复用 _require_str，拿到统一的类型错误信息与空值处理。
    return _require_str(mapping, key, field_path, allow_empty=True)


def _optional_int(mapping: Mapping[str, Any], key: str, field_path: str) -> int | None:
    """读取可选整数字段：缺失/null 返回 None。

    Args:
        mapping: 父级 mapping。
        key: 字段名。
        field_path: 父级字段全路径。

    Returns:
        整数或 None（``vision_llm.max_image_size`` 等）。

    Raises:
        SettingsError: 字段存在但不是 int 时。
    """
    if key not in mapping or mapping[key] is None:
        return None
    return _require_int(mapping, key, field_path)


# ---------------------------------------------------------------------------
# 子配置 dataclass
#
# 全部 frozen：配置一旦加载就是只读事实，任何运行期"顺手改一下"都应立即失败。
# 每个类的 docstring 都列出关键属性，便于 IDE 跳转时不必回读规格书。
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMSettings:
    """文本 LLM 的 provider 配置（供 LLMFactory 路由）。

    Attributes:
        provider: 实现路由键：``openai`` / ``azure`` / ``deepseek`` / ``ollama``。
        model: 模型名（Azure 场景下实际由 deployment_name 决定 URL）。
        temperature: 采样温度，0.0 表示尽量确定性输出。
        max_tokens: 单次生成上限；Ollama 实现会映射为 ``num_predict``。
        api_key: 可选，留空则各 Provider 回落到自己的环境变量链。
        api_version: 可选，Azure 专用（默认值在 Provider 内兜底）。
        azure_endpoint: 可选，Azure 端点；OpenAI 实现也会用它判定"Azure 兼容模式"。
        deployment_name: 可选，Azure 部署名（决定 URL 中的 deployments/{name}）。
        base_url: 可选，仅部分 Provider 读取（OpenAILLM 有意忽略，见规格 8.1.3）。
        thinking: 可选推理模式（``enabled``/``disabled``/``auto``）；DeepSeek 专用，
            思考 token 按输出计费，清洗/元数据类任务关掉可大幅省钱。

    Example:
        >>> LLMSettings(provider="deepseek", model="deepseek-flash",
        ...             temperature=0.0, max_tokens=4096)
        LLMSettings(provider='deepseek', model='deepseek-flash', temperature=0.0, max_tokens=4096, ...)
    """

    provider: str
    model: str
    temperature: float
    max_tokens: int
    api_key: str | None = None
    api_version: str | None = None
    azure_endpoint: str | None = None
    deployment_name: str | None = None
    base_url: str | None = None
    # 推理模式：enabled / disabled / auto（None=不显式传）。DeepSeek-V4.1 的思考 token
    # 按输出计费；RAG 的清洗/元数据这类任务关掉可省大量费用（见 CONFIGURATION.md）。
    thinking: str | None = None


@dataclass(frozen=True)
class EmbeddingSettings:
    """Embedding provider 配置（供 EmbeddingFactory 路由）。

    Attributes:
        provider: ``openai``（含 OpenAI 兼容网关）/ ``azure`` / ``ollama``。
        model: 模型名，如 ``BAAI/bge-m3``。
        dimensions: 向量维度，必须与模型真实输出一致，否则 Chroma 查询会维度不匹配。
        api_key/ api_version/ azure_endpoint/ deployment_name/ base_url: 可选，解析链见 8.2。

    Note:
        ``dimensions`` 是强制的：它既用于 ``dimensions=`` 请求参数（仅 text-embedding-3 系），
        也用于 Ollama 这种不返回维度的实现的 ``get_dimension()`` 兜底。
    """

    provider: str
    model: str
    dimensions: int
    api_key: str | None = None
    api_version: str | None = None
    azure_endpoint: str | None = None
    deployment_name: str | None = None
    base_url: str | None = None


@dataclass(frozen=True)
class VisionLLMSettings:
    """图片打标用 Vision LLM 配置。

    Attributes:
        enabled: 必填 bool（仅当 ``vision_llm`` 段存在时要求）。开关语义由
            ImageCaptioner 消费，工厂本身不检查（规格 8.1.5）。
        provider: ``deepseek`` / ``openai`` / ``azure`` / ``ollama``。
        model: 模型名。
        max_image_size: 送模型前等比压缩的最大边长（px）。
        api_key/ api_version/ azure_endpoint/ deployment_name/ base_url: 可选解析链见 8.1.4。

    Note:
        整段配置可缺省：缺省时 ``Settings.vision_llm is None``，ImageCaptioner 直接 no-op。
    """

    enabled: bool
    provider: str
    model: str
    max_image_size: int
    api_key: str | None = None
    api_version: str | None = None
    azure_endpoint: str | None = None
    deployment_name: str | None = None
    base_url: str | None = None


@dataclass(frozen=True)
class VectorStoreSettings:
    """向量库配置。

    Attributes:
        provider: 当前仅 ``chroma``（工厂预留扩展位）。
        persist_directory: Chroma 持久化目录（相对路径经 resolve_path 解析）。
        collection_name: 默认 collection 名；工具层可传参覆盖。

    Example:
        >>> VectorStoreSettings(provider="chroma", persist_directory="./data/db/chroma",
        ...                     collection_name="knowledge_hub").collection_name
        'knowledge_hub'
    """

    provider: str
    persist_directory: str
    collection_name: str


@dataclass(frozen=True)
class RetrievalSettings:
    """检索召回与融合参数。

    Attributes:
        dense_top_k: 稠密召回候选数。
        sparse_top_k: 稀疏（BM25）召回候选数。
        fusion_top_k: RRF 融合后保留数。
        rrf_k: RRF 平滑常数（原论文推荐 60），越大则排名差异被压得越平。
    """

    dense_top_k: int
    sparse_top_k: int
    fusion_top_k: int
    rrf_k: int
    # 多查询（RAG-Fusion）：enabled / mode(llm|rule) / max_variants / cache_dir。
    # 用 dict 而非 dataclass：它是检索层的可选策略参数，缺省等价于关闭。
    multi_query: dict[str, Any] | None = None


@dataclass(frozen=True)
class RerankSettings:
    """精排配置。

    Attributes:
        enabled: 总开关；False 时 CoreReranker 直接用 NoneReranker。
        provider: ``none`` / ``cross_encoder`` / ``llm``。
        model: CrossEncoder 模型名（如 ``cross-encoder/ms-marco-MiniLM-L-6-v2``）。
        top_k: 精排后保留条数。
    """

    enabled: bool
    provider: str
    model: str
    top_k: int


@dataclass(frozen=True)
class EvaluationSettings:
    """评估配置。

    Attributes:
        enabled: 总开关。
        provider: ``ragas`` / ``custom`` / ``composite``。
        metrics: 指标名列表，如 ``["hit_rate", "mrr", "faithfulness"]``；
            各评估器只取自己支持的子集（不支持的会被过滤或报错，见 8.7/12.2）。
    """

    enabled: bool
    provider: str
    metrics: list[str]


@dataclass(frozen=True)
class ObservabilitySettings:
    """日志与 trace 配置。

    Attributes:
        log_level: ``DEBUG``/``INFO``/``WARNING``/``ERROR``。
        trace_enabled: 是否落 trace（TraceCollector 的使用方负责判断）。
        trace_file: traces.jsonl 路径（相对路径经 resolve_path）。
        structured_logging: 是否使用 JSONFormatter 输出单行 JSON 日志。
    """

    log_level: str
    trace_enabled: bool
    trace_file: str
    structured_logging: bool


@dataclass(frozen=True)
class IngestionSettings:
    """摄取流水线配置。

    Attributes:
        chunk_size: 切分目标长度（字符）。
        chunk_overlap: 相邻块重叠长度，必须小于 chunk_size。
        splitter: 切分器 provider（当前仅 ``recursive``）。
        batch_size: 编码 / 批处理批大小。
        max_images_per_chunk: 单个 chunk 最多允许的图片占位符数量；超出则按占位符
            边界再拆（防止图片描述把 chunk 撑爆 embedding 上限）。
        chunk_refiner: ChunkRefiner 的可选配置字典（``use_llm`` / ``prompt_path``）。
        metadata_enricher: MetadataEnricher 的可选配置字典。
        contextual_retrieval: 上下文感知分块的可选配置字典（``enabled`` / ``mode`` /
            ``max_prefix_chars`` / ``max_workers``）；缺省等价于关闭。

    Note:
        ``chunk_refiner`` / ``metadata_enricher`` / ``contextual_retrieval`` 保持 ``Dict``
        而非 dataclass：它们是 Transform 层内部参数，且被要求兼容"dataclass 与 dict 两种形态"
        （规格 9.4.1/9.4.2）。
    """

    chunk_size: int
    chunk_overlap: int
    splitter: str
    batch_size: int
    max_images_per_chunk: int = 6
    chunk_refiner: dict[str, Any] | None = None
    metadata_enricher: dict[str, Any] | None = None
    contextual_retrieval: dict[str, Any] | None = None


@dataclass(frozen=True)
class Settings:
    """全量配置根对象。

    Attributes:
        llm: 文本 LLM 配置。
        embedding: Embedding 配置。
        vector_store: 向量库配置。
        retrieval: 召回/融合参数。
        rerank: 精排配置。
        evaluation: 评估配置。
        observability: 日志与 trace 配置。
        ingestion: 摄取配置；yaml 缺省该段时为 None。
        vision_llm: Vision LLM 配置；yaml 缺省该段时为 None。

    Example:
        >>> settings = load_settings()
        >>> settings.llm.provider
        'deepseek'

    Note:
        frozen 之后本对象可安全跨线程共享（IngestionPipeline 与 Dashboard 都会持有它）。
        需要"临时改一个字段"的场景（如评估面板强制切到 ragas）请用
        ``dataclasses.replace`` 生成新对象，而不是原地修改。
    """

    llm: LLMSettings
    embedding: EmbeddingSettings
    vector_store: VectorStoreSettings
    retrieval: RetrievalSettings
    rerank: RerankSettings
    evaluation: EvaluationSettings
    observability: ObservabilitySettings
    ingestion: IngestionSettings | None = None
    vision_llm: VisionLLMSettings | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Settings:
        """从 yaml 解析出的 dict 构造 Settings。

        Args:
            data: ``yaml.safe_load`` 的结果，必须包含全部必填段。

        Returns:
            构造完成的 frozen Settings。

        Raises:
            SettingsError: 任一段缺失/类型不符/必填字段缺失，信息形如
                ``"Missing required field: llm.provider"``。

        Note:
            这里逐段显式构造（而非递归泛型转换），换来的是精确到字段全路径的错误信息；
            对一个需要用户手改 yaml 的项目，这个代价是值得的。
        """
        # Step 1: 根节点必须是 mapping（空文件 / 纯列表 yaml 都会在这里失败）。
        root = _require_mapping(data, "settings")

        # Step 2: llm 段——必填。
        llm_data = _require_mapping(_require_value(root, "llm", ""), "llm")
        llm = LLMSettings(
            provider=_require_str(llm_data, "provider", "llm"),
            model=_require_str(llm_data, "model", "llm"),
            temperature=_require_number(llm_data, "temperature", "llm"),
            max_tokens=_require_int(llm_data, "max_tokens", "llm"),
            api_key=_optional_str(llm_data, "api_key", "llm"),
            api_version=_optional_str(llm_data, "api_version", "llm"),
            azure_endpoint=_optional_str(llm_data, "azure_endpoint", "llm"),
            deployment_name=_optional_str(llm_data, "deployment_name", "llm"),
            base_url=_optional_str(llm_data, "base_url", "llm"),
            thinking=_optional_str(llm_data, "thinking", "llm"),
        )

        # Step 3: embedding 段——必填，dimensions 是强制的（见 EmbeddingSettings 注释）。
        emb_data = _require_mapping(_require_value(root, "embedding", ""), "embedding")
        embedding = EmbeddingSettings(
            provider=_require_str(emb_data, "provider", "embedding"),
            model=_require_str(emb_data, "model", "embedding"),
            dimensions=_require_int(emb_data, "dimensions", "embedding"),
            api_key=_optional_str(emb_data, "api_key", "embedding"),
            api_version=_optional_str(emb_data, "api_version", "embedding"),
            azure_endpoint=_optional_str(emb_data, "azure_endpoint", "embedding"),
            deployment_name=_optional_str(emb_data, "deployment_name", "embedding"),
            base_url=_optional_str(emb_data, "base_url", "embedding"),
        )

        # Step 4: vector_store 段——必填。
        vs_data = _require_mapping(_require_value(root, "vector_store", ""), "vector_store")
        vector_store = VectorStoreSettings(
            provider=_require_str(vs_data, "provider", "vector_store"),
            persist_directory=_require_str(vs_data, "persist_directory", "vector_store"),
            collection_name=_require_str(vs_data, "collection_name", "vector_store"),
        )

        # Step 5: retrieval 段——必填；rrf_k 必须为正整数，否则 RRF 会除零。
        ret_data = _require_mapping(_require_value(root, "retrieval", ""), "retrieval")
        retrieval = RetrievalSettings(
            dense_top_k=_require_int(ret_data, "dense_top_k", "retrieval"),
            sparse_top_k=_require_int(ret_data, "sparse_top_k", "retrieval"),
            fusion_top_k=_require_int(ret_data, "fusion_top_k", "retrieval"),
            rrf_k=_require_int(ret_data, "rrf_k", "retrieval"),
            multi_query=_as_plain_dict(
                ret_data.get("multi_query"), "retrieval.multi_query"
            ),
        )

        # Step 6: rerank 段——必填。
        rerank_data = _require_mapping(_require_value(root, "rerank", ""), "rerank")
        rerank = RerankSettings(
            enabled=_require_bool(rerank_data, "enabled", "rerank"),
            provider=_require_str(rerank_data, "provider", "rerank"),
            model=_require_str(rerank_data, "model", "rerank"),
            top_k=_require_int(rerank_data, "top_k", "rerank"),
        )

        # Step 7: evaluation 段——必填；metrics 允许空列表（评估器内部再决定默认指标）。
        eval_data = _require_mapping(_require_value(root, "evaluation", ""), "evaluation")
        evaluation = EvaluationSettings(
            enabled=_require_bool(eval_data, "enabled", "evaluation"),
            provider=_require_str(eval_data, "provider", "evaluation"),
            metrics=[str(item) for item in _require_list(eval_data, "metrics", "evaluation")],
        )

        # Step 8: observability 段——必填。
        obs_data = _require_mapping(
            _require_value(root, "observability", ""), "observability"
        )
        observability = ObservabilitySettings(
            log_level=_require_str(obs_data, "log_level", "observability"),
            trace_enabled=_require_bool(obs_data, "trace_enabled", "observability"),
            trace_file=_require_str(obs_data, "trace_file", "observability"),
            structured_logging=_require_bool(
                obs_data, "structured_logging", "observability"
            ),
        )

        # Step 9: vision_llm 段——可整段缺省（缺省即 None，ImageCaptioner 因此 no-op）。
        vision_llm: VisionLLMSettings | None = None
        if "vision_llm" in root and root["vision_llm"] is not None:
            vision_data = _require_mapping(root["vision_llm"], "vision_llm")
            vision_llm = VisionLLMSettings(
                # 段存在时 enabled 是必填 bool（规格 4.2）：缺了就无法判断是否开图。
                enabled=_require_bool(vision_data, "enabled", "vision_llm"),
                provider=_require_str(vision_data, "provider", "vision_llm"),
                model=_require_str(vision_data, "model", "vision_llm"),
                max_image_size=_require_int(
                    vision_data, "max_image_size", "vision_llm", default=2048
                ),
                api_key=_optional_str(vision_data, "api_key", "vision_llm"),
                api_version=_optional_str(vision_data, "api_version", "vision_llm"),
                azure_endpoint=_optional_str(vision_data, "azure_endpoint", "vision_llm"),
                deployment_name=_optional_str(
                    vision_data, "deployment_name", "vision_llm"
                ),
                base_url=_optional_str(vision_data, "base_url", "vision_llm"),
            )

        # Step 10: ingestion 段——可整段缺省；存在时四个基础字段必填。
        ingestion: IngestionSettings | None = None
        if "ingestion" in root and root["ingestion"] is not None:
            ing_data = _require_mapping(root["ingestion"], "ingestion")
            ingestion = IngestionSettings(
                chunk_size=_require_int(ing_data, "chunk_size", "ingestion"),
                chunk_overlap=_require_int(ing_data, "chunk_overlap", "ingestion"),
                splitter=_require_str(ing_data, "splitter", "ingestion"),
                batch_size=_require_int(ing_data, "batch_size", "ingestion"),
                max_images_per_chunk=_require_int(
                    ing_data, "max_images_per_chunk", "ingestion", default=6
                ),
                # 两个 Transform 子段允许缺省；存在时深拷贝成普通 dict，避免与 yaml 对象共享。
                chunk_refiner=_as_plain_dict(
                    ing_data.get("chunk_refiner"), "ingestion.chunk_refiner"
                ),
                metadata_enricher=_as_plain_dict(
                    ing_data.get("metadata_enricher"), "ingestion.metadata_enricher"
                ),
                contextual_retrieval=_as_plain_dict(
                    ing_data.get("contextual_retrieval"), "ingestion.contextual_retrieval"
                ),
            )

        # Step 11: 组装根对象并做二次语义校验（from_dict 只查类型，validate 查取值）。
        settings = cls(
            llm=llm,
            embedding=embedding,
            vector_store=vector_store,
            retrieval=retrieval,
            rerank=rerank,
            evaluation=evaluation,
            observability=observability,
            ingestion=ingestion,
            vision_llm=vision_llm,
        )
        validate_settings(settings)
        return settings


def _as_plain_dict(value: Any, field_path: str) -> dict[str, Any] | None:
    """把可选的子配置段转成普通 dict（None 原样返回 None）。

    Args:
        value: 原始值，可能是 None 或 mapping。
        field_path: 字段全路径，用于错误信息。

    Returns:
        ``dict`` 副本或 None。

    Raises:
        SettingsError: 值既不是 None 也不是 mapping 时。

    Note:
        这里返回**新 dict**：yaml 解析出来的对象与 Settings 生命周期不同，拷贝一份可以
        防止某个 Transform 往配置字典里塞运行期状态，污染下一次读取。
    """
    if value is None:
        return None
    return dict(_require_mapping(value, field_path))


def validate_settings(settings: Settings) -> None:
    """对已构造的 Settings 做取值层面的二次校验。

    Args:
        settings: 已由 ``from_dict`` 构造的对象。

    Returns:
        None（校验通过即静默返回）。

    Raises:
        SettingsError: provider 为空、top_k/rrf_k 非正、chunk_overlap >= chunk_size 等。

    Note:
        ``from_dict`` 负责"类型对不对"，本函数负责"取值合不合理"。两者分开是因为
        测试经常需要绕过类型层直接构造对象来验证取值校验。
    """
    # Step 1: 各 provider 必须非空——空字符串会让工厂查表失败且错误信息不直观。
    for path, value in (
        ("llm.provider", settings.llm.provider),
        ("llm.model", settings.llm.model),
        ("embedding.provider", settings.embedding.provider),
        ("embedding.model", settings.embedding.model),
        ("vector_store.provider", settings.vector_store.provider),
    ):
        if not value or not value.strip():
            raise SettingsError(f"Field '{path}' must be a non-empty string")

    # Step 2: 维度必须为正——0 维或负维在 Chroma 侧会直接抛难以定位的底层错误。
    if settings.embedding.dimensions <= 0:
        raise SettingsError("Field 'embedding.dimensions' must be a positive integer")

    # Step 3: 检索条数必须为正；rrf_k 进分母，0 会 ZeroDivisionError。
    for numeric_path, numeric_value in (
        ("retrieval.dense_top_k", settings.retrieval.dense_top_k),
        ("retrieval.sparse_top_k", settings.retrieval.sparse_top_k),
        ("retrieval.fusion_top_k", settings.retrieval.fusion_top_k),
        ("retrieval.rrf_k", settings.retrieval.rrf_k),
        ("rerank.top_k", settings.rerank.top_k),
    ):
        if numeric_value <= 0:
            raise SettingsError(f"Field '{numeric_path}' must be a positive integer")

    # Step 4: 摄取参数——overlap 不小于 size 会让切分器无限循环或产出空块。
    if settings.ingestion is not None:
        ingestion = settings.ingestion
        if ingestion.chunk_size <= 0:
            raise SettingsError("Field 'ingestion.chunk_size' must be a positive integer")
        if ingestion.chunk_overlap < 0:
            raise SettingsError("Field 'ingestion.chunk_overlap' must be >= 0")
        if ingestion.chunk_overlap >= ingestion.chunk_size:
            raise SettingsError(
                "Field 'ingestion.chunk_overlap' must be smaller than 'ingestion.chunk_size'"
            )
        if ingestion.batch_size <= 0:
            raise SettingsError("Field 'ingestion.batch_size' must be a positive integer")
        if ingestion.max_images_per_chunk <= 0:
            raise SettingsError(
                "Field 'ingestion.max_images_per_chunk' must be a positive integer"
            )

    # Step 5: Vision 段的 max_image_size 只有在段存在时才校验。
    if settings.vision_llm is not None and settings.vision_llm.max_image_size <= 0:
        raise SettingsError("Field 'vision_llm.max_image_size' must be a positive integer")


def resolve_path(relative: str | Path) -> Path:
    """把项目内的相对路径解析为基于仓库根的绝对路径。

    Args:
        relative: 相对路径（如 ``"./data/db/chroma"``）或已是绝对路径。

    Returns:
        绝对路径 ``Path``；相对路径已与 ``REPO_ROOT`` 拼接并 ``resolve()``。

    Raises:
        无。路径不存在也不报错——调用方通常紧接着 mkdir。

    Note:
        规格 2.4 的硬性要求：**全项目所有相对路径都必须经过本函数**。
        这样从任意 CWD 启动（uv run / streamlit / MCP client 指定 cwd）都指向同一份数据。
    """
    path = Path(relative).expanduser()
    # 已是绝对路径则原样规范化返回（resolve 会消掉 ".." 与符号链接）。
    if path.is_absolute():
        return path.resolve()
    # 相对路径一律锚定仓库根，而不是当前进程的 CWD。
    return (REPO_ROOT / path).resolve()


def load_settings(path: str | Path | None = None) -> Settings:
    """加载并校验配置文件。

    Args:
        path: 配置文件路径；None 表示 ``<repo>/config/settings.yaml``。
            相对路径会先经 :func:`resolve_path` 解析到仓库根。

    Returns:
        校验通过的 frozen :class:`Settings`。

    Raises:
        SettingsError: 文件不存在、YAML 语法错误、缺字段、类型/取值不合法。

    Example:
        >>> settings = load_settings("config/settings.yaml")
        >>> settings.retrieval.fusion_top_k
        10

    Note:
        本函数是**唯一**的配置入口：任何模块都不应自己 ``yaml.safe_load``，
        否则两套校验规则必然分叉。
    """
    # Step 1: 决定配置文件路径——缺省值同样经 resolve_path，保持 CWD 无关。
    config_path = resolve_path(path) if path is not None else REPO_ROOT / "config" / "settings.yaml"

    # Step 2: 文件不存在给出可操作的信息（而不是让 yaml 抛一个 FileNotFoundError 堆栈）。
    if not config_path.exists():
        raise SettingsError(f"Settings file not found: {config_path}")

    # Step 3: 读文件——编码固定 utf-8，避免 Windows 默认 GBK 把中文配置读成乱码。
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except yaml.YAMLError as exc:  # YAML 语法错误：直接包成配置错误
        raise SettingsError(f"Invalid YAML in settings file '{config_path}': {exc}") from exc

    # Step 4: 空文件等价于空 dict，交给 from_dict 报出"缺字段"的精确信息。
    if raw is None:
        raw = {}

    # Step 5: 统一走 from_dict（内部已含 validate_settings），保证单一校验路径。
    return Settings.from_dict(raw)
