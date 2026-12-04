"""配置读取服务：把 frozen Settings 映射成 Dashboard 的组件卡片。

为什么存在这个模块
------------------
Dashboard 的第一屏必须回答"这套系统现在接的是哪些组件"。答案全部来自
``config/settings.yaml`` → :class:`src.core.settings.Settings`，但页面不应该知道
字段路径，也不应该重复处理"rerank 关闭时怎么显示""vision 未启用时是否出卡片"这类
展示规则。本服务把配置到卡片的映射收敛在一处，页面只负责排版。

它在流水线中的位置
------------------
    config/settings.yaml ──load_settings()──> Settings ──ConfigService──> ComponentInfo 卡片
                                                                     └──> pages/overview.py

设计原则：
- **惰性加载**：构造本服务不读 yaml；第一次 ``get_component_cards()`` 才加载，
  保证导入零成本，也方便测试注入 Settings 绕开真实文件。
- **缓存 + 显式失效**：一次页面渲染只读一次配置；``reload()`` 清缓存强制重读，
  满足"改完 yaml 不重启进程也能刷新"的运维诉求。
- **展示规则内聚**：禁用组件统一显示 ``"disabled"`` / ``"-"``，不把判断散落到页面。

注意事项：
- 卡片顺序固定为 LLM → Embedding → Vector Store → Retrieval → Reranker → Vision LLM
  → Ingestion；页面按 3 列网格排版，顺序稳定才能让用户形成肌肉记忆。
- ``extra`` 只放可读的标量/短字符串，页面会逐键 ``st.text`` 展示；不要塞复杂对象。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.settings import Settings, load_settings
from src.observability.logger import get_logger

logger = get_logger("modular-rag.dashboard.config_service")


@dataclass
class ComponentInfo:
    """一张组件卡片的数据载体。

    职责：
        描述"某个可插拔组件当前由谁实现、用什么模型、还有哪些参数值得展示"。

    设计原则：
        纯数据对象，不含渲染逻辑；字段刻意保持扁平，方便页面直接 ``st.markdown``。

    Attributes:
        name: 卡片标题（如 ``"LLM"`` / ``"Vector Store"``）。
        provider: 提供方（如 ``"deepseek"`` / ``"chroma"``）；禁用时为 ``"disabled"``。
        model: 模型或实现标识；不适用时为 ``"-"``。
        extra: 附加展示项（top_k、dimensions、persist_directory……），值均转成字符串/标量。

    Example:
        >>> card = ComponentInfo(name="LLM", provider="deepseek", model="deepseek-flash")
        >>> card.provider
        'deepseek'

    Note:
        ``extra`` 使用 ``default_factory`` 而非可变默认参数，避免多个卡片共享同一个 dict。
    """

    name: str
    provider: str = "-"
    model: str = "-"
    extra: dict[str, Any] = field(default_factory=dict)


class ConfigService:
    """只读配置服务。

    职责：
        加载并缓存 :class:`Settings`，按规格 11.2 生成组件卡片列表。

    设计原则：
        - 构造时不读文件；``settings`` 属性首次访问才调用 ``load_settings()``。
        - 卡片列表缓存，``reload()`` 同时清掉 Settings 与卡片缓存，强制下次重读 yaml。

    Attributes:
        _settings: 注入或加载的 Settings；None 表示尚未加载。
        _cards: 卡片缓存；None 表示尚未生成。
        _injected: 构造时是否显式注入 Settings——注入时 ``reload()`` 不重新读 yaml，
            避免用户在测试/脚本里精心构造的配置被磁盘文件覆盖。

    Example:
        >>> service = ConfigService()
        >>> names = [card.name for card in service.get_component_cards()]
        >>> names[0]
        'LLM'

    Note:
        卡片内容是"渲染期快照"，不随 Settings 的 frozen 特性失效；改配置后必须
        显式调用 ``reload()``（页面刷新按钮可用）。
    """

    def __init__(self, settings: Settings | None = None) -> None:
        """初始化服务。

        Args:
            settings: 可选注入的 Settings；None 表示首次取卡片时从
                ``config/settings.yaml`` 懒加载。

        Returns:
            None。

        Raises:
            无。真正的配置错误（缺文件/字段非法）会延迟到 ``get_component_cards()``
            抛出 ``SettingsError``，由页面捕获成 ``st.error``。
        """
        # 注入标记决定 reload() 是否允许重新读盘。
        self._injected: bool = settings is not None
        self._settings: Settings | None = settings
        self._cards: list[ComponentInfo] | None = None

    @property
    def settings(self) -> Settings:
        """返回当前 Settings（必要时加载）。

        Args:
            无。

        Returns:
            校验通过的 frozen Settings。

        Raises:
            SettingsError: 配置文件缺失、YAML 语法错误或字段校验失败时（由
                :func:`load_settings` 抛出）。

        Note:
            该属性是唯一读盘入口；页面与测试都应通过它拿配置。
        """
        # Step 1: 已注入/已加载则直接复用，避免一次渲染多次读 yaml。
        if self._settings is None:
            self._settings = load_settings()
        return self._settings

    def get_component_cards(self) -> list[ComponentInfo]:
        """生成全部组件卡片（带缓存）。

        Args:
            无。

        Returns:
            :class:`ComponentInfo` 列表，顺序固定；Vision LLM 仅在启用时出现。

        Raises:
            SettingsError: 配置加载失败时向上抛出，由页面转成 ``st.error``。

        Note:
            每次调用返回的是缓存列表本身；调用方只读，不要原地修改。
        """
        # Step 1: 命中缓存直接返回，页面 rerun 时避免重复解析 yaml。
        if self._cards is not None:
            return self._cards

        # Step 2: 读配置并按固定顺序构建卡片。
        settings = self.settings
        self._cards = self._build_cards(settings)
        logger.debug("Built %s component cards", len(self._cards))
        return self._cards

    def _build_cards(self, settings: Settings) -> list[ComponentInfo]:
        """把 Settings 逐段映射成卡片（纯函数，无缓存副作用）。

        Args:
            settings: 已校验的完整配置对象。

        Returns:
            卡片列表，顺序为 LLM / Embedding / Vector Store / Retrieval / Reranker
            /（可选）Vision LLM /（可选）Ingestion。

        Raises:
            无。子配置为 None 的段（ingestion / vision_llm）会被安全跳过。

        Note:
            Retrieval 是组合能力而非 Provider，因此固定展示 ``"hybrid"`` 与
            ``"dense + sparse + RRF"``（规格 11.2 的字面要求）。
        """
        cards: list[ComponentInfo] = []

        # Step 1: LLM——展示 provider/model 与采样参数。
        llm = settings.llm
        cards.append(
            ComponentInfo(
                name="LLM",
                provider=llm.provider,
                model=llm.model,
                extra={
                    "temperature": llm.temperature,
                    "max_tokens": llm.max_tokens,
                    "base_url": llm.base_url or "-",
                },
            )
        )

        # Step 2: Embedding——维度是排障时最常看的字段。
        embedding = settings.embedding
        cards.append(
            ComponentInfo(
                name="Embedding",
                provider=embedding.provider,
                model=embedding.model,
                extra={
                    "dimensions": embedding.dimensions,
                    "base_url": embedding.base_url or "-",
                },
            )
        )

        # Step 3: Vector Store——collection_name 放在 model 位，持久化目录放 extra。
        vector_store = settings.vector_store
        cards.append(
            ComponentInfo(
                name="Vector Store",
                provider=vector_store.provider,
                model=vector_store.collection_name,
                extra={"persist_directory": vector_store.persist_directory},
            )
        )

        # Step 4: Retrieval——固定展示混合检索的三段式能力与各路 top_k。
        retrieval = settings.retrieval
        cards.append(
            ComponentInfo(
                name="Retrieval",
                provider="hybrid",
                model="dense + sparse + RRF",
                extra={
                    "dense_top_k": retrieval.dense_top_k,
                    "sparse_top_k": retrieval.sparse_top_k,
                    "fusion_top_k": retrieval.fusion_top_k,
                    "rrf_k": retrieval.rrf_k,
                },
            )
        )

        # Step 5: Reranker——关闭时按规格显示 "disabled" / "-"，仍保留卡片让用户知情。
        rerank = settings.rerank
        if rerank.enabled:
            cards.append(
                ComponentInfo(
                    name="Reranker",
                    provider=rerank.provider,
                    model=rerank.model,
                    extra={"enabled": True, "top_k": rerank.top_k},
                )
            )
        else:
            cards.append(
                ComponentInfo(
                    name="Reranker",
                    provider="disabled",
                    model="-",
                    extra={"enabled": False, "top_k": rerank.top_k},
                )
            )

        # Step 6: Vision LLM——只有启用时才出卡片（与规格 11.2 完全一致）。
        vision = settings.vision_llm
        if vision is not None and vision.enabled:
            cards.append(
                ComponentInfo(
                    name="Vision LLM",
                    provider=vision.provider,
                    model=vision.model,
                    extra={"max_image_size": vision.max_image_size},
                )
            )

        # Step 7: Ingestion——splitter 放 provider 位，chunk 参数放 extra。
        ingestion = settings.ingestion
        if ingestion is not None:
            cards.append(
                ComponentInfo(
                    name="Ingestion",
                    provider=ingestion.splitter,
                    model=f"chunk_size={ingestion.chunk_size}",
                    extra={
                        "chunk_size": ingestion.chunk_size,
                        "chunk_overlap": ingestion.chunk_overlap,
                        "batch_size": ingestion.batch_size,
                    },
                )
            )
        return cards

    def reload(self) -> None:
        """清空缓存并强制下次重读配置。

        Args:
            无。

        Returns:
            None。

        Raises:
            无。

        Note:
            构造时注入了 Settings 的实例只清卡片缓存、保留注入对象；只有懒加载实例
            才会连同 Settings 一起丢弃，避免测试注入的配置被磁盘文件顶掉。
        """
        # Step 1: 卡片缓存无条件清空。
        self._cards = None
        # Step 2: 非注入实例才允许重新读盘。
        if not self._injected:
            self._settings = None
        logger.debug("ConfigService cache reloaded (injected=%s)", self._injected)
