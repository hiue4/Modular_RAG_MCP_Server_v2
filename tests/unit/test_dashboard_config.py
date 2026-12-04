"""Dashboard 配置服务与数据门面的单元测试。

覆盖点（对应规格 11.2 / 11.4）：

- ``ConfigService`` 用真实 ``load_settings()`` 构造后生成固定顺序的组件卡片；
- reranker 关闭时显示 ``disabled`` / ``-``，启用时显示真实 provider/model；
- Vision LLM 仅在 ``vision_llm.enabled=True`` 且配置段存在时出卡片；
- Ingestion 卡片携带 splitter 与 chunk 参数；
- ``reload()`` 清缓存：注入的 Settings 不被磁盘文件覆盖，懒加载实例才重新读盘；
- ``DataService.list_collections`` 在 Chroma 不可用时回退 ``["default"]``，正常时排序去重；
- ``DataService.reset_all`` 在 ``tmp_path`` 重定向后返回完整 summary，不碰仓库真实 data/。

设计原则：
- DataService 的重依赖（Chroma / DocumentManager）全部在方法内部导入，测试用
  ``monkeypatch`` 替换其内部客户端/路径常量，不打开任何真实数据库。
- 所有破坏性操作只作用于 ``tmp_path``，跑完不会在仓库留下 ``data/`` 或 ``logs/`` 文件。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.settings import Settings, load_settings
from src.observability.dashboard.services import config_service, data_service
from src.observability.dashboard.services.config_service import ComponentInfo, ConfigService
from src.observability.dashboard.services.data_service import DataService

pytestmark = pytest.mark.unit


@pytest.fixture()
def real_settings() -> Settings:
    """仓库真实的 ``config/settings.yaml`` 解析结果。

    Returns:
        已通过校验的 frozen Settings。

    Note:
        只读使用；需要变体时调用方用 ``dataclasses.replace`` 生成新对象。
    """
    return load_settings()


def _card_by_name(cards: list[ComponentInfo], name: str) -> ComponentInfo:
    """按名称从卡片列表中取出唯一卡片。

    Args:
        cards: ``get_component_cards()`` 的返回值。
        name: 卡片标题（如 ``"Reranker"``）。

    Returns:
        命中的卡片。

    Raises:
        AssertionError: 卡片不存在时（让测试失败信息更直观）。
    """
    matches = [card for card in cards if card.name == name]
    assert len(matches) == 1, f"expected exactly one {name!r} card, got {matches!r}"
    return matches[0]


def test_component_cards_have_fixed_order(real_settings: Settings) -> None:
    """卡片顺序固定为 LLM → Embedding → Vector Store → Retrieval → Reranker
    → Vision LLM → Ingestion（规格 11.2）。"""
    service = ConfigService(settings=real_settings)

    names = [card.name for card in service.get_component_cards()]

    assert names == [
        "LLM",
        "Embedding",
        "Vector Store",
        "Retrieval",
        "Reranker",
        "Vision LLM",
        "Ingestion",
    ]


def test_llm_and_embedding_cards_expose_provider_and_model(real_settings: Settings) -> None:
    """LLM / Embedding 卡片透出 provider、model 与关键 extra 字段。"""
    cards = ConfigService(settings=real_settings).get_component_cards()

    llm_card = _card_by_name(cards, "LLM")
    embedding_card = _card_by_name(cards, "Embedding")

    assert llm_card.provider == real_settings.llm.provider
    assert llm_card.model == real_settings.llm.model
    assert llm_card.extra["temperature"] == real_settings.llm.temperature
    assert llm_card.extra["max_tokens"] == real_settings.llm.max_tokens
    assert embedding_card.provider == real_settings.embedding.provider
    assert embedding_card.extra["dimensions"] == real_settings.embedding.dimensions


def test_vector_store_and_retrieval_cards(real_settings: Settings) -> None:
    """Vector Store 用 collection_name 当 model；Retrieval 固定展示 hybrid 组合。"""
    cards = ConfigService(settings=real_settings).get_component_cards()

    vector_card = _card_by_name(cards, "Vector Store")
    retrieval_card = _card_by_name(cards, "Retrieval")

    assert vector_card.provider == real_settings.vector_store.provider
    assert vector_card.model == real_settings.vector_store.collection_name
    assert retrieval_card.provider == "hybrid"
    assert retrieval_card.model == "dense + sparse + RRF"
    assert retrieval_card.extra["rrf_k"] == real_settings.retrieval.rrf_k


def test_disabled_reranker_shows_disabled(real_settings: Settings) -> None:
    """reranker 关闭时 provider/model 必须是 disabled / -，但卡片仍保留。"""
    settings = replace(
        real_settings,
        rerank=replace(real_settings.rerank, enabled=False),
    )

    card = _card_by_name(ConfigService(settings=settings).get_component_cards(), "Reranker")

    assert card.provider == "disabled"
    assert card.model == "-"
    assert card.extra["enabled"] is False


def test_enabled_reranker_shows_real_provider(real_settings: Settings) -> None:
    """reranker 启用时展示配置里的 provider/model 与 top_k。"""
    settings = replace(
        real_settings,
        rerank=replace(
            real_settings.rerank,
            enabled=True,
            provider="cross_encoder",
            model="fake-reranker",
            top_k=7,
        ),
    )

    card = _card_by_name(ConfigService(settings=settings).get_component_cards(), "Reranker")

    assert card.provider == "cross_encoder"
    assert card.model == "fake-reranker"
    assert card.extra == {"enabled": True, "top_k": 7}


def test_vision_card_only_when_enabled(real_settings: Settings) -> None:
    """Vision LLM 卡片仅在启用时出现；关闭或整段缺失时都不出卡片。"""
    assert real_settings.vision_llm is not None
    disabled = replace(real_settings, vision_llm=replace(real_settings.vision_llm, enabled=False))
    no_section = replace(real_settings, vision_llm=None)

    enabled_names = [c.name for c in ConfigService(settings=real_settings).get_component_cards()]
    disabled_names = [c.name for c in ConfigService(settings=disabled).get_component_cards()]
    missing_names = [c.name for c in ConfigService(settings=no_section).get_component_cards()]

    assert "Vision LLM" in enabled_names
    assert "Vision LLM" not in disabled_names
    assert "Vision LLM" not in missing_names


def test_ingestion_card_carries_splitter_and_chunk_params(real_settings: Settings) -> None:
    """Ingestion 卡片用 splitter 当 provider，model 中带 chunk_size。"""
    assert real_settings.ingestion is not None

    card = _card_by_name(
        ConfigService(settings=real_settings).get_component_cards(), "Ingestion"
    )

    assert card.provider == real_settings.ingestion.splitter
    assert card.model == f"chunk_size={real_settings.ingestion.chunk_size}"
    assert card.extra["chunk_overlap"] == real_settings.ingestion.chunk_overlap


def test_cards_are_cached(real_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """卡片列表带缓存：重复调用不重复读配置。"""
    calls: list[bool] = []

    def _fake_load() -> Settings:
        """记录一次配置加载。"""
        calls.append(True)
        return real_settings

    monkeypatch.setattr(config_service, "load_settings", _fake_load)
    service = ConfigService()

    first = service.get_component_cards()
    second = service.get_component_cards()

    assert first is second
    assert calls == [True]


def test_reload_keeps_injected_settings(
    real_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """注入 Settings 的实例 reload 后仍可用（不被磁盘加载覆盖）。"""

    def _boom() -> Settings:
        """模拟磁盘配置不可用。"""
        raise AssertionError("load_settings should not be called for injected settings")

    monkeypatch.setattr(config_service, "load_settings", _boom)
    service = ConfigService(settings=real_settings)
    first_names = [card.name for card in service.get_component_cards()]

    service.reload()
    second_names = [card.name for card in service.get_component_cards()]

    assert second_names == first_names


def test_reload_forces_lazy_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    """懒加载实例 reload 后丢弃 Settings 缓存，下次访问重新读盘。"""
    settings = load_settings()
    calls: list[bool] = []

    def _fake_load() -> Settings:
        """记录一次配置加载并返回真实配置。"""
        calls.append(True)
        return settings

    monkeypatch.setattr(config_service, "load_settings", _fake_load)
    service = ConfigService()

    service.get_component_cards()
    service.reload()
    service.get_component_cards()

    assert calls == [True, True]


def test_list_collections_falls_back_to_default(
    real_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chroma 枚举失败时返回 ``["default"]``，不抛异常。"""
    settings = replace(
        real_settings,
        vector_store=replace(
            real_settings.vector_store, persist_directory=str(Path("tmp-chroma"))
        ),
    )
    service = DataService(settings=settings)

    def _raise(_persist_directory: Path) -> Any:
        """模拟 chromadb 不可用。"""
        raise RuntimeError("chroma is unavailable")

    monkeypatch.setattr(service, "_get_chroma_client", _raise)

    assert service.list_collections() == ["default"]


def test_list_collections_sorted_and_deduplicated(
    real_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """枚举成功时去重并升序返回，空集合回退 ``["default"]``。"""
    service = DataService(settings=real_settings)
    fake_client = SimpleNamespace(
        list_collections=lambda: [
            SimpleNamespace(name="zeta"),
            SimpleNamespace(name="alpha"),
            "alpha",
        ]
    )
    monkeypatch.setattr(service, "_get_chroma_client", lambda _path: fake_client)

    assert service.list_collections() == ["alpha", "zeta"]

    empty_client = SimpleNamespace(list_collections=lambda: [])
    monkeypatch.setattr(service, "_get_chroma_client", lambda _path: empty_client)
    assert service.list_collections() == ["default"]


def test_reset_all_uses_tmp_paths_and_returns_summary(
    real_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """reset_all 在重定向后的临时目录完成六步清理并返回完整 summary。"""
    bm25_root = tmp_path / "bm25"
    images_root = tmp_path / "images"
    image_db = tmp_path / "image_index.db"
    integrity_db = tmp_path / "ingestion_history.db"
    traces_file = tmp_path / "traces.jsonl"
    for path in (image_db, integrity_db, traces_file):
        path.write_text("placeholder", encoding="utf-8")
    bm25_root.mkdir()
    images_root.mkdir()

    monkeypatch.setattr(data_service, "_BM25_ROOT", str(bm25_root))
    monkeypatch.setattr(data_service, "_IMAGES_ROOT", str(images_root))
    monkeypatch.setattr(data_service, "_IMAGE_DB", str(image_db))
    monkeypatch.setattr(data_service, "_INTEGRITY_DB", str(integrity_db))
    monkeypatch.setattr(data_service, "_TRACES_FILE", str(traces_file))

    settings = replace(
        real_settings,
        vector_store=replace(
            real_settings.vector_store,
            persist_directory=str(tmp_path / "chroma"),
        ),
    )
    service = DataService(settings=settings)

    class _FakeChromaClient:
        """只实现 reset_all 需要的两个方法。"""

        def __init__(self) -> None:
            """初始化删除记录。"""
            self.deleted: list[str] = []

        def list_collections(self) -> list[Any]:
            """返回两个待删除的集合。"""
            return [SimpleNamespace(name="alpha"), SimpleNamespace(name="beta")]

        def delete_collection(self, name: str) -> None:
            """记录被删除的集合名。"""
            self.deleted.append(name)

    fake_client = _FakeChromaClient()
    monkeypatch.setattr(service, "_get_chroma_client", lambda _path: fake_client)

    summary = service.reset_all()

    assert summary["collections_deleted"] == 2
    assert fake_client.deleted == ["alpha", "beta"]
    assert summary["bm25_cleared"] is True
    assert summary["images_cleared"] is True
    assert summary["ingestion_history_cleared"] is True
    assert summary["traces_cleared"] is True
    assert summary["errors"] == []
    # 重建的空目录存在，旧文件全部删除。
    assert bm25_root.is_dir()
    assert images_root.is_dir()
    assert not image_db.exists()
    assert not integrity_db.exists()
    assert not traces_file.exists()


def test_reset_all_reports_settings_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """配置加载失败时不抛异常，而是把原因写进 summary["errors"]。"""
    service = DataService()

    def _raise_settings() -> Settings:
        """模拟配置缺失。"""
        raise ValueError("settings unavailable")

    monkeypatch.setattr(data_service, "load_settings", _raise_settings)

    summary = service.reset_all()

    assert summary["collections_deleted"] == 0
    assert summary["bm25_cleared"] is False
    assert len(summary["errors"]) == 1
    assert summary["errors"][0].startswith("settings:")
