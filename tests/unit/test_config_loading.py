"""配置加载与校验的单元测试。

覆盖点（对应规格 4.2 与验收 V11/V12）：

- ``load_settings`` 能读出仓库里真实的 ``config/settings.yaml``。
- 缺字段 / 类型不符 / 文件不存在 → ``SettingsError``，且错误信息带字段全路径。
- frozen dataclass 不可被运行期篡改。
- ``resolve_path`` 与 CWD 无关。
- 可选段（vision_llm / ingestion）缺省为 None。

设计原则：
- 不 mock 文件系统：用 ``tmp_path`` 写真实临时 yaml，验证的是真实加载路径。
- 每个用例只断言"一个契约"，失败时定位明确。
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from src.core.settings import (
    REPO_ROOT,
    Settings,
    SettingsError,
    load_settings,
    resolve_path,
    validate_settings,
)


def _minimal_settings_dict() -> dict:
    """构造一份"刚好合法"的配置 dict（供各用例做局部破坏）。

    Returns:
        含全部必填段的嵌套 dict；不含可选的 vision_llm / ingestion。

    Note:
        这里刻意重复一遍 yaml 结构而不是读 config/settings.yaml：配置回归测试要能
        在"仓库配置被改坏"时独立通过，否则它只是在测文件而不是测代码。
    """
    return {
        "llm": {
            "provider": "deepseek",
            "model": "deepseek-flash",
            "temperature": 0.0,
            "max_tokens": 4096,
        },
        "embedding": {
            "provider": "openai",
            "model": "BAAI/bge-m3",
            "dimensions": 1024,
            "base_url": "https://api.siliconflow.cn/v1",
        },
        "vector_store": {
            "provider": "chroma",
            "persist_directory": "./data/db/chroma",
            "collection_name": "knowledge_hub",
        },
        "retrieval": {
            "dense_top_k": 20,
            "sparse_top_k": 20,
            "fusion_top_k": 10,
            "rrf_k": 60,
        },
        "rerank": {
            "enabled": False,
            "provider": "none",
            "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "top_k": 5,
        },
        "evaluation": {
            "enabled": False,
            "provider": "custom",
            "metrics": ["hit_rate", "mrr"],
        },
        "observability": {
            "log_level": "INFO",
            "trace_enabled": True,
            "trace_file": "./logs/traces.jsonl",
            "structured_logging": True,
        },
    }


def test_load_real_settings_file() -> None:
    """仓库自带的 config/settings.yaml 必须能被加载成完整 Settings。"""
    settings = load_settings()

    # 断言关键取值，任何一处拼错都会让这条测试先红。
    assert isinstance(settings, Settings)
    assert settings.llm.provider == "deepseek"
    assert settings.embedding.dimensions == 1024
    assert settings.retrieval.rrf_k == 60
    assert settings.vision_llm is not None and settings.vision_llm.enabled is True
    assert settings.ingestion is not None and settings.ingestion.chunk_size == 1000


def test_from_dict_roundtrip_minimal() -> None:
    """最小合法 dict 能构造 Settings，且可选段缺省为 None。"""
    settings = Settings.from_dict(_minimal_settings_dict())

    assert settings.llm.max_tokens == 4096
    # 规格 4.2：yaml 中缺省 vision_llm / ingestion 段时，对应字段必须是 None。
    assert settings.vision_llm is None
    assert settings.ingestion is None


def test_missing_required_field_reports_full_path() -> None:
    """缺 llm.provider 时报错信息必须含字段全路径。"""
    data = _minimal_settings_dict()
    del data["llm"]["provider"]

    with pytest.raises(SettingsError) as excinfo:
        Settings.from_dict(data)

    assert "llm.provider" in str(excinfo.value)


def test_invalid_type_reports_field_and_type() -> None:
    """类型不符（max_tokens 写成字符串）必须报出字段名与期望类型。"""
    data = _minimal_settings_dict()
    data["llm"]["max_tokens"] = "4096"

    with pytest.raises(SettingsError) as excinfo:
        Settings.from_dict(data)

    message = str(excinfo.value)
    assert "llm.max_tokens" in message
    assert "int" in message


def test_bool_is_not_accepted_as_int() -> None:
    """bool 是 int 的子类，配置校验必须显式拒绝（防 `top_k: true` 这类笔误）。"""
    data = _minimal_settings_dict()
    data["retrieval"]["dense_top_k"] = True

    with pytest.raises(SettingsError):
        Settings.from_dict(data)


def test_missing_section_reports_section_path() -> None:
    """整个段落缺失时报出段名，而不是在内部某个 get 处炸 AttributeError。"""
    data = _minimal_settings_dict()
    del data["embedding"]

    with pytest.raises(SettingsError) as excinfo:
        Settings.from_dict(data)

    assert "embedding" in str(excinfo.value)


def test_load_settings_missing_file(tmp_path) -> None:
    """不存在的配置文件 → SettingsError，信息含路径。"""
    missing = tmp_path / "nope.yaml"

    with pytest.raises(SettingsError) as excinfo:
        load_settings(missing)

    assert "Settings file not found" in str(excinfo.value)


def test_load_settings_invalid_yaml(tmp_path) -> None:
    """YAML 语法错误 → SettingsError（而不是把 yaml 的异常直接漏给调用方）。"""
    broken = tmp_path / "broken.yaml"
    broken.write_text("llm: [unclosed\n", encoding="utf-8")

    with pytest.raises(SettingsError):
        load_settings(broken)


def test_settings_are_frozen() -> None:
    """frozen：任何运行期赋值都必须抛 FrozenInstanceError。"""
    settings = load_settings()

    with pytest.raises(FrozenInstanceError):
        settings.llm.provider = "openai"  # type: ignore[misc]


def test_chunk_overlap_must_be_smaller_than_size() -> None:
    """ingestion 取值校验：overlap >= size 必须被拒绝。"""
    data = _minimal_settings_dict()
    data["ingestion"] = {
        "chunk_size": 100,
        "chunk_overlap": 100,
        "splitter": "recursive",
        "batch_size": 10,
    }

    with pytest.raises(SettingsError) as excinfo:
        Settings.from_dict(data)

    assert "chunk_overlap" in str(excinfo.value)


def test_validate_rejects_zero_dimensions() -> None:
    """dimensions <= 0 在二次校验中被拒绝。"""
    settings = load_settings()
    from dataclasses import replace

    broken = replace(settings, embedding=replace(settings.embedding, dimensions=0))

    with pytest.raises(SettingsError):
        validate_settings(broken)


def test_resolve_path_is_cwd_independent(monkeypatch, tmp_path) -> None:
    """相对路径必须锚定仓库根，而不是当前工作目录。"""
    monkeypatch.chdir(tmp_path)

    resolved = resolve_path("./data/db/chroma")

    assert resolved.is_absolute()
    assert resolved == (REPO_ROOT / "data" / "db" / "chroma").resolve()


def test_resolve_path_keeps_absolute_paths(tmp_path) -> None:
    """绝对路径原样规范化返回（不重复拼接仓库根）。"""
    absolute = tmp_path / "somewhere" / "file.txt"

    assert resolve_path(absolute) == absolute.resolve()
