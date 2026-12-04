"""集成测试：ChromaStore 跨实例持久化（模拟"另起进程"读取同一份数据）。

覆盖点（对应规格 8.5 与第 14 节存储布局）：

- store A 写入后，新建 store B（同一 persist 目录）能查到数据 —— 证明数据真的落盘，
  而不是留在进程内存里。
- upsert 幂等（同 id 覆盖写，计数不变）。
- ``get_by_ids`` 顺序对齐、未命中占位 ``{}``。

设计原则：
- 用 ``tmp_path`` 的 persist 目录，绝不碰仓库 ``data/db/chroma``。
- 用独立 collection 名，避免与其它测试共享状态。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from src.core.settings import load_settings
from src.libs.vector_store.chroma_store import ChromaStore

pytestmark = pytest.mark.integration

COLLECTION = "roundtrip"


def _store(tmp_path: Path) -> ChromaStore:
    """构造指向临时目录的 ChromaStore。

    Args:
        tmp_path: 临时目录。

    Returns:
        绑定 ``COLLECTION`` 的 store。

    Raises:
        无。

    Note:
        用 ``dataclasses.replace`` 改 persist 目录，保持其余配置真实。
    """
    settings = load_settings()
    patched = replace(
        settings,
        vector_store=replace(
            settings.vector_store,
            persist_directory=str(tmp_path / "chroma"),
            collection_name=COLLECTION,
        ),
    )
    return ChromaStore(patched, collection_name=COLLECTION)


def test_roundtrip_across_instances(tmp_path: Path) -> None:
    """A 写入 → B 读取：数据持久化，且分数/正文/metadata 正确。"""
    writer = _store(tmp_path)
    writer.upsert(
        [
            {
                "id": "vec_1",
                "vector": [1.0, 0.0, 0.0],
                "metadata": {"source_path": "doc.pdf", "text": "hello world", "chunk_id": "vec_1"},
            },
            {
                "id": "vec_2",
                "vector": [0.0, 1.0, 0.0],
                "metadata": {"source_path": "doc.pdf", "text": "second chunk", "chunk_id": "vec_2"},
            },
        ]
    )

    reader = _store(tmp_path)
    hits = reader.query([1.0, 0.0, 0.0], top_k=2)

    assert hits and hits[0]["id"] == "vec_1"
    assert hits[0]["text"] == "hello world"
    assert hits[0]["metadata"]["source_path"] == "doc.pdf"
    assert reader.get_collection_stats()["count"] == 2


def test_repeat_upsert_is_idempotent(tmp_path: Path) -> None:
    """同一批记录写两次，计数不变（Chroma upsert 按 id 覆盖）。"""
    store = _store(tmp_path)
    records = [
        {
            "id": "vec_dup",
            "vector": [0.5, 0.5],
            "metadata": {"source_path": "doc.pdf", "text": "same"},
        }
    ]

    store.upsert(records)
    store.upsert(records)

    assert store.get_collection_stats()["count"] == 1


def test_get_by_ids_preserves_order_and_placeholders(tmp_path: Path) -> None:
    """``get_by_ids`` 顺序与输入一致，未命中位置返回 ``{}``。"""
    store = _store(tmp_path)
    store.upsert(
        [
            {"id": "a", "vector": [1.0, 0.0], "metadata": {"source_path": "x", "text": "A"}},
            {"id": "b", "vector": [0.0, 1.0], "metadata": {"source_path": "x", "text": "B"}},
        ]
    )

    found = store.get_by_ids(["b", "missing", "a"])

    assert [item.get("id") for item in found] == ["b", None, "a"]
    assert found[1] == {}
