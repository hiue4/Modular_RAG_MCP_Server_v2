"""VectorStore 契约测试：对真实 ChromaStore 验证 upsert/query/get/delete/clear/stats。

为什么需要这个文件
------------------
``ChromaStore`` 是 DenseRetriever 与 SparseRetriever 的共同数据源，它的读出口径
（score 越高越相似、结果按 score 降序、get_by_ids 顺序严格对齐且未命中补 ``{}``）是
融合与引用生成的前提。这里用**真实 Chroma 实例 + 临时持久化目录**跑完整读写闭环，
而不是 mock 底层，从而把 Chroma 版本差异也纳入回归。

设计原则：
- 每个用例独立的 ``tmp_path/chroma``，绝不碰真实 ``data/db/chroma``。
- 只用固定三维向量与 cosine 度量，分数可手算，断言不依赖模型。
- metadata 清洗（list → 逗号串、None 丢弃、空 dict 占位）在真实入库后回读验证。
- 用例结束后主动 close 共享 client：Windows 上未释放的文件句柄会阻止 tmp_path 清理。

注意事项：
- Chroma 对 collection 名有 3–512 字符与字符集约束，fixture 使用 ``contract``。
- ``_CHROMA_CLIENTS`` 是模块级路径缓存，清理时统一 close 并清空，避免跨用例串库。
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from src.core.settings import load_settings
from src.libs.vector_store import chroma_store
from src.libs.vector_store.chroma_store import ChromaStore

pytestmark = pytest.mark.unit

COLLECTION = "contract"


@pytest.fixture(autouse=True)
def _release_chroma_clients(tmp_path: Path) -> Iterator[None]:
    """用例结束后释放本用例 tmp 目录下的共享 Chroma client。

    Args:
        tmp_path: pytest 提供的隔离目录；只清理其路径前缀下的 client，
            避免误关其它测试模块可能持有的连接。

    Yields:
        None（用例执行期间保持连接）。
    """
    yield
    prefix = str(tmp_path)
    for path, client in list(chroma_store._CHROMA_CLIENTS.items()):
        if not str(path).startswith(prefix):
            continue
        try:
            client.close()
        except Exception:  # noqa: BLE001 - 清理失败不应掩盖测试结果
            pass
        chroma_store._CHROMA_CLIENTS.pop(path, None)


@pytest.fixture()
def store(tmp_path: Path) -> ChromaStore:
    """构造绑定临时目录的真实 ChromaStore。

    Args:
        tmp_path: pytest 隔离目录。

    Returns:
        已绑定 ``contract`` collection 的实例。
    """
    base = load_settings()
    settings = replace(
        base,
        vector_store=replace(
            base.vector_store,
            provider="chroma",
            persist_directory=str(tmp_path / "chroma"),
            collection_name=COLLECTION,
        ),
    )
    return ChromaStore(settings)


def _record(
    record_id: str,
    vector: list[float],
    text: str,
    metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    """构造一条 upsert 记录。

    Args:
        record_id: 主键。
        vector: 稠密向量。
        text: 正文（写入 documents 列）。
        metadata: 额外元数据；``text`` 会被自动补入。

    Returns:
        符合 ``upsert`` 契约的字典。
    """
    payload: dict[str, object] = {"text": text}
    if metadata:
        payload.update(metadata)
    return {"id": record_id, "vector": vector, "metadata": payload}


def test_upsert_then_query_returns_scores_in_descending_order(store: ChromaStore) -> None:
    """验证契约：query 返回 id/score/metadata/text 四键，且按 score 降序。"""
    store.upsert(
        [
            _record("same", [1.0, 0.0, 0.0], "same"),
            _record("orthogonal", [0.0, 1.0, 0.0], "orthogonal"),
            _record("opposite", [-1.0, 0.0, 0.0], "opposite"),
        ]
    )

    hits = store.query([1.0, 0.0, 0.0], top_k=10)

    assert [hit["id"] for hit in hits] == ["same", "orthogonal", "opposite"]
    assert hits[0]["score"] == pytest.approx(1.0)
    assert hits[1]["score"] == pytest.approx(0.5)
    assert hits[2]["score"] == pytest.approx(0.0)
    assert hits == sorted(hits, key=lambda item: item["score"], reverse=True)
    for hit in hits:
        assert set(hit) == {"id", "score", "metadata", "text"}
    assert hits[0]["text"] == "same"


def test_query_respects_top_k_and_filters(store: ChromaStore) -> None:
    """验证契约：top_k 截断生效；filters 精确过滤且多字段用 $and 组合。"""
    store.upsert(
        [
            _record("a", [1.0, 0.0, 0.0], "a", {"collection": "col-a"}),
            _record("b", [0.9, 0.1, 0.0], "b", {"collection": "col-a"}),
            _record("c", [0.8, 0.2, 0.0], "c", {"collection": "col-b"}),
        ]
    )

    top_two = store.query([1.0, 0.0, 0.0], top_k=2)
    filtered = store.query([1.0, 0.0, 0.0], top_k=10, filters={"collection": "col-a"})
    multi = store.query(
        [1.0, 0.0, 0.0],
        top_k=10,
        filters={"collection": "col-a", "text": "b"},
    )

    assert len(top_two) == 2
    assert {hit["id"] for hit in filtered} == {"a", "b"}
    assert [hit["id"] for hit in multi] == ["b"]


def test_repeated_upsert_does_not_increase_count(store: ChromaStore) -> None:
    """验证契约：同 id 重复 upsert 覆盖写，collection 计数不变（幂等）。"""
    records = [
        _record("x", [1.0, 0.0, 0.0], "old text"),
        _record("y", [0.0, 1.0, 0.0], "other"),
    ]
    store.upsert(records)
    store.upsert(records)
    store.upsert([_record("x", [1.0, 0.0, 0.0], "new text"), records[1]])

    assert store.collection.count() == 2
    refreshed = store.get_by_ids(["x"])[0]
    assert refreshed["text"] == "new text"


def test_get_by_ids_preserves_order_and_uses_empty_dict_for_misses(
    store: ChromaStore,
) -> None:
    """验证契约：输出顺序严格等于输入顺序，未命中位置为 ``{}``。"""
    store.upsert(
        [
            _record("a", [1.0, 0.0, 0.0], "alpha"),
            _record("b", [0.0, 1.0, 0.0], "beta"),
        ]
    )

    rows = store.get_by_ids(["b", "missing-id", "a"])

    assert len(rows) == 3
    assert rows[0]["id"] == "b"
    assert rows[0]["text"] == "beta"
    assert rows[1] == {}
    assert rows[2]["id"] == "a"
    assert rows[2]["text"] == "alpha"
    assert set(rows[0]) == {"id", "text", "metadata"}


def test_delete_removes_records_and_clear_empties_collection(store: ChromaStore) -> None:
    """验证契约：delete 按 id 删除；clear 后计数归零且查询返回空列表。"""
    store.upsert(
        [
            _record("a", [1.0, 0.0, 0.0], "a"),
            _record("b", [0.0, 1.0, 0.0], "b"),
            _record("c", [0.0, 0.0, 1.0], "c"),
        ]
    )

    store.delete(["a", "b"])

    assert store.collection.count() == 1
    assert store.get_by_ids(["a", "b", "c"])[0] == {}
    assert store.get_by_ids(["a", "b", "c"])[1] == {}

    store.clear()

    assert store.collection.count() == 0
    assert store.query([1.0, 0.0, 0.0], top_k=5) == []


def test_get_collection_stats_reports_name_count_and_metadata(store: ChromaStore) -> None:
    """验证契约：stats 返回 count/name/metadata，metadata 记录 cosine 度量。"""
    store.upsert([_record("a", [1.0, 0.0, 0.0], "a")])

    stats = store.get_collection_stats()

    assert stats["count"] == 1
    assert stats["name"] == COLLECTION
    assert stats["metadata"]["hnsw:space"] == "cosine"


def test_metadata_is_sanitized_for_chroma(store: ChromaStore) -> None:
    """验证契约：list → 逗号串、None 丢弃、原生标量保留、空 metadata 用占位键。"""
    store.upsert(
        [
            {
                "id": "rich",
                "vector": [1.0, 0.0, 0.0],
                "metadata": {
                    "text": "rich",
                    "tags": ["rag", "mcp"],
                    "none_value": None,
                    "count": 3,
                    "ratio": 0.5,
                    "flag": True,
                },
            },
            {
                "id": "empty",
                "vector": [0.0, 1.0, 0.0],
                "metadata": {},
            },
        ]
    )

    rows = {row["id"]: row for row in store.get_by_ids(["rich", "empty"])}

    rich = rows["rich"]["metadata"]
    assert rich["tags"] == "rag,mcp"
    assert "none_value" not in rich
    assert rich["count"] == 3
    assert rich["ratio"] == 0.5
    assert rich["flag"] is True
    assert rows["empty"]["metadata"] == {"_placeholder": "true"}


def test_upsert_validation_rejects_bad_records(store: ChromaStore) -> None:
    """验证契约：空批次、缺 id、非法 vector 在写入前抛 ValueError。"""
    with pytest.raises(ValueError):
        store.upsert([])
    with pytest.raises(ValueError):
        store.upsert([{"id": "", "vector": [1.0]}])
    with pytest.raises(ValueError):
        store.upsert([{"id": "a", "vector": []}])
    with pytest.raises(ValueError):
        store.upsert([{"id": "a", "vector": [True]}])


def test_query_validation_rejects_bad_vector_and_top_k(store: ChromaStore) -> None:
    """验证契约：查询向量与 top_k 非法时抛 ValueError，不触达 Chroma。"""
    with pytest.raises(ValueError):
        store.query([])
    with pytest.raises(ValueError):
        store.query("not-a-vector")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.query([1.0], top_k=0)
    with pytest.raises(ValueError):
        store.query([1.0], top_k=True)  # type: ignore[arg-type]


def test_delete_rejects_empty_ids(store: ChromaStore) -> None:
    """验证契约：空删除列表是调用错误，抛 ValueError 而不是静默成功。"""
    with pytest.raises(ValueError):
        store.delete([])
