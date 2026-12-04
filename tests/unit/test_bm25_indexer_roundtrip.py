"""``BM25Indexer`` 的往返与幂等测试（规格 9.6.2）。

覆盖点：

- ``build`` → ``query`` 的分数降序、词项命中、大小写不敏感。
- ``remove_document`` 按 ``chunk_id`` 前缀删除并重算统计。
- JSON 落盘结构与 ``load`` 往返；原子写不残留 ``.tmp``。
- ``add_documents`` 增量追加保留旧文档。
- 构造参数、``index_path``、``build`` 输入与 ``query`` 参数的非法值校验。

设计原则：

- 索引目录一律 ``tmp_path``，不碰仓库真实 ``data/``。
- 分数只断言"降序/相对大小"，不断言具体浮点值（公式实现的微小差异不该让测试变脆）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ingestion.storage.bm25_indexer import BM25Indexer

pytestmark = pytest.mark.unit

# 三个文档各含一个互不相同的词：保证 IDF 为正且打分差异只来自 tf/长度归一化。
SAMPLE_STATS: list[dict[str, object]] = [
    {
        "chunk_id": "doc_a_0000_aaaaaaaa",
        "term_frequencies": {"apple": 2},
        "doc_length": 2,
    },
    {
        "chunk_id": "doc_b_0000_bbbbbbbb",
        "term_frequencies": {"banana": 1},
        "doc_length": 1,
    },
    {
        "chunk_id": "doc_c_0000_cccccccc",
        "term_frequencies": {"cherry": 3},
        "doc_length": 3,
    },
]


@pytest.fixture()
def indexer(tmp_path: Path) -> BM25Indexer:
    """构造一个已 ``build`` 好样例索引的 indexer。

    Args:
        tmp_path: pytest 临时目录。

    Returns:
        已加载 ``demo`` collection 的 BM25Indexer。
    """
    instance = BM25Indexer(index_dir=tmp_path)
    instance.build(SAMPLE_STATS, collection="demo")
    return instance


def test_build_then_query_returns_descending_scores(indexer: BM25Indexer) -> None:
    """多词查询结果必须按 BM25 分数降序（apple 的 tf/长度权重高于 banana）。"""
    results = indexer.query(["banana", "apple"], top_k=10)

    assert [item["chunk_id"] for item in results] == [
        "doc_a_0000_aaaaaaaa",
        "doc_b_0000_bbbbbbbb",
    ]
    scores = [item["score"] for item in results]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[1] > 0.0


def test_query_hits_only_documents_containing_term(indexer: BM25Indexer) -> None:
    """单词查询只返回包含该词的文档。"""
    results = indexer.query(["cherry"])

    assert len(results) == 1
    assert results[0]["chunk_id"] == "doc_c_0000_cccccccc"
    assert results[0]["score"] > 0.0


def test_query_is_case_insensitive_and_ignores_blank_terms(indexer: BM25Indexer) -> None:
    """查询词统一小写，空词被忽略；全空查询返回空列表。"""
    assert indexer.query(["APPLE"]) == indexer.query(["apple"])
    assert indexer.query(["   ", ""]) == []


def test_query_unknown_term_returns_empty(indexer: BM25Indexer) -> None:
    """未收录的词返回空列表而不是异常。"""
    assert indexer.query(["not-in-corpus"]) == []


def test_query_requires_loaded_index(tmp_path: Path) -> None:
    """未 load/build 时查询必须显式报错，避免掩盖"忘了加载"。"""
    instance = BM25Indexer(index_dir=tmp_path)

    with pytest.raises(ValueError, match="not loaded"):
        instance.query(["apple"])


def test_query_rejects_non_positive_top_k(indexer: BM25Indexer) -> None:
    """top_k <= 0 必须 ValueError。"""
    with pytest.raises(ValueError, match="top_k must be positive"):
        indexer.query(["apple"], top_k=0)

    with pytest.raises(ValueError, match="top_k must be positive"):
        indexer.query(["apple"], top_k=-5)


def test_remove_document_deletes_postings_and_recomputes(indexer: BM25Indexer) -> None:
    """删除一个文档后其词项不可再命中，剩余文档统计被重算。"""
    removed = indexer.remove_document("doc_a", collection="demo")

    assert removed is True
    assert indexer.query(["apple"]) == []
    assert indexer._metadata["num_docs"] == 2  # noqa: SLF001 - 验证统计重算
    assert indexer._metadata["avg_doc_length"] == 2.0  # noqa: SLF001
    assert indexer.remove_document("doc_a", collection="demo") is False


def test_remove_unknown_prefix_returns_false(indexer: BM25Indexer) -> None:
    """没有匹配前缀时返回 False 且不改索引。"""
    assert indexer.remove_document("does-not-exist", collection="demo") is False
    assert indexer.query(["apple"])


def test_build_writes_atomic_json_without_tmp_residue(indexer: BM25Indexer, tmp_path: Path) -> None:
    """落盘后只有目标 JSON，没有 ``.tmp`` 残留，结构符合规格。"""
    index_path = indexer.index_path("demo")

    assert index_path.is_file()
    assert [path.name for path in tmp_path.iterdir()] == ["demo_bm25.json"]
    assert not list(tmp_path.glob("*.tmp"))

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert payload["metadata"]["collection"] == "demo"
    assert payload["metadata"]["num_docs"] == 3
    assert payload["metadata"]["total_terms"] == 6
    assert set(payload["index"]) == {"apple", "banana", "cherry"}
    apple_entry = payload["index"]["apple"]
    assert set(apple_entry) == {"idf", "df", "postings"}
    assert apple_entry["df"] == 1
    assert apple_entry["postings"] == [
        {"chunk_id": "doc_a_0000_aaaaaaaa", "tf": 2, "doc_length": 2}
    ]


def test_load_roundtrip_restores_query_behavior(tmp_path: Path) -> None:
    """新实例从磁盘 load 后查询结果与原实例一致。"""
    original = BM25Indexer(index_dir=tmp_path)
    original.build(SAMPLE_STATS, collection="demo")
    expected = original.query(["banana", "apple"])

    reloaded = BM25Indexer(index_dir=tmp_path)

    assert reloaded.load("demo") is True
    assert reloaded.query(["banana", "apple"]) == expected


def test_load_missing_collection_returns_false(tmp_path: Path) -> None:
    """文件不存在时 load 返回 False（pipeline 从零开始建索引）。"""
    assert BM25Indexer(index_dir=tmp_path).load("absent") is False


def test_add_documents_preserves_existing_documents(indexer: BM25Indexer) -> None:
    """增量追加后旧文档仍可命中，num_docs 与新语料一致。"""
    indexer.add_documents(
        [
            {
                "chunk_id": "doc_d_0000_dddddddd",
                "term_frequencies": {"apple": 1, "delta": 2},
                "doc_length": 3,
            }
        ],
        collection="demo",
    )

    assert indexer.query(["banana"])
    assert indexer._metadata["num_docs"] == 4  # noqa: SLF001
    apple_hits = {item["chunk_id"] for item in indexer.query(["apple"])}
    assert apple_hits == {"doc_a_0000_aaaaaaaa", "doc_d_0000_dddddddd"}


def test_add_documents_with_doc_id_replaces_old_prefix(indexer: BM25Indexer) -> None:
    """传入 doc_id 时先移除同前缀旧 postings，再写入新版本。"""
    indexer.add_documents(
        [
            {
                "chunk_id": "doc_a_0000_new00000",
                "term_frequencies": {"apricot": 2},
                "doc_length": 2,
            }
        ],
        collection="demo",
        doc_id="doc_a",
    )

    assert indexer.query(["apple"]) == []
    assert indexer.query(["apricot"])[0]["chunk_id"] == "doc_a_0000_new00000"
    assert indexer._metadata["num_docs"] == 3  # noqa: SLF001


def test_add_documents_with_empty_input_is_noop(tmp_path: Path) -> None:
    """空增量直接返回，不创建/不触碰索引文件。"""
    instance = BM25Indexer(index_dir=tmp_path)

    instance.add_documents([], collection="demo")

    assert instance.index_path("demo").exists() is False


def test_constructor_validates_k1_and_b(tmp_path: Path) -> None:
    """k1 <= 0 或 b 超出 [0, 1] 必须 ValueError。"""
    with pytest.raises(ValueError, match="k1 must be > 0"):
        BM25Indexer(index_dir=tmp_path, k1=0)

    with pytest.raises(ValueError, match="b must be within"):
        BM25Indexer(index_dir=tmp_path, b=-0.1)

    with pytest.raises(ValueError, match="b must be within"):
        BM25Indexer(index_dir=tmp_path, b=1.1)


def test_index_path_validates_collection_name(tmp_path: Path) -> None:
    """collection 为空或非字符串时拒绝拼接路径（防路径穿越）。"""
    indexer = BM25Indexer(index_dir=tmp_path)

    with pytest.raises(ValueError, match="non-empty string"):
        indexer.index_path("")

    with pytest.raises(ValueError, match="non-empty string"):
        indexer.index_path(123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_stats",
    [
        {"chunk_id": "a", "term_frequencies": {}, "doc_length": 0},
        [{"chunk_id": "", "term_frequencies": {}, "doc_length": 0}],
        [{"chunk_id": "a", "doc_length": 0}],
        [{"chunk_id": "a", "term_frequencies": {"x": -1}, "doc_length": 1}],
        [{"chunk_id": "a", "term_frequencies": {}, "doc_length": -1}],
        [{"chunk_id": "a", "term_frequencies": {}, "doc_length": True}],
    ],
)
def test_build_rejects_invalid_term_stats(tmp_path: Path, bad_stats: object) -> None:
    """输入结构/取值非法时 build 必须 ValueError，且不落盘半份索引。"""
    instance = BM25Indexer(index_dir=tmp_path)

    with pytest.raises(ValueError, match="BM25"):
        instance.build(bad_stats, collection="demo")  # type: ignore[arg-type]

    assert instance.index_path("demo").exists() is False


def test_empty_build_produces_queryable_empty_index(tmp_path: Path) -> None:
    """允许构建空索引；查询返回空列表且不因 avg=0 除零。"""
    instance = BM25Indexer(index_dir=tmp_path)

    instance.build([], collection="empty")

    assert instance.query(["anything"]) == []
    assert instance.index_path("empty").is_file()
    payload = json.loads(instance.index_path("empty").read_text(encoding="utf-8"))
    assert payload["metadata"]["num_docs"] == 0
    assert payload["index"] == {}


def test_rebuild_is_alias_of_build(tmp_path: Path) -> None:
    """``rebuild`` 必须整体替换为给定全量统计。"""
    instance = BM25Indexer(index_dir=tmp_path)
    instance.build(SAMPLE_STATS, collection="demo")

    instance.rebuild(
        [{"chunk_id": "only_0000_xxxx", "term_frequencies": {"zebra": 1}, "doc_length": 1}],
        collection="demo",
    )

    assert instance.query(["apple"]) == []
    assert instance.query(["zebra"])[0]["chunk_id"] == "only_0000_xxxx"
