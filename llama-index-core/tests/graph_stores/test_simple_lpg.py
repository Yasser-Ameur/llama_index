import os
import tempfile

from llama_index.core.graph_stores.simple_labelled import SimplePropertyGraphStore
from llama_index.core.graph_stores.types import (
    EntityNode,
    Relation,
)
from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo


def test_add() -> None:
    g = SimplePropertyGraphStore()

    e1 = EntityNode(name="e1")
    e2 = EntityNode(name="e2")
    r = Relation(label="r", source_id=e1.id, target_id=e2.id)

    g.upsert_nodes([e1, e2])
    g.upsert_relations([r])

    assert len(g.graph.get_triplets()) == 1


def test_delete() -> None:
    g = SimplePropertyGraphStore()

    e1 = EntityNode(name="e1")
    e2 = EntityNode(name="e2")
    r = Relation(label="r", source_id=e1.id, target_id=e2.id)

    g.upsert_nodes([e1, e2])
    g.upsert_relations([r])
    g.delete(ids=[e1.id])

    assert len(g.graph.get_triplets()) == 0


def test_get() -> None:
    g = SimplePropertyGraphStore()

    e1 = EntityNode(name="e1")
    e2 = EntityNode(name="e2", properties={"key": "value"})
    r = Relation(label="r", source_id=e1.id, target_id=e2.id)

    g.upsert_nodes([e1, e2])
    g.upsert_relations([r])

    assert g.get_triplets() == []
    assert g.get_triplets(entity_names=["e1"]) == [(e1, r, e2)]
    assert g.get_triplets(entity_names=["e2"]) == [(e1, r, e2)]
    assert g.get_triplets(relation_names=["r"]) == [(e1, r, e2)]
    assert g.get_triplets(properties={"key": "value"}) == [(e1, r, e2)]


def test_add_node() -> None:
    g = SimplePropertyGraphStore()

    n1 = TextNode(id_="n1", text="n1")
    n2 = TextNode(id_="n2", text="n2")

    g.upsert_llama_nodes([n1, n2])

    assert len(g.graph.get_all_nodes()) == 2


def test_delete_node_by_node_ids() -> None:
    g = SimplePropertyGraphStore()

    n1 = TextNode(id_="n1", text="n1")
    n2 = TextNode(id_="n2", text="n2")

    g.upsert_llama_nodes([n1, n2])
    g.delete_llama_nodes(node_ids=["n1"])

    assert len(g.graph.get_all_nodes()) == 1


def test_delete_node_by_ref_doc_ids() -> None:
    g = SimplePropertyGraphStore()

    n1 = TextNode(
        id_="n1",
        text="n1",
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="n2")},
    )
    n2 = TextNode(id_="n2", text="n2")

    g.upsert_llama_nodes([n1, n2])
    g.delete_llama_nodes(ref_doc_ids=["n2"])

    assert len(g.graph.get_all_nodes()) == 0

    g = SimplePropertyGraphStore()

    n1 = TextNode(
        id_="n1",
        text="n1",
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="n3")},
    )
    n2 = TextNode(id_="n2", text="n2")

    g.upsert_llama_nodes([n1, n2])
    g.delete_llama_nodes(ref_doc_ids=["n3"])

    assert len(g.graph.get_all_nodes()) == 1


def test_get_nodes() -> None:
    g = SimplePropertyGraphStore()

    n1 = TextNode(id_="n1", text="n1")
    n2 = TextNode(id_="n2", text="n2")

    g.upsert_llama_nodes([n1, n2])

    assert g.get_llama_nodes(["n1", "n2"]) == [n1, n2]


def test_persist_utf8_round_trip() -> None:
    """Test that persist/load works with non-ASCII characters (issue #21109)."""
    g = SimplePropertyGraphStore()

    # Use Chinese, Japanese, and special Unicode characters
    e1 = EntityNode(name="定义图", properties={"desc": "中文描述"})
    e2 = EntityNode(name="テスト", properties={"desc": "日本語の説明"})
    e3 = EntityNode(name="émojis_✨🚀", properties={"desc": "spëcîal ♠♣♥♦"})
    r1 = Relation(label="关系", source_id=e1.id, target_id=e2.id)
    r2 = Relation(label="リンク", source_id=e2.id, target_id=e3.id)

    g.upsert_nodes([e1, e2, e3])
    g.upsert_relations([r1, r2])

    with tempfile.TemporaryDirectory() as tmpdir:
        persist_path = os.path.join(tmpdir, "test_graph.json")
        g.persist(persist_path)

        loaded = SimplePropertyGraphStore.from_persist_path(persist_path)

    assert len(loaded.graph.get_triplets()) == 2
    assert len(loaded.graph.get_all_nodes()) == 3

    loaded_nodes = {n.id: n for n in loaded.get(ids=[e1.id, e2.id, e3.id])}
    assert loaded_nodes[e1.id].name == "定义图"
    assert loaded_nodes[e2.id].name == "テスト"
    assert loaded_nodes[e3.id].name == "émojis_✨🚀"


def _filter_store() -> SimplePropertyGraphStore:
    g = SimplePropertyGraphStore()
    g.upsert_nodes(
        [
            EntityNode(name="a1", properties={"ref_doc_id": "doc1", "lang": "en"}),
            EntityNode(name="a2", properties={"ref_doc_id": "doc1", "lang": "fr"}),
            EntityNode(name="b1", properties={"ref_doc_id": "doc2", "lang": "en"}),
            EntityNode(name="c1", properties={"ref_doc_id": "doc1"}),
            EntityNode(name="d1", properties={"ref_doc_id": "doc3"}),
        ]
    )
    g.upsert_relations(
        [
            Relation(label="r", source_id="a1", target_id="a2"),
            Relation(label="r", source_id="b1", target_id="c1"),
            Relation(
                label="r",
                source_id="d1",
                target_id="b1",
                properties={"ref_doc_id": "doc1"},
            ),
        ]
    )
    return g


def test_get_with_properties_requires_every_key() -> None:
    g = _filter_store()

    assert [n.id for n in g.get(properties={"lang": "en"})] == ["a1", "b1"]
    assert [n.id for n in g.get(properties={"ref_doc_id": "doc1", "lang": "en"})] == [
        "a1"
    ]
    assert g.get(properties={"ref_doc_id": "doc2", "lang": "fr"}) == []
    assert g.get(properties={"lang": "en", "other": "x"}) == []


def test_get_triplets_with_properties_requires_every_key_on_one_part() -> None:
    g = _filter_store()

    def pairs(properties: dict) -> list:
        return sorted((t[0].id, t[2].id) for t in g.get_triplets(properties=properties))

    # a single key still matches on any part, relation properties included
    assert pairs({"ref_doc_id": "doc1"}) == [("a1", "a2"), ("b1", "c1"), ("d1", "b1")]
    # (b1, c1) and (d1, b1) match each key, but only on different parts
    assert pairs({"ref_doc_id": "doc1", "lang": "en"}) == [("a1", "a2")]
    assert pairs({"ref_doc_id": "doc2", "lang": "fr"}) == []


def test_delete_with_properties_requires_every_key() -> None:
    g = _filter_store()

    g.delete(properties={"ref_doc_id": "doc1", "lang": "en"})

    # unrelated nodes and triplets are kept
    remaining = {n.id for n in g.get()}
    assert {"b1", "c1", "d1"} <= remaining
    assert ("b1", "r", "c1") in g.graph.triplets
    assert ("d1", "r", "b1") in g.graph.triplets
    assert "a1" not in remaining
