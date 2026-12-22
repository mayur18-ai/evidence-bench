import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from bench.api import create_app
from bench.assets import CACHE
from bench.experiment import REPORT, compare, grouped_split
from bench.retrieval import blend, fuse
from bench.wordpiece import WordPiece


def test_fusion_is_backward_compatible_and_has_exact_endpoints():
    keyword = [("a", 1000), ("b", 2)]
    dense = [("b", .75), ("c", .3)]
    assert blend(keyword, dense, 50) == fuse(keyword, dense)
    assert [i for i, _ in blend(keyword, dense, 0)] == ["b", "c"]
    assert [i for i, _ in blend(keyword, dense, 100)] == ["a", "b"]
    assert blend([], dense, 100) == []
    with pytest.raises(ValueError):
        blend(keyword, dense, 101)
    with pytest.raises(ValueError):
        fuse(dense, weights=[float("nan")])


def test_grouping_is_transitive_and_repeatable():
    cases = [("a", "", {"1"}), ("b", "", {"2"}), ("c", "", {"1", "2"})]
    cases.extend((str(i), "", {str(i)}) for i in range(3, 12))
    train, val = grouped_split(cases)
    assert (train, val) == grouped_split(cases)
    assert any({c[0] for c in g} == {"a", "b", "c"} for g in train+val)
    assert not {k for g in train for _, _, y in g for k in y}.intersection(
        k for g in val for _, _, y in g for k in y)


def test_cluster_comparison_weights_queries():
    data = [{"group": g, "scores": {"x": {"ndcg": a}, "y": {"ndcg": b}}}
            for g, a, b in [(0,1,0), (0,.5,.5), (1,0,.25)]]
    d = compare(data, "x", "y")
    assert d["delta"] == pytest.approx(.25)
    assert d["wins"] == d["losses"] == d["ties"] == 1
    assert d["interval"] == pytest.approx([-.25,.5])


def test_validation_and_rank_movements():
    def search(query, keyword_pct):
        return {"fusion": [("1", .1), ("2", .05)]}, {"fusion": .5}
    fake = SimpleNamespace(search=search, signature="test",
                           docs={"1": ("title",""), "2": ("second","")},
                           reranker=SimpleNamespace(rank=lambda q, pairs: pairs[::-1]))
    with TestClient(create_app(lambda: (fake, {}))) as client:
        for bad in [-10, 101, True, "20", 1.2]:
            assert client.post("/v1/search", json={"query":"x", "keyword_pct":bad}).status_code==422
        assert client.get("/v1/experiment").status_code == 503
        data = client.post("/v1/search", json={"query":"test", "k":1, "rerank":True}).json()
        assert data["hits"]["rerank"][0]["previous"] == 2
        assert data["hits"]["fusion"][0]["id"] == "1"


@pytest.mark.skipif(not (CACHE / "tokenizer.json").exists(), reason="needs local vocabulary")
def test_query_document_segments():
    batch = WordPiece().pairs("Hello", ["world!", "world"], 6)
    assert batch["input_ids"].tolist() == [[101,7592,102,2088,999,102],[101,7592,102,2088,102,0]]
    assert batch["token_type_ids"].tolist() == [[0,0,0,1,1,1],[0,0,0,1,1,0]]
    assert batch["attention_mask"][1].tolist() == [1,1,1,1,1,0]


def test_saved_comparison():
    report = json.loads(REPORT.read_text())
    assert report["tune_count"] + report["validation_count"] == 809
    assert len({r["id"] for r in report["rows"]}) == report["validation_count"]
    assert report["grid"][str(report["keyword_pct"])] == max(report["grid"].values())
    for left,right,key in [("weighted","fusion","weight_effect"),("rerank","weighted","rerank_effect")]:
        assert compare(report["rows"], left, right) == report[key]
