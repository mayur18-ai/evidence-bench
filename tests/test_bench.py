import json
import math
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from bench.api import create_app
from bench.assets import CACHE
from bench.evaluate import metrics, summarize
from bench.retrieval import BM25, METHODS, fuse
from bench.wordpiece import WordPiece, words


def test_bm25_positive_idf_and_ties():
    bm = BM25({"c": ("one", "test"), "a": ("one", "test"), "b": ("two", "test")})
    hits = bm.search("one ONE")
    assert hits == bm.search("One!")
    assert [i for i, _ in hits] == ["c", "a"]
    assert hits[0][1] == pytest.approx(math.log(1 + 1.5 / 2.5))
    assert bm.search("absent") == []


def test_fusion_uses_ranks_not_scores():
    a = [("x", 999), ("z", 98)]
    b = [("y", 0.6), ("z", 0.1)]
    result = fuse(a, b)
    assert result[0] == ("z", 2 / 62)
    assert [i for i, _ in result] == ["z", "x", "y"]
    assert fuse(a, a, []) == fuse(a, a)
    assert fuse(a + a) == fuse(a)


def test_metrics_with_two_judgments():
    m = metrics(["a", "b", "b", "c"], {"b", "c"})
    assert m["ndcg"] == pytest.approx((1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3)))
    assert m["recall"] == 1
    assert m["rr"] == 0.5


def test_cutoffs_and_missing_judgments():
    m = metrics(list(range(11)), {5, 10})
    assert m["recall"] == 0
    assert m["ndcg"] == pytest.approx((1 / math.log2(7)) / (1 + 1 / math.log2(3)))
    assert metrics([], {"missing"})["ndcg"] == 0
    with pytest.raises(ValueError):
        metrics([1], set())


def test_bootstrap_is_paired():
    cases = [{"metrics": {k: {"ndcg": x, "recall": x, "rr": x, "ms": 1}
                          for k in METHODS}} for x in (1, 0, 0.5)]
    scores, ci = summarize(cases)
    assert scores["fusion"]["ndcg"] == 0.5
    assert ci["fusion"] == [0, 0]


def test_normalization():
    assert list(words("Café, TEST-2")) == ["cafe", ",", "test", "-", "2"]


@pytest.fixture
def client():
    def fake_load():
        index = SimpleNamespace(docs={"1": ("Title", "Body")}, signature="example",
                                search=lambda q, keyword_pct: ({"bm25": [("1", 0.9)]}, {"bm25": 1}))
        return index, {"report": {"rows": []}, "ranks": {"2": {"bm25": [("1", 1)]}}}
    with TestClient(create_app(fake_load)) as c:
        yield c


def test_search_and_catalog(client):
    assert client.get("/health").json()["documents"] == 1
    assert client.get("/v1/documents/1").json()["text"] == "Body"
    assert client.get("/v1/documents/2").status_code == 404
    assert client.get("/v1/runs/dev/2").json()["bm25"][0]["title"] == "Title"
    assert client.get("/v1/runs/dev/4").status_code == 404
    response = client.post("/v1/search", json={"query": "test", "k": 1})
    assert response.json()["hits"]["bm25"][0]["id"] == "1"
    assert client.post("/v1/search", content="a"*9000).status_code == 413


@pytest.mark.parametrize("bad", [{"query": ""}, {"query": " !! "}, {"query": "a"*513},
                                 {"query": "test", "k": 11}, {"query": "test", "k": 0},
                                 {"query": "test", "k": True}, {"query": "x", "raw": 1}])
def test_invalid_request(client, bad):
    assert client.post("/v1/search", json=bad).status_code == 422


@pytest.mark.skipif(not (CACHE / "tokenizer.json").exists(), reason="requires pinned vocabulary")
def test_reference_token_ids():
    tok = WordPiece()
    ids, mask = tok.batch(["Hello world!", "Hello"], 256)
    assert ids.tolist() == [[101, 7592, 2088, 999, 102], [101, 7592, 102, 0, 0]]
    assert mask[1].tolist() == [1, 1, 1, 0, 0]
    assert tok.batch(["Hello world!"], 3)[0].tolist() == [[101, 7592, 102]]
    assert tok.pieces("z"*101) == (100,)


@pytest.mark.skipif(not (CACHE / "run.json").exists(), reason="requires local benchmark")
def test_real_snapshot():
    from bench.api import load
    index, data = load()
    rows = data["report"]["rows"]
    assert len(rows) == len(data["ranks"]) == 809
    assert len(index.docs) == 5183
    for row in rows:
        for name in METHODS:
            pairs = data["ranks"][row["id"]][name]
            ids = [doc for doc, _ in pairs]
            assert len(ids) == len(set(ids))
            assert set(ids) <= index.docs.keys()
            actual = metrics(ids, set(row["labels"]))
            for key, value in actual.items():
                assert row["metrics"][name][key] == pytest.approx(value)
    scores, _ = summarize(rows)
    assert scores == data["report"]["summary"]
    live, _ = index.search(rows[0]["query"])
    for name in METHODS:
        expected = data["ranks"][rows[0]["id"]][name]
        assert [d for d, _ in live[name][:10]] == [d for d, _ in expected]
