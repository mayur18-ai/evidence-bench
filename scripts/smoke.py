"""Check a running release over HTTP without third-party dependencies."""
import json
import os
from urllib.request import Request, urlopen

HOST = os.environ.get("BENCH_URL", "http://127.0.0.1:8765").rstrip("/")


def get(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    request = Request(HOST + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def main():
    assert get("/health") == {"ready": True, "documents": 5183}
    report = get("/v1/runs/dev")
    experiment = get("/v1/experiment")
    assert len(report["rows"]) == 809
    assert experiment["index"] == report["meta"]["index"]
    assert experiment["tune_count"] + experiment["validation_count"] == 809
    result = get("/v1/search", {"query": "Sleep and memory", "k": 10,
                               "keyword_pct": 70, "rerank": True})
    assert result["index"] == experiment["index"]
    hits = result["hits"]
    assert len(hits["rerank"]) == 10
    for hit in hits["rerank"]:
        assert hits["fusion"][hit["previous"] - 1]["id"] == hit["id"]
    assert get("/v1/documents/" + hits["rerank"][0]["id"])["title"]
    assert get("/v1/runs/dev/317")["bm25"][0]["id"] == "4506414"
    print("Ready. Both reports, reranking, retrieval and document lookup passed.")


if __name__ == "__main__":
    main()
