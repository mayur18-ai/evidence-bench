"""Run a paired development benchmark, keeping official test judgments sealed."""
import json
import math
import os
import platform
from datetime import datetime, timezone

import numpy as np
from .assets import CACHE, REV, ROOT, development
from .retrieval import B, DEPTH, K1, METHODS, RRF_K, Index


def metrics(ranked, relevant):
    if not relevant:
        raise ValueError("A query needs at least one relevant document")
    ranked = list(dict.fromkeys(ranked))
    discounts = [1 / math.log2(i + 2) for i in range(10)]
    dcg = sum(w for doc, w in zip(ranked, discounts) if doc in relevant)
    return {"ndcg": dcg / sum(discounts[:len(relevant)]),
            "recall": len(set(ranked[:5]) & relevant) / len(relevant),
            "rr": next((1 / i for i, doc in enumerate(ranked[:10], 1)
                        if doc in relevant), 0.0)}


def summarize(rows):
    summary = {}
    for name in METHODS:
        m = [row["metrics"][name] for row in rows]
        summary[name] = {k: float(np.mean([v[k] for v in m])) for k in ("ndcg", "recall", "rr")}
        summary[name]["p95"] = float(np.percentile([v["ms"] for v in m], 95))
    rng = np.random.default_rng(42)
    intervals = {}
    for name in ("dense", "fusion"):
        delta = np.array([r["metrics"][name]["ndcg"] - r["metrics"]["bm25"]["ndcg"]
                          for r in rows])
        draws = rng.choice(delta, size=(2000, len(delta))).mean(axis=1)
        intervals[name] = np.quantile(draws, [.025, .975]).tolist()
    return summary, intervals


def main():
    index = Index()
    cases = list(development())
    for _, query, _ in cases[:10]:
        index.search(query)
    rows, ranks = [], {}
    for qid, query, labels in cases:
        if not labels.issubset(index.docs):
            raise ValueError(f"Unknown ground truth document on {qid}")
        result, latency = index.search(query)
        scores = {}
        for name, ranking in result.items():
            scores[name] = metrics([doc for doc, _ in ranking], labels)
            scores[name]["ms"] = latency[name]
        rows.append({"id": qid, "query": query, "labels": sorted(labels), "metrics": scores})
        ranks[qid] = {m: pairs[:10] for m, pairs in result.items()}
    summary, intervals = summarize(rows)
    meta = {"dataset": "SciFact", "split": "train", "queries": len(rows),
            "documents": len(index.docs), "index": index.signature, "model": REV,
            "python": platform.python_version(), "cpu": platform.processor(),
            "platform": platform.system(), "utc": datetime.now(timezone.utc).isoformat(),
            "depth": DEPTH, "rrf_k": RRF_K, "k1": K1, "b": B}
    report = {"meta": meta, "summary": summary, "intervals": intervals, "rows": rows}
    tmp = CACHE / "run.tmp"
    tmp.write_text(json.dumps({"report": report, "ranks": ranks}), encoding="utf8")
    os.replace(tmp, CACHE / "run.json")
    public = {k: v for k, v in report.items() if k != "rows"}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "development.json").write_text(json.dumps(public, indent=2) + "\n")
    print(json.dumps(public, indent=2))


if __name__ == "__main__":
    main()
