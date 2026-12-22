"""Choose weights on grouped tuning data, compare fixed pipelines on validation."""
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from time import perf_counter

import numpy as np

from .assets import ROOT, CROSS_REV, development
from .evaluate import metrics
from .rerank import Reranker, SHORTLIST
from .retrieval import Index, blend

SEED = 42
WEIGHTS = tuple(range(0, 101, 10))
REPORT = ROOT / "results" / "experiment.json"


def grouped_split(cases):
    """Put entire connected components of query/relevant-paper pairs on one side."""
    parent = {qid: qid for qid, _, _ in cases}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for qid, _, labels in cases:
        for paper in sorted(labels):
            other = owner.setdefault(paper, qid)
            parent[root(qid)] = root(other)
    groups = defaultdict(list)
    for case in cases:
        groups[root(case[0])].append(case)
    shuffled = list(groups.values())
    random.Random(SEED).shuffle(shuffled)
    cut = len(shuffled) * 3 // 4
    return shuffled[:cut], shuffled[cut:]


def measure(pairs, labels):
    return metrics([key for key, _ in pairs[:10]], labels)


def tune(index, groups):
    grid = {pct: [] for pct in WEIGHTS}
    for group in groups:
        for _, query, labels in group:
            lists, _ = index.search(query)
            for pct in WEIGHTS:
                ranking = blend(lists["bm25"], lists["dense"], pct)
                grid[pct].append(measure(ranking, labels)["ndcg"])
    scores = {pct: float(np.mean(values)) for pct, values in grid.items()}
    selected = max(WEIGHTS, key=lambda pct: (scores[pct], -abs(pct-50)))
    return selected, scores


def run_case(index, reranker, query, pct):
    rankings, timings = index.search(query, keyword_pct=pct)
    rankings["weighted"] = rankings.pop("fusion")
    timings["weighted"] = timings.pop("fusion")
    start = perf_counter()
    rankings["rerank"] = reranker.rank(query, rankings["weighted"])
    timings["rerank"] = timings["weighted"] + (perf_counter() - start) * 1000
    start = perf_counter()
    rankings["fusion"] = blend(rankings["bm25"], rankings["dense"], 50)
    timings["fusion"] = timings["bm25"] + timings["dense"] + (perf_counter() - start) * 1000
    return rankings, timings


def compare(rows, left, right):
    diffs = defaultdict(list)
    for row in rows:
        values = row["scores"]
        diffs[row["group"]].append(values[left]["ndcg"] - values[right]["ndcg"])
    delta = np.array([d for group in diffs.values() for d in group])
    # Resample groups, then calculate the query-weighted difference in each draw.
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(diffs), size=(2000, len(diffs)))
    sums = np.array([sum(x) for x in diffs.values()])
    sizes = np.array([len(x) for x in diffs.values()])
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {"delta": float(delta.mean()), "interval": np.quantile(means, [.025, .975]).tolist(),
            "wins": int((delta > 0).sum()), "ties": int((delta == 0).sum()),
            "losses": int((delta < 0).sum())}


def main():
    index = Index()
    reranker = Reranker(index)
    train, validation = grouped_split(list(development()))
    pct, scores = tune(index, train)
    print(f"Selected {pct}% BM25 on {len(train)} tuning groups", flush=True)
    for group in train[:10]:
        run_case(index, reranker, group[0][1], pct)
    rows = []
    for group_id, group in enumerate(validation):
        for qid, query, labels in group:
            rankings, times = run_case(index, reranker, query, pct)
            values = {m: {**measure(pairs, labels), "ms": times[m]}
                      for m, pairs in rankings.items()}
            rows.append({"id": qid, "group": group_id, "scores": values})
    summary = {}
    for m in ("bm25", "dense", "fusion", "weighted", "rerank"):
        results = [row["scores"][m] for row in rows]
        summary[m] = {k: float(np.mean([v[k] for v in results])) for k in ("ndcg","rr","recall")}
        summary[m]["p95"] = float(np.percentile([v["ms"] for v in results], 95))
    report = {"index": index.signature, "model": CROSS_REV, "seed": SEED,
              "utc": datetime.now(timezone.utc).isoformat(), "shortlist": SHORTLIST,
              "tune_groups": len(train), "validation_groups": len(validation),
              "tune_count": sum(map(len, train)), "validation_count": len(rows),
              "grid": scores, "keyword_pct": pct, "summary": summary,
              "weight_effect": compare(rows, "weighted", "fusion"),
              "rerank_effect": compare(rows, "rerank", "weighted")}
    print(json.dumps(report, indent=2))
    report["rows"] = rows
    REPORT.parent.mkdir(exist_ok=True)
    tmp = REPORT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    tmp.replace(REPORT)


if __name__ == "__main__":
    main()
