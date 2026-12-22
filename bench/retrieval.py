"""CPU retrieval with explicit, stable tie breaking and no label access."""
import json
import math
import re
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

from .assets import CACHE, REV, corpus, digest, verify
from .encoder import Encoder, MAX_TOKENS

METHODS = ("bm25", "dense", "fusion")
DEPTH, RRF_K = 100, 60
K1, B = 1.5, 0.75


def tokenize(text):
    return re.findall(r"[^\W_]+", text.casefold())


class BM25:
    """Inverted postings with positive Robertson IDF and unique query terms."""
    def __init__(self, docs):
        self.postings = {}
        raw = defaultdict(list)
        lengths = []
        for i, (title, body) in enumerate(docs.values()):
            terms = tokenize(title + " " + body)
            lengths.append(len(terms))
            for term, count in Counter(terms).items():
                raw[term].append((i, count))
        n = len(docs)
        norm = K1 * (1 - B + B * np.array(lengths) / max(np.mean(lengths), 1))
        for term, entries in raw.items():
            ids, tf = np.array(entries).T
            idf = math.log1p((n - len(ids) + 0.5) / (len(ids) + 0.5))
            self.postings[term] = ids, idf * tf * (K1 + 1) / (tf + norm[ids])
        self.ids = list(docs)

    def search(self, query, depth=DEPTH):
        scores = np.zeros(len(self.ids))
        for word in dict.fromkeys(tokenize(query)):
            if word in self.postings:
                idx, weight = self.postings[word]
                scores[idx] += weight
        order = np.argsort(-scores, kind="stable")[:depth]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]


def fuse(*lists, constant=RRF_K, weights=None):
    weights = (1.0,) * len(lists) if weights is None else weights
    if len(weights) != len(lists) or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Provide a finite, nonnegative weight per list")
    scores = defaultdict(float)
    for weight, ranking in zip(weights, lists):
        if weight == 0:
            continue
        seen = set()
        for doc_id, _ in ranking:
            if doc_id not in seen:
                seen.add(doc_id)
                scores[doc_id] += weight / (constant + len(seen))
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:DEPTH]


def blend(lexical, dense, keyword_pct):
    if not 0 <= keyword_pct <= 100:
        raise ValueError("Keyword percentage must be between 0 and 100")
    # Keep the original score scale at 50/50.
    return fuse(lexical, dense, weights=(keyword_pct / 50, (100 - keyword_pct) / 50))


class Index:
    def __init__(self):
        verify()
        self.docs = corpus()
        self.ids = list(self.docs)
        meta = json.loads((CACHE / "manifest.json").read_text())
        path = CACHE / "vectors.npy"
        if (meta["ids"] != self.ids or meta["revision"] != REV or
                meta["max_tokens"] != MAX_TOKENS or meta["sha256"] != digest(path)):
            raise RuntimeError("Incompatible index. Run python -m bench.prepare")
        self.signature = meta["sha256"]
        self.vectors = np.load(path, mmap_mode="r")
        if self.vectors.shape != (len(self.ids), 384):
            raise ValueError("Invalid embedding dimensions")
        self.lexical = BM25(self.docs)
        self.encoder = Encoder()

    def search(self, query, keyword_pct=50):
        t0 = perf_counter()
        lexical = self.lexical.search(query)
        t1 = perf_counter()
        vector = self.encoder.encode([query])[0]
        scores = np.einsum("ij,j->i", self.vectors, vector)
        dense = [(self.ids[i], float(scores[i]))
                 for i in np.argsort(-scores, kind="stable")[:DEPTH]]
        t2 = perf_counter()
        combined = blend(lexical, dense, keyword_pct)
        t3 = perf_counter()
        timings = {"bm25": (t1-t0)*1000, "dense": (t2-t1)*1000,
                   "fusion": (t3-t0)*1000}
        return dict(zip(METHODS, (lexical, dense, combined))), timings
