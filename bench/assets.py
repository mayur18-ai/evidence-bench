"""Fetch pinned inputs. Never fetch anything on a search request."""
import csv
import hashlib
import io
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REV}"
CROSS_REV = "1b5cd67b15209f24824c50370e0397743aa9b787"
ASSETS = {
    "reranker.onnx": (
        f"https://huggingface.co/cross-encoder/ms-marco-MiniLM-L2-v2/resolve/{CROSS_REV}/onnx/model_quint8_avx2.onnx",
        "2c7f4c682cf9320acb3748c619b2e21d24ef460e2f96b98b0ab6b190c5eb2ca9"),
    "scifact.zip": (
        "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
        "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"),
    "model.onnx": (MODEL + "/onnx/model_quint8_avx2.onnx",
                   "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
    "tokenizer.json": (MODEL + "/tokenizer.json",
                       "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(download=False):
    CACHE.mkdir(exist_ok=True)
    for name, (url, signature) in ASSETS.items():
        dest = CACHE / name
        if dest.exists() and digest(dest) == signature:
            continue
        if not download:
            raise RuntimeError(f"Missing or changed {name}. Run python -m bench.prepare")
        print("Downloading", name, flush=True)
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as target:
            while chunk := src.read(1024 * 1024):
                target.write(chunk)
        if digest(tmp) != signature:
            raise ValueError(f"Checksum mismatch for {name}")
        tmp.replace(dest)


def corpus():
    with ZipFile(CACHE / "scifact.zip") as archive:
        rows = [json.loads(line) for line in archive.open("scifact/corpus.jsonl")]
    docs = {r["_id"]: (r["title"].strip(), r["text"].strip()) for r in rows}
    if len(docs) != len(rows):
        raise ValueError("Duplicate document ID")
    return docs


def development():
    # Never read query metadata or ground truth into the search index.
    with ZipFile(CACHE / "scifact.zip") as archive:
        labels = defaultdict(set)
        stream = io.TextIOWrapper(archive.open("scifact/qrels/train.tsv"), encoding="utf-8")
        for row in csv.DictReader(stream, delimiter="\t"):
            if int(row["score"]) > 0:
                labels[row["query-id"]].add(row["corpus-id"])
        for line in archive.open("scifact/queries.jsonl"):
            row = json.loads(line)
            if row["_id"] in labels:
                yield row["_id"], row["text"].strip(), labels[row["_id"]]


if __name__ == "__main__":
    verify(download=True)
