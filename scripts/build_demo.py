"""Export only browser assets and judged development results for GitHub Pages."""
import argparse
import base64
import hashlib
import io
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.assets import CACHE, corpus, digest, verify

RUNTIME = "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.22.0.tgz"
INTEGRITY = "Ud/+EBo6mhuaQWt/OjaOk0iNWjXqJoeeMFr6xQEERZdIZH2OWpGzuujz7lfuOBjUa6TEE/sc4nb7Da5dNL34fg=="


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def browser_runtime(directory, archive):
    if archive is None:
        with urllib.request.urlopen(RUNTIME, timeout=120) as response:
            data = response.read()
    else:
        data = archive.read_bytes()
    if base64.b64encode(hashlib.sha512(data).digest()).decode() != INTEGRITY:
        raise ValueError("Unexpected browser runtime archive")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as bundle:
        for name in ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
            (directory / name).write_bytes(bundle.extractfile("package/dist/" + name).read())


def export(output, archive):
    verify()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output folder to avoid publishing unrelated files")
    docs = corpus()
    manifest = json.loads((CACHE / "manifest.json").read_text())
    run = json.loads((CACHE / "run.json").read_text(encoding="utf8"))
    experiment = json.loads((ROOT / "results/experiment.json").read_text())
    index_id = digest(CACHE / "vectors.npy")
    if (list(docs) != manifest["ids"] or index_id != manifest["sha256"]
            or run["report"]["meta"]["index"] != index_id or experiment["index"] != index_id):
        raise ValueError("Index and saved results do not match")
    output.mkdir(exist_ok=True, parents=True)
    static = output / "static"
    static.mkdir()
    for asset in ["style.css", "theme.css", "lab.css", "app.js", "lab.js", "mark.svg",
                  "inter.woff2", "Inter-LICENSE.txt"]:
        shutil.copyfile(ROOT / "web" / asset, static / asset)
    for asset in ("client.js", "worker.js"):
        shutil.copyfile(ROOT / "pages" / asset, static / asset)
    shutil.copytree(ROOT / "pages/notices", output / "notices")
    shutil.copyfile(ROOT / "pages/credits.html", output / "credits.html")
    html = (ROOT / "web/index.html").read_text(encoding="utf8").replace('"/static/', '"./static/')
    html = html.replace('<script defer src="./static/app.js">',
                        '<script defer src="./static/client.js"></script>\n<script defer src="./static/app.js">')
    html = html.replace('href="/v1/experiment"', 'href="./experiment.json"')
    html = html.replace('href="/docs" target="_blank" rel="noopener">API docs ↗',
                        'href="./credits.html" target="_blank" rel="noopener">Data &amp; licenses ↗')
    html = html.replace('<footer>', '<footer><a href="https://github.com/mayur18-ai/evidence-bench">GitHub ↗</a>')
    html = html.replace("Local index", "In your browser").replace(
        "Search the same papers by keywords, meaning, or both. Open a result to read the abstract.",
        "Queries stay on your device. First use loads about 50 MB, plus 16 MB for optional reranking.")
    (output / "index.html").write_text(html, encoding="utf8")
    (output / ".nojekyll").touch()
    write_json(output / "report.json", run["report"])
    write_json(output / "ranks.json", run["ranks"])
    write_json(output / "experiment.json", experiment)
    write_json(output / "titles.json", {doc: title for doc, (title, _) in docs.items()})
    write_json(output / "corpus.json", [[doc, *data] for doc, data in docs.items()])
    np.load(CACHE / "vectors.npy", allow_pickle=False).astype("<f4").tofile(output / "vectors.bin")
    for asset in ("model.onnx", "reranker.onnx", "tokenizer.json"):
        shutil.copyfile(CACHE / asset, output / asset)
    browser_runtime(static, archive)
    print(f"Built {output} with {len(docs)} papers and {len(run['ranks'])} queries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "_site")
    parser.add_argument("--runtime", type=Path)
    options = parser.parse_args()
    export(options.out, options.runtime)
