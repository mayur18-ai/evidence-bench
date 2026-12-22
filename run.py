"""Local launcher. Works from any directory after dependencies are installed."""
import os
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
# Optional workspace-local dependency folder for the first development build.
local = ROOT / ".local"
if local.exists():
    os.environ["PYTHONPATH"] = os.pathsep.join([str(local), os.getenv("PYTHONPATH", "")])


def run(*args):
    subprocess.run([sys.executable, "-m", *args], check=True)


if __name__ == "__main__":
    cache = ROOT / ".cache"
    build = not all((cache / name).is_file() for name in [
        "model.onnx", "tokenizer.json", "scifact.zip", "vectors.npy", "manifest.json"])
    if build:
        run("bench.prepare")
    elif not (cache / "reranker.onnx").exists():
        run("bench.assets")
    if build or not (cache / "run.json").exists():
        run("bench.evaluate")
    experiment = ROOT / "results" / "experiment.json"
    if (build or not experiment.exists() or
            json.loads(experiment.read_text())["index"] != json.loads((cache / "manifest.json").read_text())["sha256"]):
        run("bench.experiment")
    run("uvicorn", "bench.api:app", "--host", "127.0.0.1", "--port", "8765")
