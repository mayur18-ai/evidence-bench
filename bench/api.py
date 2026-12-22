"""Read-only local dashboard and search API."""
import json
import threading
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .assets import CACHE, ROOT
from .experiment import REPORT
from .rerank import Reranker
from .retrieval import Index, tokenize


class Search(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=512)
    k: int = Field(default=5, ge=1, le=10, strict=True)
    keyword_pct: int = Field(default=50, ge=0, le=100, strict=True)
    rerank: bool = Field(default=False, strict=True)

    @field_validator("query")
    @classmethod
    def check_query(cls, value):
        if not tokenize(value):
            raise ValueError("Use at least one letter or number")
        return value


def load():
    index = Index()
    snapshot = json.loads((CACHE / "run.json").read_text(encoding="utf8"))
    if snapshot["report"]["meta"]["index"] != index.signature:
        raise RuntimeError("Stale evaluation. Run python -m bench.evaluate")
    index.reranker = Reranker(index)
    if REPORT.is_file():
        experiment = json.loads(REPORT.read_text(encoding="utf8"))
        if experiment["index"] == index.signature:
            snapshot["experiment"] = experiment
    return index, snapshot


def format_hits(docs, results, k):
    return {mode: [{"id": key, "title": docs[key][0], "score": score}
                   for key, score in pairs[:k]] for mode, pairs in results.items()}


def create_app(loader=load):
    @asynccontextmanager
    async def lifespan(app):
        app.state.index, app.state.snapshot = loader()
        yield

    app = FastAPI(title="Evidence Bench", version="0.3.0", lifespan=lifespan)
    slot = threading.BoundedSemaphore(2)
    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="web")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method == "POST":
            size = request.headers.get("content-length", "")
            if not size.isdigit() or len(size) > 5 or int(size) > 8192:
                return JSONResponse({"detail": "Body must be 8 KiB or less"}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(ROOT / "web" / "index.html")

    @app.get("/health")
    def health():
        return {"ready": True, "documents": len(app.state.index.docs)}

    @app.get("/v1/runs/dev")
    def report():
        return app.state.snapshot["report"]

    @app.get("/v1/experiment")
    def experiment():
        result = app.state.snapshot.get("experiment")
        if result is None:
            raise HTTPException(503, "Rebuild the grouped experiment with python -m bench.experiment")
        return result

    @app.get("/v1/runs/dev/{qid}")
    def ranks(qid: Annotated[str, Path(pattern=r"^\d{1,8}$")]):
        results = app.state.snapshot["ranks"].get(qid)
        if results is None:
            raise HTTPException(404, "Unknown query")
        return format_hits(app.state.index.docs, results, 10)

    @app.get("/v1/documents/{doc_id}")
    def document(doc_id: Annotated[str, Path(pattern=r"^\d{1,12}$")]):
        row = app.state.index.docs.get(doc_id)
        if row is None:
            raise HTTPException(404, "Unknown document")
        return {"id": doc_id, "title": row[0], "text": row[1]}

    @app.post("/v1/search")
    def search(body: Search):
        if not slot.acquire(blocking=False):
            raise HTTPException(429, "Busy. Retry in a moment.")
        try:
            index = app.state.index
            results, latency = index.search(body.query, keyword_pct=body.keyword_pct)
            if body.rerank:
                from time import perf_counter
                start = perf_counter()
                results["rerank"] = index.reranker.rank(body.query, results["fusion"])
                latency["rerank"] = latency["fusion"] + (perf_counter() - start) * 1000
            hits = format_hits(index.docs, results, body.k)
            if body.rerank:
                ranks = {doc: rank for rank, (doc, _) in enumerate(results["fusion"], 1)}
                for hit in hits["rerank"]:
                    hit["previous"] = ranks[hit["id"]]
            return {"hits": hits, "keyword_pct": body.keyword_pct,
                    "ms": latency, "index": index.signature}
        finally:
            slot.release()

    return app


app = create_app()
