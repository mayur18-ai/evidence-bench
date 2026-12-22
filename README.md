# Evidence Bench 0.3

A retrieval lab for comparing keyword search, semantic search and reciprocal rank fusion on scientific abstracts. Find a query where a new ranking is worse, compare the top ten side by side and inspect the original abstract.

[Open the demo](https://mayur18-ai.github.io/evidence-bench/) · [Run locally](#run-locally) · [Docker](#docker) · [Recorded results](results/development.json) · [Validation study](results/experiment.json)

![Evidence Bench comparison dashboard showing 809 development queries and the impact of fusion](docs/dashboard.png)

## Take a 30-second tour

1. Open the [dashboard](https://mayur18-ai.github.io/evidence-bench/). Choose **Latency** to see how the ordering changes when speed matters.
2. Try **Win #331**, then **Miss #317**. Each comparison shows the first relevant result for every method. Select a title for the abstract.
3. Open [Live search](https://mayur18-ai.github.io/evidence-bench/#search) and hover over a paper to find the same paper in the other rankings. On a phone, change the active method above the list.

Press `/` to focus the query filter on the benchmark screen. Use the moon or sun in the header to switch themes. The browser stores the theme preference locally.

## Does reranking help?

Open [Experiments](https://mayur18-ai.github.io/evidence-bench/#lab) and replay **#1157**. The paper marked relevant moves from third place to first. Now replay **#989**. Its relevant paper drops from first to third. In Live search, drag the slider to change the percentage of weight assigned to the BM25 ranking. At 100%, only keyword matches can enter the shortlist. At 0%, only semantic matches can enter. The two source columns remain visible for comparison.

The optional [MS MARCO MiniLM-L2 cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L2-v2) reads the query and each shortlisted paper together. It reorders the top ten candidates, so it cannot recover a paper outside that list. Scores are raw model outputs. A negative value can still have the highest rank. Compare positions across columns, since each method has its own scoring scale.

| Method | Validation nDCG@10 | Recall@5 | Warm p95 |
|---|---:|---:|---:|
| BM25 | 0.7162 | 0.7598 | 0.55 ms |
| MiniLM | 0.6615 | 0.7475 | 4.00 ms |
| Equal-weight fusion | 0.6950 | 0.7651 | 4.67 ms |
| 70% BM25 + 30% MiniLM | 0.7075 | 0.7851 | 4.65 ms |
| Same 70/30 mix plus reranking | 0.7157 | 0.7627 | 67.76 ms |

**Decision.** Keep reranking opt-in. Against 70/30 fusion it helped 31 queries, hurt 31 and tied on 142. Its mean nDCG@10 difference of +0.0083 has a paired 95% interval of −0.0182 to +0.0352. The added latency was substantial on this CPU. Simple keyword search performed very well here.

**Protocol.** We split the original development data into connected groups of queries sharing relevant papers. Seed 42 assigned 367 groups (605 queries) to tuning and 123 groups (204 queries) to validation. We tested 11 mixes in 10-point increments on tuning data alone, maximizing mean nDCG@10 and preferring 50/50 in a tie. Each list contributes 2 × share / (60 + rank), where the first result has rank 1. The original Benchmark tab remains at equal weights. Validation differences use 2,000 paired group bootstrap draws. The original dashboard already exposed these queries, so this is an internal check. The official test split remains unused.

The 8-bit reranker uses revision `1b5cd67b15209f24824c50370e0397743aa9b787`. Its WordPiece vocabulary, normalizer and pair template match the pinned encoder tokenizer. We cap the query at 64 tokens and each pair at 256 tokens including special tokens. For each query we score up to ten pairs together. Measurements use sequential requests after ten warm-up queries. Weighted latency includes both retrieval stages. Reranked latency adds pair encoding, inference and sorting. See [per-query results and tuning scores](results/experiment.json).

## First experiment

We use the 809 labeled train queries in BEIR SciFact as development data. All three methods search the same 5,183 title and abstract pairs. We have not evaluated the official test split. The encoder is frozen.

| Method | nDCG@10 | Recall@5 | MRR@10 | Warm p95 |
|---|---:|---:|---:|---:|
| BM25 | 0.6701 | 0.7223 | 0.6380 | 0.64 ms |
| MiniLM, INT8 | 0.6575 | 0.7366 | 0.6234 | 6.61 ms |
| Reciprocal rank fusion | **0.6942** | **0.7581** | **0.6605** | 7.39 ms |

Fusion improved mean nDCG@10 by 0.0241 over BM25. The paired 95% bootstrap interval was +0.0091 to +0.0391. It improved 183 queries, lowered 93 and left 533 unchanged. The measured gain comes with higher latency. MiniLM alone retrieved a larger share of relevant documents in its first five than BM25, while scoring lower on rank-sensitive nDCG@10.

**Two cases to open first**

- Filter for **#331** under Improved. Document 9505448 was missing from BM25’s top ten. Both MiniLM and fusion placed it first.
- Filter for **#317** under Regressed. BM25 ranked document 4506414 first. Neither MiniLM nor fusion returned it in the top ten. Equal-weight fusion can favor documents that appear on both lists over a strong result from only one.

These are judgments of relevance. Some queries intentionally make incorrect claims. Retrieving an abstract is not a determination that its contents support a query. Do not use the app for clinical decisions.

## Browser demo

The GitHub Pages build runs searches in a Web Worker with ONNX Runtime Web. No API key or account is needed. Queries stay on the device. The benchmark and validation views load saved Python measurements. Live search downloads the index, papers, tokenizer, WebAssembly runtime and encoder on first use, about 50 MB plus an optional 16 MB reranker. Performance varies by device. The initial download is excluded from the latency counters. The Python and JavaScript tokenizers and numerical runtimes can produce small differences, especially on close matches. The recorded Windows tables below the first screenshot and the hosted runner measurements use different hardware.

To reproduce the static demo, first build the local index and both reports as described below. Then run `python scripts/build_demo.py` and `python -m http.server 8000 --bind 127.0.0.1 --directory _site`. For another build, pass a new empty folder with `--out`. The export explicitly selects the static files, excludes the official test judgments and verifies the model, index and runtime downloads. The [data and software notices](https://mayur18-ai.github.io/evidence-bench/credits.html) travel with the demo.

## Run locally

On the original Windows workspace the index and model are cached. Open the dashboard if the service is running. Otherwise double-click **Start Evidence Bench.cmd** or run `python run.py`. Keep the console open and visit http://127.0.0.1:8765. Stop an interactive server with Ctrl+C. For the background instance, use **Stop Evidence Bench.ps1** from the project folder. It checks the exact process command and project path before stopping.

For a fresh copy, use Python 3.13, 64-bit on an x86-64 CPU with AVX2. In PowerShell, from this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe run.py
```

On Linux, replace the Python executable in the last two commands with `.venv/bin/python`. The source archive omits data, model weights, installed packages and query text. First launch retrieves the pinned SciFact archive, vocabulary and model, verifies SHA-256, then builds the index and evaluates the development split. Allow several minutes on CPU. Subsequent searches run offline, with no API keys.

For manual rebuilds in an environment with dependencies installed:

```sh
python -m bench.prepare
python -m bench.evaluate
python -m bench.experiment
python -m pytest -q
python run.py
```

Stop the existing process before rebuilding. The three tests requiring the vocabulary or run snapshot skip on a clean checkout. The local run passed **22 tests** with the assets present. [GitHub Actions](https://github.com/mayur18-ai/evidence-bench/actions) checks fixture-based tests and JavaScript syntax on pushes and pull requests.

## Docker

Use Linux containers on a CPU with AVX2. Stop the local server on port 8765 first. From this repository, run the commands below.

```sh
docker compose up --build --wait --wait-timeout 120
python scripts/smoke.py
docker compose down
```

The first build needs network access for Linux packages and the verified model and dataset downloads. It regenerates both reports inside the image, so measured timings can differ from the recorded Windows results. The service runs as a non-root user with a read-only filesystem and a writable temporary directory. Compose publishes the port on loopback only. Keep built images private because they contain copies of third-party data and models.

The **Build and test the container** workflow is manually triggered in GitHub Actions. It builds and tests the image without publishing it. The [initial Linux Docker run](https://github.com/mayur18-ai/evidence-bench/actions/runs/51127880514) passed the HTTP smoke test against the read-only service.

## How it works

```mermaid
flowchart LR
    A[Verified SciFact archive] --> B[Title and abstract]
    B --> C[BM25 postings]
    B --> D[MiniLM document vectors]
    Q[Query] --> C
    Q --> E[MiniLM query vector]
    E --> F[Exact cosine ranking]
    D --> F
    C --> G[Reciprocal rank fusion]
    F --> G
    G --> H[Dashboard and search API]
    C --> I[Offline evaluator]
    F --> I
    G --> I
    J[Train relevance judgments] --> I
    I --> K[Versioned run snapshot]
    K --> H
```

- **Lexical retrieval** uses case-folded alphanumeric tokens, unique query terms, positive Robertson IDF, k1 = 1.5 and b = 0.75. Ties keep corpus order. Unmatched documents are excluded.
- **Dense retrieval** uses a minimal English WordPiece implementation against the pinned vocabulary. A quantized all-MiniLM-L6-v2 ONNX model runs with four CPU threads. Inputs are truncated to 256 tokens including special tokens. Attention-masked mean pooling and L2 normalization produce 384-dimensional vectors. A memory-mapped matrix is small enough for exact scoring. The tokenizer is scoped to single English sequences. It has not been validated for full parity with the Hugging Face tokenizer.
- **Fusion** sums 1 / (60 + one-based rank) over the first 100 candidates of each system. A missing candidate contributes zero. Ties use ascending document ID strings.
- **Evaluation** applies binary gains, log-discounted ranks, macro averaging and a paired query bootstrap with 2,000 draws, seed 42. A query without positive judgments is excluded. Unjudged documents receive zero gain. Related queries can make a query-level interval optimistic.
- **Timing** uses one sequential pass after ten warm-up queries on Windows, Intel family 6 model 183. Dense time includes encoding. Fusion includes both retrieval methods. Rendering, server startup and network time are excluded. See the recorded JSON for run metadata. CPU load and numerical libraries can change timings or close ranks.

## API

| Route | Behavior |
|---|---|
| GET /health | Readiness and indexed document count |
| GET /v1/runs/dev | Aggregate scores, confidence intervals and query-level metrics |
| GET /v1/runs/dev/317 | Saved top ten per method for query 317 |
| GET /v1/documents/4506414 | Document title and abstract |
| GET /v1/experiment | Tuning grid, validation results and paired differences |
| POST /v1/search | Submit `{"query":"sleep and memory","k":10,"keyword_pct":70,"rerank":true}` to compare four lists. The defaults are k = 5, keyword_pct = 50 and rerank = false. |

The API validates query length (1–512 characters), result count (1–10), and an 8 KiB request size limit. Two concurrent searches are allowed. Static HTML, CSS and JavaScript use the same origin. CSV export includes **all filtered rows**, regardless of pagination. Custom searches have no ground-truth score.

## Scope and next experiment

The public demo is a static browser application. The Python API binds to loopback by default. It has no production authentication or hosted monitoring. Keep the Python API local until those choices are reviewed. The benchmark measures retrieval only. No LLM answers are generated.

For a follow-up study, compare shortlist sizes at a predefined latency budget. Freeze the protocol before running the official test once. Do not market development numbers as held-out performance.

## Data and model attribution

- [BEIR datasets](https://github.com/beir-cellar/beir/wiki/Datasets-available) and [SciFact](https://github.com/allenai/scifact), Wadden et al., *Fact or Fiction? Verifying Scientific Claims* (2020).
- [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, ONNX AVX2 quantized variant.
- Source URLs and checksums live in `bench/assets.py`. Check upstream terms before public redistribution. Keep `.cache` and `.local` out of source control.
- Inter is bundled under the [SIL Open Font License](web/Inter-LICENSE.txt).
