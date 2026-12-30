# VectorForge Project Roadmap (Deadline: Jan 20, 2026)
> **Note:** This is a living development plan and checklist. Architecture details, algorithms, and tasks may evolve as implementation and benchmarking progress.

> **Code Documentation Note:** Inline comments across the codebase and test suite are written intentionally for future reference, readability, and clear explanation of edge-case handling.

## Project Goal
Build a custom vector search engine from scratch in Python + NumPy (without FAISS, ChromaDB, hnswlib, etc.) that supports exact and approximate nearest-neighbor search, disk persistence, benchmarking up to 100k vectors, and a semantic search demo app.

---

## Architecture Overview
- `vectorforge/metrics.py` — Distance & similarity math (Cosine, Euclidean, Dot Product)
- `vectorforge/flat_index.py` — Exact brute-force Top-K search (100% recall baseline)
- `vectorforge/ivf_index.py` — Approximate Nearest Neighbor (ANN) search using custom K-Means + Inverted File Index
- `vectorforge/storage.py` — Save/load vectors and indexes to/from disk
- `cli.py` — Command-line interface for inserting and querying vectors
- `benchmarks/run_benchmarks.py` — Latency, Recall@K, Memory, and Speedup tests (1k, 10k, 100k vectors) + plots
- `app/semantic_search.py` — Real-world semantic search demo app using pretrained embeddings
- `tests/test_engine.py` — Unit tests verifying math and Top-K search accuracy
- `DESIGN.md` & `README.md` — Architecture documentation, complexity analysis, and demo video link

---

## Step-by-Step Build Checklist

### Phase 1: Core Math & Exact Search (FR1, FR2, FR3, FR5, FR6)
- [x] Set up repo, Python `venv`, and install `numpy` & `pytest`
- [x] Implement `dot_product`, `euclidean_distance`, and `cosine_similarity` in `vectorforge/metrics.py`
- [x] Implement `FlatIndex` (single insert, bulk insert, Top-K brute-force search) in `vectorforge/flat_index.py`
- [x] Write unit tests in `tests/test_engine.py` and verify with `pytest`

### Phase 2: Approximate Nearest Neighbor Engine (FR4 )
- [ ] Implement custom K-Means clustering from scratch in NumPy
- [ ] Build `IVFIndex` (train centroids, assign vectors to buckets, search `nprobe` closest buckets) in `vectorforge/ivf_index.py`
- [ ] Verify `IVFIndex` recall against `FlatIndex` on synthetic vectors

### Phase 3: Persistence & User Interface (FR7, FR8)
- [ ] Add `save()` and `load()` disk serialization (`np.savez` + `json`) in `vectorforge/storage.py`
- [ ] Build terminal interface in `cli.py` (`insert`, `search`, `stats`)

### Phase 4: Benchmarking & Plots (FR9)
- [ ] Benchmark `FlatIndex` vs. `IVFIndex` on **1,000**, **10,000**, and **100,000** vectors (dim >= 128)
- [ ] Measure `Recall@K`, `Query Latency`, `Index Build Time`, `Memory Usage`, and `Speedup`
- [ ] Generate and save trade-off plots (`nprobe` vs. Recall & Latency) in `benchmarks/plots/`

### Phase 5: Demo App, Docs & Video (FR10 + Deliverables)
- [ ] Build semantic search demo app in `app/semantic_search.py` (using `sentence-transformers`)
- [ ] Write `DESIGN.md` (math formulas, Big-O complexity, trade-offs) and polish `README.md`
- [ ] Record <= 10-minute demo video and add the public link to `README.md`
