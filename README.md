# MUVERA-Benchmarks


This repo benchmarks the MUVERA two-stage pipeline (FDE candidate gen + ColBERT MaxSim re-rank) against a plain ColBERT baseline using PLAID on the SciDocs dataset.

### Setup

- **Prereq**: install `uv`.
  - macOS: `brew install uv`
  - Or see `https://docs.astral.sh/uv/`.

```bash
git clone https://github.com/Gladiator07/MUVERA-Benchmarks.git
cd MUVERA-Benchmarks

# [MUVERA Python](https://github.com/sigridjineth/muvera-py) (python port of [Google's C++ implementation](https://github.com/google/graph-mining/tree/main/sketching/point_cloud))
git clone https://github.com/sigridjineth/muvera-py

# Create and sync env from pyproject
uv sync

# If you have CUDA and prefer GPU FAISS:
# uv pip install faiss-gpu
```

Notes:
- `benchmark.py` expects `muvera-py/` to live at the repo root (it imports `fde_generator.py`).
- `transformers==4.49` is pinned. If unavailable on your platform, use a nearby 4.x release.

### Run

```bash
uv run python benchmark.py --experiment full_benchmark --num_queries 50 --rerank_k 100 --fde_dimension 10240

# Debug/smaller run
uv run python benchmark.py --experiment muvera --num_queries 10 --debug
```

### What it does
- Baseline: ColBERT search via RAGatouille
- MUVERA: encodes docs/queries, builds FDEs, fast FAISS candidate search, then ColBERT MaxSim re-rank

### Repo map
- `benchmark.py`: main entrypoint
- `muvera-py/`: FDE utilities used by the pipeline (cloned above)
