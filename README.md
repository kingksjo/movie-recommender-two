# Movie Recommender Two (Generative SID RecSys)

A generative movie recommender built on **IMDb + TMDB + MovieLens-32M** following a GRID-style Semantic ID pipeline: represent every title as a short hierarchical code (`<c0, c1, c2>`), train a small sequence model to predict the next title's code from a user's watch history, and evaluate **day-one cold-start** on 100 held-out movies never seen during training.

---

## How the Pipeline Works (Plain English)

Think of each movie's **Semantic ID (SID)** like a **postal address** built from its content (genres, cast, director, writers, and TMDB plot):

1. **Stage 1 — Data & Feature Soup** (`notebooks/01_data_and_soup.ipynb`)
   Builds a clean catalog of 66,395 IMDb titles (42,055 matched to MovieLens-32M ratings), fetches TMDB plots, freezes a seeded 100-movie cold-start test set (`data/manifests/heldout_ids.csv`), and writes one structured text description ("feature soup") per title.
2. **Stage 2 — Dense Embeddings** (`notebooks/02_embeddings.ipynb` — *run on Colab GPU*)
   Encodes every feature soup into unit-normalized vectors using 4 encoders (`minilm`, `bge-small`, `voyage-4-nano`, `qwen3-4b`) saved under `artifacts/embeddings/`.
3. **Stage 3 — Semantic IDs via RK-Means** (`notebooks/03_semantic_ids.ipynb` + `src/sid/` — *run locally on CPU*)
   Compresses each movie's vector into a 3-level hierarchical address using Residual K-Means (`3 × 256` centroids):
   - `c0` = broad neighborhood (e.g., 90s sci-fi action)
   - `c1` = street (sub-vibe / style)
   - `c2` = block (fine detail)
   - `c3` = tie-breaker (`0, 1, 2...`) only when two titles land on the exact same `<c0, c1, c2>`

   The 100 held-out movies are **never used to fit centroids**; they are assigned afterward using the frozen centroids so cold-start evaluation stays leakage-free.
4. **Stage 4 — GRID Recommender & Cold-Start Evaluation** *(upcoming)*
   Trains an encoder-decoder transformer over MovieLens user watch histories to generate next-item SIDs and benchmarks against a random-ID baseline, focusing on the 100 cold-start movies.

---

## Project Status

| Stage | Status | Notebook / Code | Findings & Docs | Where to Run |
|---|---|---|---|---|
| **1. Data & Soup** | Done | [01_data_and_soup.ipynb](notebooks/01_data_and_soup.ipynb), [regen_ids.py](src/data/regen_ids.py) | [docs/pipeline/00-overview.md](docs/pipeline/00-overview.md) | Colab / Local |
| **2. Embeddings** | Done (`tags0_plot1`) | [02_embeddings.ipynb](notebooks/02_embeddings.ipynb) | [docs/findings/02-embeddings.md](docs/findings/02-embeddings.md) | Colab GPU |
| **3. Semantic IDs** | **Done (Option 2 ML-fit)** | [03_semantic_ids.ipynb](notebooks/03_semantic_ids.ipynb), [`src/sid/`](src/sid/) | [docs/findings/03-semantic-ids.md](docs/findings/03-semantic-ids.md) | **Local CPU (~5.8 min)** |
| **4. GRID Recommender** | Planned | `notebooks/04_grid_recommender.ipynb` (next) | [docs/blueprint.md](docs/blueprint.md) | Colab / Cloud GPU |

---

## Repository Layout

```text
├── README.md                  # You are here
├── requirements.txt           # Local Python dependencies (CPU stages)
├── docs/
│   ├── blueprint.md           # Active project blueprint (architecture & build order)
│   ├── pipeline/              # Stage 1 data & soup design notes (00–10)
│   ├── findings/              # Stage-by-stage empirical findings (02-embeddings, 03-semantic-ids)
│   └── archive/               # Superseded v1 blueprint & historical session logs
├── src/
│   ├── data/                  # Dataset & split manifest utilities
│   ├── sid/                   # Semantic ID tokenization, dedup & diagnostics
│   └── eval/                  # Recommender & cold-start evaluation metrics
├── notebooks/
│   ├── 01_data_and_soup.ipynb
│   ├── 02_embeddings.ipynb
│   ├── 03_semantic_ids.ipynb
│   └── archive/               # Legacy exploration notebooks
├── data/
│   ├── manifests/             # Tracked split/ID tables (id_map.csv, heldout_ids.csv, ids_*.csv)
│   └── processed/             # Local-only processed CSVs (git-ignored)
└── artifacts/
    ├── embeddings/            # Local-only *.npy vectors + tracked embed_log_*.csv
    └── sids/                  # Local-only *.npz centroids & sid_*.csv + tracked sid_log_*.csv
```

---

## Local Setup (CPU Stages)

```powershell
# Activate or use the project virtual environment
.\.venv\Scripts\pip.exe install -r requirements.txt
```

Select `.venv` as the Jupyter kernel when running `notebooks/03_semantic_ids.ipynb`. Large binary artifacts (`.npy`, `.npz`, `soup_*.csv`) are git-ignored by design; keep them in `data/processed/` and `artifacts/` locally.
