# Movie Recommender Two (Generative SID RecSys)

A generative movie recommender built on **IMDb + TMDB + MovieLens-32M** following a two-stage **GRID (Retrieval) → Mini-GenRec (Ranking)** architecture: represent every title as a short hierarchical Semantic ID (`<c0, c1, c2>`), train a small sequence model to predict the next title's code from a user's watch history, and evaluate **Day-1 cold-start** on 100 held-out movies never seen during training.

---

## System Architecture at a Glance

```mermaid
flowchart LR
    S1["Stage 1: Data & Soup\n66,395 IMDb/TMDB titles\n42,055 MovieLens + 100 held-out"] --> S2["Stage 2: Embeddings (GPU)\n4 unit-normalized encoders\n(minilm, bge, voyage, qwen)"]
    S2 --> S3["Stage 3: Option 2 RK-Means (CPU)\nFit 3x256 on 41,955 seen ML\nAssign all 66k with frozen centroids"]
    S3 --> S4["Stage 4: GRID Retriever (GPU)\nSmall Encoder-Decoder (768 vocab)\nBeam Search -> Top-50 candidates"]
    S4 --> S5["Stage 5: Mini-GenRec (1-GPU)\nGRID + Cast/Director Lookup\n1.5B-3B QLoRA Prefill Ranker"]
```

### How Semantic IDs Work (Plain English)

Think of each movie's **Semantic ID (SID)** like a **postal address** built from its content (genres, cast, director, writers, and TMDB plot):

- **`c0` (Level 1, `0..255`):** broad neighborhood (e.g., *cerebral sci-fi space dramas*)
- **`c1` (Level 2, `0..255`):** street / sub-vibe (e.g., *Interstellar, Arrival, Solaris, Cloud Atlas*)
- **`c2` (Level 3, `0..255`):** exact block / near-twins
- **`c3` (De-dup digit):** house number (`0, 1, 2...`), only needed when two titles share `<c0, c1, c2>`

Because the `100` held-out movies are **never used to fit centroids**, assigning them afterward with frozen `.npz` centroids tests true **Day-1 cold-start** (zero model retraining when a new movie releases).

---

## Project Status

| Stage | Status | Notebook / Code | Findings & Specs | Where to Run |
|---|---|---|---|---|
| **1. Data & Soup** | **Done** (`tags0_plot1`) | [01_data_and_soup.ipynb](notebooks/01_data_and_soup.ipynb), [regen_ids.py](src/data/regen_ids.py) | [docs/pipeline/00-overview.md](docs/pipeline/00-overview.md) | Colab / Local |
| **2. Embeddings** | **Done** (`4 encoders`) | [02_embeddings.ipynb](notebooks/02_embeddings.ipynb) | [docs/findings/02-embeddings.md](docs/findings/02-embeddings.md) | Colab GPU |
| **3. Semantic IDs** | **Done** (`Option 2 ML-fit`) | [03_semantic_ids.ipynb](notebooks/03_semantic_ids.ipynb), [`src/sid/`](src/sid/) | [docs/findings/03-semantic-ids.md](docs/findings/03-semantic-ids.md) | **Local CPU (~5.8 min)** |
| **4. GRID Recommender** | **Done (`random-id` vs. `voyage-4-nano`)** | [04_grid_recommender.ipynb](notebooks/04_grid_recommender.ipynb), [`src/grid/`](src/grid/), [`src/eval/`](src/eval/) | [docs/findings/04-grid-results.md](docs/findings/04-grid-results.md) | Colab T4 GPU (~98m/run) |
| **5. Mini-GenRec Ranker** | Planned | Multi-generator retrieval + 1.5B–3B QLoRA ranker | [docs/phase4-grid-plan.md](docs/phase4-grid-plan.md) | 1 Colab L4/T4 GPU |

---

## Repository Layout

```text
├── README.md                  # You are here
├── requirements.txt           # Local Python dependencies (CPU stages)
├── docs/
│   ├── blueprint.md           # Living project blueprint (status, results table, decisions)
│   ├── phase4-grid-plan.md    # Locked Phase 4 GRID spec & 1-GPU Phase 5 Mini-GenRec roadmap
│   ├── pipeline/              # Stage 1 data & soup design notes (00–10)
│   ├── findings/              # Stage-by-stage empirical findings (02-embeddings, 03-semantic-ids, 04-grid-results)
│   └── archive/               # Superseded v1 blueprint & historical session logs
├── src/
│   ├── data/                  # Dataset & split manifest utilities
│   ├── sid/                   # Semantic ID tokenization, tiered c3 dedup & metrics
│   ├── grid/                  # Phase 4 GRID vocab, zero-leakage splits, Transformer & trainer
│   ├── eval/                  # Phase 2 embedding verifier & Phase 4 retrieval/cold-start metrics
│   └── utils/                 # Token-efficient .ipynb & .csv CLI viewer (`python -m src.utils.peek`)
├── tests/
│   └── test_phase4.py         # Local CPU unit tests for Phase 4 vocab, splits & metrics
├── notebooks/
│   ├── 01_data_and_soup.ipynb
│   ├── 02_embeddings.ipynb
│   ├── 03_semantic_ids.ipynb
│   ├── 04_grid_recommender.ipynb
│   └── archive/               # Legacy exploration notebooks
├── data/
│   ├── manifests/             # Tracked split/ID tables (id_map.csv, heldout_ids.csv, ids_*.csv)
│   └── processed/             # Local-only processed CSVs (git-ignored)
└── artifacts/
    ├── embeddings/            # Local-only *.npy vectors + tracked embed_log_*.csv
    ├── sids/                  # Local-only *.npz & sid_*.csv + tracked sid_log_*.csv
    └── grid/                  # Tracked Phase 4 results & cold-start breakdown CSVs (*.pt ignored)
```

---

## Local Setup & Reproducing Stage 3 (CPU)

```powershell
# 1. Install local dependencies
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Re-run Option 2 RK-Means across all 4 encoders (~5.8 min total on CPU)
.\.venv\Scripts\python.exe -m src.sid
```

Or open [notebooks/03_semantic_ids.ipynb](notebooks/03_semantic_ids.ipynb) using the `.venv` kernel (`FORCE_REBUILD = False` loads cached results and plots all diagnostics in ~4 seconds).

### Required Git-Ignored Local Files

Large datasets and embedding matrices are intentionally excluded from Git. To reproduce Stage 3 on a fresh clone, place these local files in the folders below (generated by Notebooks 1 & 2):

| Local Path | Size | Produced By |
|---|---:|---|
| `data/processed/soup_v2_cast5_tags0_plot1.csv` | ~68 MB | `notebooks/01_data_and_soup.ipynb` |
| `artifacts/embeddings/emb_tags0_plot1_minilm.npy` | ~97 MB | `notebooks/02_embeddings.ipynb` |
| `artifacts/embeddings/emb_tags0_plot1_bge-small.npy` | ~97 MB | `notebooks/02_embeddings.ipynb` |
| `artifacts/embeddings/emb_tags0_plot1_voyage-4-nano.npy` | ~519 MB | `notebooks/02_embeddings.ipynb` |
| `artifacts/embeddings/emb_tags0_plot1_qwen3-4b.npy` | ~648 MB | `notebooks/02_embeddings.ipynb` |

All lightweight split manifests (`data/manifests/*.csv`) and experiment logs (`artifacts/**/embed_log_*.csv`, `artifacts/**/sid_log_*.csv`) **are tracked in Git**.
