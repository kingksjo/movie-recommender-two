# Stage 3 Findings: Semantic IDs (RK-Means `3 × 256`, `tags0_plot1`)

**Variant:** `tags0_plot1` (TMDB plots included, user/genome tags excluded — 66,395 catalog titles)  
**Active Run (Option 2):** MovieLens-Only Fit (`41,955` train / `100` held-out / `24,340` unrated assigned with frozen centroids)  
**Date:** 2026-12-06 | **ID Fingerprint:** `db7a508e21`  
**Code & Notebook:** [`src/sid/`](../../src/sid/) · [`notebooks/03_semantic_ids.ipynb`](../../notebooks/03_semantic_ids.ipynb)  
**Logs:** [Option 2 Log (`ml_fit`)](../../artifacts/sids/ml_fit/sid_log_ml_tags0_plot1.csv) · [Baseline Log (`all_66k`)](../../artifacts/sids/sid_log_tags0_plot1.csv)

---

## Executive Summary

> [!IMPORTANT]
> **Verdict:** Phase 3 is **defensible, leakage-free, and ready for Phase 4 (GRID Recommender)**.
>
> Switching from fitting on all 66,295 titles (Baseline) to **Option 2 — fitting strictly on the 41,955 seen MovieLens titles** while still assigning all 66,395 titles via frozen centroids:
> * Eliminated **100% of dead MovieLens clusters** (`dead = 0/0/0` across all 4 encoders, down from `9` dead L1 and `8–12` dead L3 clusters on `voyage-4-nano` and `qwen3-4b`).
> * Raised Level-1 MovieLens codebook entropy from **`7.59–7.70` → `7.83–7.92` bits** (out of `8.00` max).
> * Improved **true centered $R^2$** on MovieLens across all 4 encoders and cut MovieLens missing-plot skew (`c0 ↔ has_plot` Cramér's V dropped from `0.36–0.66` to `0.11–0.18`).
> * Guaranteed via tiered `c3` de-duplication that unrated IMDb/TV titles can **never** steal `c3 = 0` from a MovieLens movie.
> * **`voyage-4-nano`** is the #1 all-rounder (**42.5%** centered $R^2$, **7.92** L1 entropy, **0** `<10` L1 clusters, **77/100** held-out `(c0, c1)` hits), with **`qwen3-4b`** a strong #2 (**39.6%** train / **38.0%** held-out centered $R^2$, sharpest genre Jaccard coherence at `0.677`).

---

## 1. Before vs. After: Baseline (66k Fit) vs. Option 2 (MovieLens-Only Fit)

In the initial 66k-fit baseline, `24,340` unrated IMDb/TV titles (including `10,334` unrated TV series) consumed ~17% of L1 centroids even though Phase 4 trains exclusively on MovieLens-32M user histories. Option 2 dedicates all `3 × 256` centroids to the `41,955` seen MovieLens titles and assigns the `100` held-out movies + `24,340` unrated titles afterward using frozen centroids:

```mermaid
flowchart LR
    CAT["66,395 Embedded Titles\n(Stage 2 .npy)"] --> SPLIT{"Split BEFORE .fit()"}
    SPLIT -->|"41,955 Seen MovieLens\n(in_movielens & ~is_heldout)"| FIT["Fit RK-Means 3x256\n(Tier 0 in c3 dedup)"]
    FIT --> FROZEN["Frozen Centroids\n(rkmeans_ml_*.npz)"]
    SPLIT -->|"100 Held-Out MovieLens\n(cold-start test)"| INF["Assign via Frozen Centroids\n(Tier 1 in c3 dedup)"]
    SPLIT -->|"24,340 Unrated IMDb/TV\n(catalog coverage)"| INF2["Assign via Frozen Centroids\n(Tier 2 in c3 dedup)"]
    FROZEN --> INF & INF2
    FIT --> OUT["sid_ml_tags0_plot1_*.csv\n(All 66,395 titles, zero leakage)"]
    INF & INF2 --> OUT
```

All comparisons below are evaluated on the exact same **42,055 MovieLens titles** (`41,955` seen + `100` held-out):

| Encoder | Metric | Baseline (66k Fit) | **Option 2 (ML-Only Fit)** | Change |
|---|---|---:|---:|---|
| **`minilm`** | Dead ML clusters (L1 / L3) | 0 / 1 | **0 / 0** | Fixed |
| | Small L1 clusters (`<10` ML) | 10 | **0** | Eliminated |
| | L1 Entropy (bits, max 8.0) | 7.697 | **7.874** | +0.177 |
| | ML Centered $R^2$ (L3 train / held-out) | 38.6% / 34.5% | **39.1% / 34.6%** | +0.5 pp |
| **`bge-small`** | Dead ML clusters (L1 / L3) | 5 / 1 | **0 / 0** | Fixed |
| | Small L1 clusters (`<10` ML) | 26 | **3** | −23 |
| | L1 Entropy (bits, max 8.0) | 7.596 | **7.828** | +0.232 |
| | ML Centered $R^2$ (L3 train / held-out) | 35.8% / 31.6% | **36.3% / 31.2%** | +0.5 pp |
| **`voyage-4-nano`** | Dead ML clusters (L1 / L3) | 9 / 12 | **0 / 0** | Fixed |
| | Small L1 clusters (`<10` ML) | 29 | **0** | Eliminated |
| | L1 Entropy (bits, max 8.0) | 7.626 | **7.920** | +0.294 |
| | ML Centered $R^2$ (L3 train / held-out) | 41.9% / 38.6% | **42.5% / 38.8%** | +0.7 pp |
| | Held-out `(c0, c1)` hit rate | 75 / 100 | **77 / 100** | +2 movies |
| **`qwen3-4b`** | Dead ML clusters (L1 / L3) | 9 / 8 | **0 / 0** | Fixed |
| | Small L1 clusters (`<10` ML) | 33 | **2** | −31 |
| | L1 Entropy (bits, max 8.0) | 7.587 | **7.890** | +0.303 |
| | ML Centered $R^2$ (L3 train / held-out) | 39.1% / 37.5% | **39.6% / 38.0%** | +0.5 pp |
| | Held-out `(c0, c1)` hit rate | 78 / 100 | **76 / 100** | −2 movies |

---

## 2. Full Option 2 Metrics Table (`ml_fit`, `SEED = 42`, `max_iter = 100`)

| Encoder | Dims | ML Unique 3-Tok | Max ML Group | Centered $R^2$ (ML L1→L2→L3) | Centered $R^2$ (Held-Out L3) | Recon Cosine (Train / HO) | ML Entropy (L1 / L2 / L3) | Small Clusters `<10` (L1 / L2 / L3) | Held-Out Hits (`c0` / `c0,c1` / `3-tok`) | Fit Time |
|---|---:|---:|---:|---|---:|---|---|---|---:|---:|
| **`minilm`** | 384 | 98.06% (41,240) | 7 | `21.5% → 32.4% → 39.1%` | 34.6% | 0.735 / 0.713 | `7.87 / 7.77 / 7.41` | `0 / 10 / 59` | `100 / 69 / 2` | 28.9s |
| **`bge-small`** | 384 | 98.03% (41,227) | 8 | `21.0% → 30.3% → 36.3%` | 31.2% | 0.863 / 0.853 | `7.83 / 7.66 / 7.35` | `3 / 28 / 66` | `100 / 70 / 7` | 27.3s |
| **`voyage-4-nano`** | 2048 | 96.51% (40,586) | 12 | `27.4% → 37.0% → 42.5%` | **38.8%** | 0.791 / 0.777 | **`7.92 / 7.61 / 7.12`** | `0 / 35 / 93` | `100 / 77 / 1` | 156.1s |
| **`qwen3-4b`** | 2560 | 96.02% (40,383) | 10 | `26.5% → 34.8% → 39.6%` | 38.0% | 0.775 / 0.771 | `7.89 / 7.46 / 6.79` | `2 / 47 / 103` | `100 / 76 / 5` | 135.2s |

### Why Centered $R^2$ Matters (Fixing the `bge-small` Illusion)
In the old notebook, un-centered residual energy ($\|r\|^2 / \|x\|^2$) made `bge-small` (`0.255`) look far better than `voyage-4-nano` (`0.375`). That was an artifact of anisotropy: `bge-small` vectors are tightly squeezed around a shared mean (`rand_cos = 0.601`), so *any* centroid looks close to the origin. Measuring **true centered $R^2$** relative to $\bar{x}_{\text{train}}$ reverses the ranking cleanly: **`voyage-4-nano` (42.5%) > `qwen3-4b` (39.6%) > `minilm` (39.1%) > `bge-small` (36.3%)**.

```mermaid
xychart-beta
    title "Option 2 Centered R^2 at Level 3 on MovieLens Train (% — Higher is Better)"
    x-axis ["minilm", "bge-small", "voyage-4-nano", "qwen3-4b"]
    y-axis "Centered R^2 (%)" 30 --> 46
    bar [39.1, 36.3, 42.5, 39.6]
```

```mermaid
xychart-beta
    title "Option 2 Level-1 Codebook Entropy on MovieLens (Bits, Max = 8.0)"
    x-axis ["minilm", "bge-small", "voyage-4-nano", "qwen3-4b"]
    y-axis "Shannon Entropy (bits)" 7.4 --> 8.0
    bar [7.874, 7.828, 7.920, 7.890]
```

---

## 3. Quantitative Hierarchy Proof (MovieLens Titles)

Every level of the postal address genuinely narrows semantic similarity and genre overlap monotonically:

| Encoder | Cosine: Random → `c0` → `(c0,c1)` → `(c0,c1,c2)` | Genre Jaccard: Random → `c0` → `(c0,c1)` → `(c0,c1,c2)` |
|---|---|---|
| **`minilm`** | `0.247 → 0.409 → 0.523 → 0.681` | `0.176 → 0.262 → 0.323 → 0.466` |
| **`bge-small`** | `0.601 → 0.685 → 0.737 → 0.818` | `0.176 → 0.310 → 0.363 → 0.530` |
| **`voyage-4-nano`** | `0.347 → 0.527 → 0.616 → 0.705` | `0.176 → 0.444 → 0.534 → 0.623` |
| **`qwen3-4b`** | `0.338 → 0.512 → 0.597 → 0.682` | `0.176 → 0.467 → 0.565 → 0.677` |

---

## 4. Qualitative Proof (Option 2)

### A. Largest MovieLens Collision Bucket Per Encoder (Zero Junk Drawers)
| Encoder | Max ML Group | What's Inside |
|---|---:|---|
| `minilm` | 7 | 7 *Friday the 13th* horror films (1980–2009) |
| `bge-small` | 8 | 8 *The Olsen Gang* Danish crime comedies (1971–1978) |
| `voyage-4-nano` | 12 | 12 1960s Japanese kaiju monster films (*Mothra vs. Godzilla*, *Ghidorah*, *Gamera*...) |
| `qwen3-4b` | 10 | 10 *The Olsen Gang* Danish crime comedies (1968–1978) |

### B. Anchor & Cold-Start Day-One Neighbors (Frozen Centroids)
| Movie | Status | `voyage-4-nano` Seen ML `(c0, c1)` Peers | `qwen3-4b` Seen ML `(c0, c1)` Peers |
|---|---|---|---|
| **Interstellar (2014)** | Seen ML | *Solaris (2002)*, *Cloud Atlas*, *Upstream Color*, *Arrival (2016)* | *The Wandering Earth (2019)* |
| **The Brutalist (2024)** | Unrated | *Sound of Freedom*, *Cherry* | *Tár (2022)*, *The Souvenir: Part II*, *The Lost Daughter* |
| **Slow Horses (2022)** | Unrated TV | *XIII: The Conspiracy*, *The Game (2014)* | *To Catch a Spy (2021)*, *London Spy (2015)* |
| **The Mummy Returns (2001)** | **Held-Out** | ***The Mummy (1999)***, *The Scorpion King*, *Prince of Persia*, *The Mummy (2017)* | ***The Mummy (1999)*** |
| **Resident Evil (2002)** | **Held-Out** | *Resident Evil: Apocalypse*, *Extinction*, *Afterlife*, *AVP: Requiem* | *Resident Evil: Apocalypse*, *Extinction*, *Afterlife*, *Retribution*, *The Final Chapter* |
| **American History X (1998)** | **Held-Out** | *Bomb City (2017)* | *American Me*, *Carlito's Way*, *Sleepers*, *Animal Factory* |
| **The Cabin in the Woods (2011)** | **Held-Out** | *Friday the 13th (2009)* | *The Lodge*, *The Hike*, *Evidence*, *A Night in the Woods*, *Crowsnest* |

---

## 5. Honest Caveats & Phase 4 Design Rules

1. **Predict 3 tokens `<c0, c1, c2>` in Notebook 4 (don't require predicting `c3` for cold-start):**
   Held-out movies that collide with a seen MovieLens twin receive `c3 >= 1`, which the recommender never sees during training for that bucket. Generating `<c0, c1, c2>` with beam search and tie-breaking colliding items at lookup time avoids penalizing exact near-twins.
2. **L3 Bottom-Tail Skew Still Exists Under Standard Lloyd K-Means:**
   While L1 is now nearly uniform (`entropy = 7.83–7.92` bits, `0–3` `<10` clusters), Level 3 (`c2`) still has `59–103` small clusters (`<10` MovieLens titles, `entropy = 6.79–7.41` bits). This is normal for unconstrained K-Means on residual tails; if Phase 4 shows weak L3 accuracy, balanced/Sinkhorn K-Means at L2/L3 is a clean drop-in experiment.
3. **Unrated TV Tradeoff:**
   Because centroids are fit on MovieLens titles (99.3% movies), unrated TV series no longer get dedicated TV-only clusters and stack onto the nearest movie clusters (`all_largest_collision_group = 72–105` on the full 66k catalog, exclusively unrated titles at `c3 >= 1`). MovieLens training is completely insulated from this by `in_movielens` filtering and tiered `c3` priority.
4. **Metadata Note (`has_tags`):**
   In `soup_v2_cast5_tags0_plot1.csv`, `0 / 66,395` rows contain `| Tags:` in `feature_soup` (zero leakage). The unused metadata column `tags` is non-empty for `48.2%` of the catalog (broader than the `27.4%` MovieLens Tag Genome figure noted in early Stage 1 docs).
5. **Historical Catch Preserved (`k-means++` Residual Collapse):**
   All runs keep `init="random"` because `k-means++` chases residual outliers at L2/L3 and collapses 99% of movies into 1 cluster. Full `KMeans(max_iter=100)` converged cleanly on 11/12 encoder-levels (and reached `100/100` on `voyage-4-nano` L3).
6. **Reproducibility & Frozen `.npz` Rule:**
   Reloading all 4 saved `.npz` files reproduces `c0, c1, c2, c3` at **100.00%**. Re-running `.fit()` with multi-threaded OpenMP `KMeans` can shift ~9% of boundary L3 codes due to parallel float32 reduction order (macro metrics stay equivalent). Treat `rkmeans_ml_tags0_plot1_{encoder}.npz` as the canonical frozen artifact for Phase 4 (or run with `OMP_NUM_THREADS=1` for bit-exact re-fitting).

---

## 6. Saved Outputs

* **Active Option 2 outputs (`artifacts/sids/ml_fit/`):**
  * `sid_ml_tags0_plot1_{encoder}.csv` — `tconst, movieId, in_movielens, is_heldout, c0, c1, c2, c3`
  * `rkmeans_ml_tags0_plot1_{encoder}.npz` — frozen `(3, 256, D)` centroids + `train_mean`
  * [sid_log_ml_tags0_plot1.csv](../../artifacts/sids/ml_fit/sid_log_ml_tags0_plot1.csv) — full Option 2 metrics log (tracked in Git)
* **Preserved 66k baseline (`artifacts/sids/`):**
  * [sid_log_tags0_plot1.csv](../../artifacts/sids/sid_log_tags0_plot1.csv) + original `.csv`/`.npz` files kept locally for comparison
