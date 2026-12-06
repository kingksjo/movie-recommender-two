# Semantic ID (RK-Means `3 x 256`) Findings (`tags0_plot1`)

**Variant:** `tags0_plot1` (Plots included, Tags excluded — 66,395 IMDb/TMDB titles)  
**Run Date:** 2026-11-25 | **Split:** 66,295 train / 100 held-out (frozen centroids) | **ID Fingerprint:** `db7a508e21`  
**Source Notebook:** [Movie_SIDs_tags0_plot1.ipynb](Movie_SIDs_tags0_plot1.ipynb) | **Metrics Log:** [outputs/sid_log_tags0_plot1.csv](outputs/sid_log_tags0_plot1.csv)

---

## Executive Summary

> [!IMPORTANT]
> **Status:** Phase 3 is **complete and healthy** across all 4 encoders (`minilm`, `bge-small`, `voyage-4-nano`, `qwen3-4b`).
>
> * **94.4%–97.6%** of all 66,395 movies received a unique 3-token `<c0, c1, c2>` address before de-duplication (`c3`).
> * Every level uses **256 / 256** clusters evenly (largest single bucket at any level is **<1.9%** of the catalog).
> * Every encoder's single largest collision bucket (`12–18` movies) is a genuine franchise or micro-genre — **zero junk drawers**.
> * **`voyage-4-nano`** continues to look like the cleanest all-rounder (`95.3%` unique SIDs, lowest no-plot skew at `38.1%`, strong day-one cold-start placement), with **`qwen3-4b`** right alongside it (`12` max collision group, sharpest thematic `(c0, c1)` neighborhoods).

---

## 1. Critical Catch & Fix: `k-means++` Residual Collapse

Our first run used `MiniBatchKMeans` with default `init="k-means++"`. The diagnostic metrics immediately exposed a classic residual-clustering failure: after Level 1 subtracts centroids, normal movies form a dense cloud around `0` while ~250 oddball outliers sit far away. `k-means++` spent ~250 centroids chasing those outliers and left **1 centroid at `0` that swallowed ~99% of all movies** at Levels 2 and 3.

Switching to **full Lloyd `KMeans(init="random", max_iter=50, n_init=1)`** fixed the collapse completely and ran **~3.5× faster**:

| Encoder | Before (`k-means++`) Unique SIDs | **After (`init="random"`) Unique SIDs** | Before Max Group | **After Max Group** | Before L3 Max Bucket | **After L3 Max Bucket** |
|---|---:|---:|---:|---:|---:|---:|
| `minilm` | 1.7% (1,105) | **97.6% (64,779)** | 897 | **14** | 99.2% | **1.23%** |
| `bge-small` | 1.5% (974) | **97.4% (64,656)** | 1,058 | **18** | 99.4% | **1.09%** |
| `voyage-4-nano` | 13.6% (9,045) | **95.3% (63,244)** | 69 | **14** | 49.8% | **1.86%** |
| `qwen3-4b` | 2.8% (1,844) | **94.4% (62,702)** | 271 | **12** | 99.4% | **1.79%** |

---

## 2. Final SID Metrics (Feeds `blueprint.md` Results Table)

All 4 encoders were fit strictly on the **66,295 non-held-out** titles (`SEED = 42`, `3 × 256`), then the **100 held-out cold-start movies** from [../heldout_ids.csv](../heldout_ids.csv) were assigned using frozen centroids.

| Encoder | Dims | Unique 3-Tok SIDs | % Unique | Collided Items (`c3>0`) | Largest Group | Codebook Use (L1/L2/L3) | Max Bucket % (L1/L2/L3) | Residual Energy (L1→L2→L3) | Held-Out 3-Tok Overlap | Fit Time |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|
| **`minilm`** | 384 | 64,779 | **97.6%** | 1,616 | 14 | 256 / 256 / 256 | 0.95 / 1.27 / 1.23 | `0.591 → 0.509 → 0.459` | 3 / 100 | 35.5s |
| **`bge-small`** | 384 | 64,656 | **97.4%** | 1,739 | 18 | 256 / 256 / 256 | 0.79 / 1.07 / 1.09 | `0.318 → 0.281 → 0.256` | 3 / 100 | 41.3s |
| **`voyage-4-nano`** | 2048 | 63,244 | **95.3%** | 3,151 | 14 | 256 / 256 / 256 | 0.97 / 1.14 / 1.86 | `0.472 → 0.406 → 0.369` | 5 / 100 | 177.6s |
| **`qwen3-4b`** | 2560 | 62,702 | **94.4%** | 3,693 | **12** | 256 / 256 / 256 | 0.88 / 1.55 / 1.79 | `0.487 → 0.430 → 0.396` | 7 / 100 | 214.0s |

---

## 3. Visual Metric Summary & Reading Notes

### A. Uniqueness & Worst-Case Collision Group

```mermaid
xychart-beta
    title "Unique 3-Token SIDs % (Higher = Fewer Collisions)"
    x-axis ["minilm", "bge-small", "voyage-4-nano", "qwen3-4b"]
    y-axis "% Unique (of 66,395)" 85 --> 100
    bar [97.6, 97.4, 95.3, 94.4]
```

```mermaid
xychart-beta
    title "Largest Single (c0, c1, c2) Collision Group (Lower is Better)"
    x-axis ["minilm", "bge-small", "voyage-4-nano", "qwen3-4b"]
    y-axis "Movies in Largest Bucket" 0 --> 22
    bar [14, 18, 14, 12]
```

### B. No-Plot Concentration in Top-5 L1 Codes (Skew Check)

```mermaid
xychart-beta
    title "% of 986 No-Plot Movies in Top-5 L1 Codes (Lower = Less Skew)"
    x-axis ["minilm", "bge-small", "voyage-4-nano", "qwen3-4b"]
    y-axis "% in Top-5 c0 Codes" 0 --> 70
    bar [44.1, 61.3, 38.1, 54.5]
```

| Skew Diagnostic | `minilm` | `bge-small` | `voyage-4-nano` | `qwen3-4b` | Visual (`No-Plot Top-5`) |
|---|---:|---:|---:|---:|---|
| **`c0 ↔ has_plot` Cramér's V** *(lower = cleaner)* | 0.458 | 0.621 | **0.364** | 0.664 | — |
| **No-plot % in top-5 L1 codes** *(lower = cleaner)* | 44.1% | 61.3% | **38.1%** | 54.5% | `███████████████` 38.1% (`voyage`) |
| **`c0 ↔ has_tags` (unused in soup)** | 0.528 | 0.639 | 0.624 | 0.652 | *(catalog era/type effect — see note)* |

> [!NOTE]
> **Two key reading notes so the charts aren't misread:**
> 1. **Why `bge-small`'s residual energy (`0.256`) looks lowest:** Not because it quantizes better — its raw embedding space is tightly squeezed (`rand_cos = 0.589`), so any cluster center is automatically closer to all points. The **downward slope** across `L1 → L2 → L3` is what confirms healthy multi-level quantization.
> 2. **Why `c0 ↔ has_tags` is `~0.53–0.65` even though tags are NOT in the soup:** In IMDb/MovieLens, tags exist almost exclusively on pre-2020 theatrical movies (only `0.7%` of TV series and `4.6%` of 2020s movies have tags). Because `c0` naturally separates TV series from movies and older eras from 2020s releases, `c0` indirectly correlates with `has_tags` — this is normal catalog structure, not leakage.

---

## 4. Qualitative Proof (Step 7 Sanity Checks)

### A. Largest Collision Buckets Are Genuine Near-Twins (Not Junk)

| Encoder | Largest Bucket Size | What's Inside |
|---|---:|---|
| `minilm` | 14 | 14 *Aurora Teagarden Mysteries* TV movies |
| `bge-small` | 18 | 18 *Pokémon* animated films |
| `voyage-4-nano` | 14 | 14 *Columbo* TV movies (no plots) |
| `qwen3-4b` | 12 | 12 Mount Everest / alpine climbing documentaries (*The Alpinist*, *14 Peaks*, *Meru*, *Death Zone*, *Mountain Queen*...) |

### B. Anchor Film `(c0, c1)` Hierarchy Check

| Anchor Film | `voyage-4-nano` `(c0, c1)` Neighbors | `qwen3-4b` `(c0, c1)` Neighbors |
|---|---|---|
| **Interstellar (2014)** | *The Martian (2015)*, *2001: A Space Odyssey (1968)* | *Prometheus*, *Star Trek (2009)*, *Oblivion*, *Star Trek Into Darkness*, *John Carter* |
| **Slow Horses (2022)** | *Alex Rider*, *The Undeclared War*, *Cobra*, *Intelligence*, *Spy* | *Bodyguard*, *Black Doves*, *The Diplomat*, *Secret Service*, *The Secret Agent* |
| **The Brutalist (2024)** | *The Apprentice*, *September 5*, *Reagan*, *Oh, Canada*, *Waltzing with Brando* | *Tár*, *The Lost Daughter*, *The Room Next Door*, *My Salinger Year*, *Seven Veils* |
| **X (2022)** | *Succubus (2024)* | *Hellraiser (2022)* |

### C. Cold-Start Day-One Check (Unseen Held-Out Movies Assigned With Frozen Centroids)

| Held-Out Movie (Never Seen in `.fit()`) | `voyage-4-nano` Seen `(c0, c1)` Neighbors | `qwen3-4b` Seen `(c0, c1)` Neighbors |
|---|---|---|
| **The Mummy Returns (2001)** | *The Scorpion King (2002)*, *Black Knight*, *Dungeons & Dragons* | *(unique `(c0, c1)` — shares `c0` with ~250 adventure/fantasy films)* |
| **Resident Evil (2002)** | *Dawn of the Dead*, *Resident Evil: Apocalypse*, *Land of the Dead*, *The Plague* | *Planet Terror*, *Resident Evil: Apocalypse*, *Land of the Dead*, *House of the Dead*, *Pontypool* |
| **Silver Linings Playbook (2012)** | *Don Jon*, *Trainwreck*, *It's Complicated*, *Café Society*, *Wonder Wheel* | *The Descendants*, *Paterson*, *Young Adult*, *The Hollars*, *The Land of Steady Habits* |
| **American History X (1998)** | *Alpha Dog*, *Bad Boys (1983)* | *King of New York*, *South Central*, *Redemption*, *First Time Felon* |
| **The Cabin in the Woods (2011)** | *(unique `(c0, c1)` — shares `c0` with ~250 horror/thriller films)* | *Beyond the Woods*, *Indigenous*, *Pledge*, *Pitchfork*, *Muck* |

> [!TIP]
> **Why occasional `(c0, c1)` neighborhoods show `0` seen neighbors:** With `256 × 256 = 65,536` `(c0, c1)` pairs for `66,395` movies, the average `(c0, c1)` bucket holds ~1 movie. Those held-out films still share their Level-1 `c0` code with ~250 semantically similar seen movies, which is how the sequence model in Notebook 4 generalizes to them.

---

## 5. Saved Artifacts & Next Phase

All outputs are saved in [outputs/](outputs/):
* `sid_tags0_plot1_{minilm,bge-small,voyage-4-nano,qwen3-4b}.csv` — `tconst, movieId, c0, c1, c2, c3, is_heldout` (supports both 4-token extra-digit de-dup and 3-token lookup-time tie-break in Notebook 4).
* `rkmeans_tags0_plot1_{minilm,bge-small,voyage-4-nano,qwen3-4b}.npz` — frozen `(3, 256, D)` centroids for assigning future day-one titles without retraining.
* [sid_log_tags0_plot1.csv](outputs/sid_log_tags0_plot1.csv) — full metrics log.

```mermaid
flowchart TB
    n0["<b>Phase 1: Frozen Soup</b><br/>DONE — 66,395 titles, tags0_plot1"]
    n1["<b>Phase 2: 4x Embeddings</b><br/>DONE — voyage-4-nano & qwen3-4b lead"]
    n2["<b>Phase 3: RK-Means 3x256 SIDs</b><br/>DONE — 94.4–97.6% unique, zero collapse"]
    n3["<b>Phase 4: Notebook 4 (GRID)</b><br/>NEXT — Random-ID baseline + 4 SID runs, Recall@10 & NDCG@10"]
    n0 --> n1 --> n2 --> n3
```
