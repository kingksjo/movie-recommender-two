# Embedding Evaluation Findings (`tags0_plot1`)

**Variant:** `tags0_plot1` (Plots included, Tags excluded — 66,395 IMDb/TMDB titles)  
**Run Date:** 2026-11-24 | **Hardware:** Colab GPU | **ID Fingerprint:** `db7a508e21` | **Soup Fingerprint:** `1bd2270bf9`  
**Source Notebook:** [02_embeddings.ipynb](../../notebooks/02_embeddings.ipynb) *(ran in Google Colab GPU)* | **Run Log:** [embed_log_tags0_plot1.csv](../../artifacts/embeddings/embed_log_tags0_plot1.csv) | **Local Verification Script:** [`src/eval/embed_eval.py`](../../src/eval/embed_eval.py) (`python -m src.eval.embed_eval`)

---

## Executive Summary

> [!IMPORTANT]
> **Verdict:** **`voyage-4-nano`** is the best overall pick moving forward (highest curated probe score, 2.5× faster and 6.5× less VRAM than Qwen3-4B), with **`qwen3-4b`** as the quality ceiling to beat on cold-start `Recall@10` / `NDCG@10` in Notebook 4.
>
> Both modern encoders crush `all-MiniLM-L6-v2` and `bge-small-en-v1.5` — cutting title-word lexical traps by **~5×** and nearly **doubling** genre coherence on the 100 unseen cold-start movies. Keep all 4 `.npy` files for Notebooks 3 & 4 so the downstream GRID results table directly tests whether this huge neighbor-quality gap translates into higher recommendation recall.

---

## 1. Technical & Run Verification

All 4 embedding matrices passed every technical sanity check (`float32`, `0` NaN/inf, `norm_min = norm_max = 1.0000`, `0` duplicate vectors, `0 / 66,395` soup reproduction mismatches).

| Encoder | File | Shape | Prompt | Max Len | Truncated | Time (T4) | Peak VRAM | Disk Size |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`minilm`** | `emb_tags0_plot1_minilm.npy` | `(66395, 384)` | `""` | 256 | 4 (0.006%) | 1.9 min | 0.3 GB | 102 MB |
| **`bge-small`** | `emb_tags0_plot1_bge-small.npy` | `(66395, 384)` | `""` | 512 | 0 (0.000%) | 3.8 min | 0.4 GB | 102 MB |
| **`voyage-4-nano`** | `emb_tags0_plot1_voyage-4-nano.npy` | `(66395, 2048)` | `"Represent the document for retrieval: "` | 512 | 0 (0.000%) | 39.3 min | 1.3 GB | 544 MB |
| **`qwen3-4b`** | `emb_tags0_plot1_qwen3-4b.npy` | `(66395, 2560)` | `""` *(fp16, left-pad)* | 512 | 0 (0.000%) | 97.6 min | 8.4 GB | 680 MB |

> [!NOTE]
> **Truncation was NOT a confounder:** Only **4 of 66,395** soups exceeded MiniLM's 256-token cap (`mean = 130.8`, `p99 = 208`, `max = 328`). The gap between MiniLM/BGE and Voyage/Qwen is genuine semantic capacity, not plot cutoff.

---

## 2. Visual Performance Comparison

### A. Curated 25-Probe Scoreboard: `tags0_plot1` (Yours) vs. Variant A (`tags1_plot1`)

Average number of expected films appearing in the top-10 nearest neighbors across 25 curated probes:

```mermaid
xychart-beta
    title "Shared 25-Probe Top-10 Avg Hits (Higher is Better)"
    x-axis ["minilm", "bge-small", "qwen3-4b", "voyage-4-nano"]
    y-axis "Avg Hits in Top-10" 0 --> 3.6
    bar [1.40, 1.64, 2.76, 3.16]
```

| Encoder | Variant A (`tags1_plot1`) | Your Run (`tags0_plot1`) | Delta (Dropping Tags) | Win / Tie / Loss (Yours vs. A) | Visual (`tags0_plot1`) |
|---|---:|---:|---:|---|---|
| **`voyage-4-nano`** | **3.28** | **3.16** | −0.12 | 3W · 16T · 6L | `███████████████████████████████▌` 3.16 |
| **`qwen3-4b`** | **2.80** | **2.76** | **−0.04** | **9W** · 8T · 8L | `███████████████████████████▌` 2.76 |
| **`bge-small`** | 1.92 | 1.64 | −0.28 | *(leaned on tags)* | `████████████████▍` 1.64 |
| **`minilm`** | 1.52 | 1.40 | −0.12 | *(leaned on tags)* | `██████████████` 1.40 |

> [!TIP]
> **Why `tags0_plot1` vs. Partner's Variant A (`tags1_plot1`) is a strong win for the tagless lane:**
> * **Modern encoders barely need tags:** `qwen3-4b` was virtually flat (`−0.04`, winning 9 probes vs. 8 losses) and `voyage-4-nano` tied on 16/25 probes (`−0.12`). Only the smaller encoders (`bge-small`, `minilm`) leaned on explicit tag keywords as a crutch.
> * **The 25-probe set is Variant A's best-case turf:** Nearly all 25 probes are iconic pre-2020 films (inside the **27.4%** of the catalog with MovieLens tags), where vibe tags like `mind-bending` give Variant A a slight edge on classics (*Contact*, *Inception*, *The Matrix*, *Oldboy*, *The Shining*).
> * **Honest cold-start & no coverage skew:** On the other **72.6%** of the catalog (**95.4%** of 2020s titles, and **100%** of brand-new day-one releases), tags don't exist — so `tags0_plot1` avoids both rating-derived Tag Genome leakage and tagged-vs-untagged clustering skew (to be checked directly in Notebooks 3 & 4).

---

### B. 100 Held-Out Cold-Start Movies: Semantic Coherence vs. Lexical Traps

Evaluated directly on the 100 unseen movies in [heldout_ids.csv](../../data/manifests/heldout_ids.csv):

```mermaid
xychart-beta
    title "Held-Out Cold-Start Genre Jaccard (Higher is Better)"
    x-axis ["minilm", "bge-small", "voyage-4-nano", "qwen3-4b"]
    y-axis "Genre Jaccard (0-1)" 0 --> 0.7
    bar [0.326, 0.364, 0.560, 0.601]
```

```mermaid
xychart-beta
    title "Top-5 Lexical Trap Rate % (Lower is Better)"
    x-axis ["minilm", "bge-small", "voyage-4-nano", "qwen3-4b"]
    y-axis "% of Top-5 Neighbors" 0 --> 30
    bar [27.0, 22.8, 5.6, 4.8]
```

| Metric (100 Held-Out Movies, Top-10 Neighbors) | `minilm` | `bge-small` | `voyage-4-nano` | `qwen3-4b` | Best |
|---|---:|---:|---:|---:|---|
| **Genre Jaccard overlap** *(higher = better)* | 0.326 | 0.364 | 0.560 | **0.601** | `qwen3-4b` |
| **Media-type purity** *(movie → movie)* | 84.5% | 86.3% | **93.7%** | 92.7% | `voyage-4-nano` |
| **Shared Director rate** | 2.3% | 2.5% | 5.1% | **6.4%** | `qwen3-4b` |
| **Shared Cast rate** | 5.6% | 6.5% | **15.4%** | 13.6% | `voyage-4-nano` |
| **Median Release-Year Gap** *(lower = better)* | 6.5 yrs | 6.5 yrs | 5.0 yrs | **3.5 yrs** | `qwen3-4b` |
| **Lexical Trap Rate (top-5)** *(lower = better)* | 27.0% | 22.8% | 5.6% | **4.8%** | `qwen3-4b` |

*Definition of **Lexical Trap**: a top-5 neighbor that shares a non-stopword title word with the query while having low/no genre overlap (`< 0.34` Jaccard).*

---

## 3. Embedding Space Geometry (Why It Matters for RK-Means)

Before Notebook 3 fits **RK-Means `3 × 256`**, we measured how spread out (isotropic) each embedding space is across 5,000 random movie pairs and 4,000-row PCA:

| Geometry Metric | `minilm` (384d) | `bge-small` (384d) | `voyage-4-nano` (2048d) | `qwen3-4b` (2560d) | What It Means for SIDs |
|---|---:|---:|---:|---:|---|
| **Random-pair cosine mean** | 0.242 | **0.589** *(cramped!)* | 0.335 | **0.329** | Lower = better spread on hypersphere |
| **Top-1 neighbor cosine mean** | 0.658 | 0.813 | 0.705 | 0.695 | Raw similarity of closest match |
| **Separation Margin** *(Top-1 − Rand)* | 0.416 | **0.223** *(narrow)* | **0.370** | 0.366 | Wider margin = cleaner K-Means clusters |
| **PCA dims for 50% / 90% variance** | 47 / 168 | 50 / 226 | 45 / **340** | 58 / **543** | Qwen uses more dims; Voyage is more compact |
| **No-plot ghetto rate** *(986 no-plot titles)* | **44.8%** | 76.7% *(worst)* | 64.6% | 50.5% | % of no-plot neighbors that also lack plots |

**Key geometric findings:**
* **`bge-small` is heavily anisotropic:** Random unrelated movies already have `0.589` cosine similarity, squeezing all 66k titles into a narrow cone (`margin = 0.223`) and clustering no-plot movies together (`76.7%`). Expect weaker cluster separation in RK-Means.
* **`voyage-4-nano` and `qwen3-4b` both have healthy geometry** (`rand_cos ≈ 0.33`, `margin ≈ 0.37`). Voyage packs 90% of its variance into `340` principal components (vs. Qwen's `543`), which can make 3-level RK-Means centroids slightly tighter, while Qwen handles missing plots significantly better (`50.5%` vs. `64.6%`).

---

## 4. Side-by-Side Qualitative Proof (Custom Spot-Check Titles)

Nothing shows the tier gap more clearly than the actual top neighbors returned on your spot-check titles:

### `Slow Horses (2022)` — *Expected: British spy / MI5 thrillers*
| Encoder | Top Neighbors Returned | Assessment |
|---|---|---|
| `minilm` | Mare of Easttown, **Horse Girl**, Alex Rider, **Fresh Horses**, **Calm with Horses** | Failed — matched literal word `"Horses"` |
| `bge-small` | **Wild Horse Nine**, **The Sheep Detectives**, **Wolf King**, Death Valley, **Mammals** | Failed — matched animals! |
| **`voyage-4-nano`** | **Treason**, **The Agency**, **MI-5**, **Secret Service**, **Deep State** | Spot-on espionage / MI5 thrillers |
| **`qwen3-4b`** | **The Ipcress File**, **Spy City**, **Secret Service**, **The Night Manager**, **MI-5** | Spot-on prestige British spy thrillers |

### `The Brutalist (2024)` — *Expected: post-war prestige dramas / period epics*
| Encoder | Top Neighbors Returned | Assessment |
|---|---|---|
| `minilm` | **American Carnage**, **In a Violent Nature**, **Butchers**, How to Make a Killing, **Humane** | Failed — read `"Brutalist"` as brutal gore horror |
| `bge-small` | **The Survivalist**, **The Boogeyman**, **Road House**, The Siege, **Bagman** | Failed — action/horror trap |
| **`voyage-4-nano`** | Waltzing with Brando, **Babylon**, **Architecton**, Megalopolis, It Ends with Us | Strong — prestige drama + architecture |
| **`qwen3-4b`** | **Babylon**, **Oppenheimer**, **The Fabelmans**, Eden | Best — exact prestige period-epic cluster |

### `X (2022)` — *Expected: Ti West / Mia Goth trilogy (`Pearl`, `MaXXXine`) & slasher horror*
| Encoder | Top Neighbors Returned | Assessment |
|---|---|---|
| `minilm` | **Xeno**, **The X-Files**, **X (2011)**, **Xtreme**, **Project X** | Failed — matched literal letter `"X"` |
| `bge-small` | Girl Haunts Boy, **Pearl**, Xeno, **Fast X**, **Project X** | Mixed — caught `Pearl`, trapped on `"X"` |
| **`voyage-4-nano`** | **MaXXXine**, **Pearl**, Nix, Grimcutty, Malibu Horror Story | Strong — nailed `#1 MaXXXine`, `#2 Pearl` |
| **`qwen3-4b`** | **Pearl**, **Scream (2022)**, **MaXXXine**, **Texas Chainsaw Massacre (2022)**, **Scream VI** | Best — trilogy + exact modern slasher cohort |

### `The Housemaid (2025)` — *Expected: domestic psychological thrillers*
| Encoder | Top Neighbors Returned | Assessment |
|---|---|---|
| `minilm` | The Housemaid (2021), **The Handmaid's Tale (1990)**, **The Handmaid's Tale (2017)**, The Housemaid (2010), The Housemaid (2016) | Title-word trap (`Housemaid` / `Handmaid`) |
| `bge-small` | The Housemaid (2021), **Maid**, **The House**, The Stranger in My Home, Dolly | Title-word trap (`Maid` / `House`) |
| **`voyage-4-nano`** | The Housemaid (2021), The Maid's Room, **Follow Her**, The Housemaid (2010), Maddie's Secret | Mostly relevant thrillers, slight title pull |
| **`qwen3-4b`** | **Don't Worry Darling**, The Maid, The Woman in the Yard, The Mistress, The Home | Best — strongest thematic psychological thriller match |

---

## 5. Final Decision & Next Steps

```mermaid
flowchart TB
    n0["<b>Phase 1: Frozen Soup</b><br/>DONE — 66,395 titles, tags0_plot1"]
    n1["<b>Phase 2: 4x Embeddings</b><br/>DONE — voyage-4-nano & qwen3-4b lead"]
    n2["<b>Phase 3: Notebook 3 (SIDs)</b><br/>NEXT — RK-Means 3x256 on non-heldout"]
    n3["<b>Phase 4: Notebook 4 (GRID)</b><br/>Compare Recall@10 & NDCG@10 vs Random-ID"]
    n0 --> n1 --> n2 --> n3
```

### Which encoder wins moving forward?
1. **Primary / Practical Winner: `voyage-4-nano`**
   * Top curated probe score (`3.16` vs `2.76`), strongest cast & media-type cohesion, **2.5× faster** and **6.5× less VRAM** (1.3 GB vs 8.4 GB) — ideal for re-indexing or day-one cold-start tokenization in production, plus native Matryoshka slicing (`512` / `1024`) if smaller vectors are desired later.
2. **Quality Ceiling Challenger: `qwen3-4b`**
   * Highest held-out genre coherence (`0.601`), lowest lexical trap (`4.8%`), tightest era matching (`3.5 yrs`), and least sensitive to missing tags (`−0.04`) or missing plots (`50.5%`). Worth its 8.4 GB VRAM footprint **only if** Notebook 4 shows a clear cold-start `Recall@10` / `NDCG@10` win over `voyage-4-nano`.
3. **Keep `minilm` and `bge-small` in Notebooks 3 & 4**
   * Already embedded on disk; keeping them in the experiment grid lets us directly test whether GRID's Amazon finding (*"bigger text encoders barely matter"*) holds on movie metadata or breaks down due to MiniLM/BGE's lexical traps.
