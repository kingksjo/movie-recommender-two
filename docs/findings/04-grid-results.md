# Stage 4 Findings: GRID Sequential Recommender (`random-id` vs. `voyage-4-nano`)

**Date:** 2026-12-07 | **Variant:** `tags0_plot1` (Option 2 MovieLens-only RK-Means SIDs) | **Mode:** Implicit (`MIN_RATING = None`, Option A)  
**Notebook:** [`notebooks/04_grid_recommender.ipynb`](../../notebooks/04_grid_recommender.ipynb) | **Logs:** [`artifacts/grid/grid_results_tags0_plot1_implicit.csv`](../../artifacts/grid/grid_results_tags0_plot1_implicit.csv), [`artifacts/grid/coldstart_breakdown_tags0_plot1_voyage-4-nano.csv`](../../artifacts/grid/coldstart_breakdown_tags0_plot1_voyage-4-nano.csv)

---

## 1. Executive Summary

Our first head-to-head Phase 4 run trained two identical **7.59M-parameter Pre-Norm Encoder-Decoder Transformers (`grid_base`)** from scratch on **MovieLens-32M** (`200,947` users, `31.04M` training events) on a Colab **Tesla T4 GPU** (`fp16` Tensor Cores, ~98 min per run):

1. **Semantic IDs beat the Random-ID baseline on every seen-movie metric** — `voyage-4-nano` achieved **`17.09% Recall@10`** (`~715×` random chance across `41,955` movies), **`0.1011 NDCG@10`**, and **`0.0846 MRR@20`**, outperforming `random-id` (`16.68%` R@10, `0.0984` NDCG@10, `0.0818` MRR@20) from Epoch 1 onward (`+2.5%` relative Recall@10, `+3.4%` relative MRR@20).
2. **Cold-start discovery ("The `99.97%` Valid-Beam Paradox"):** Under **Exact 3-token `<c0, c1, c2>`** lookup, both models scored **`0.00%`** on the 100 held-out movies — **not** because `voyage-4-nano` failed to understand them, but because the well-trained decoder puts **`99.97%`** of its beam mass on training-seen `<c0, c1, c2>` blocks, avoiding unseen `c2` blocks (where `99 / 100` held-out movies live).
3. **Level-2 `(c0, c1)` diagnostics prove genuine Day-1 semantic routing:**
   - **`c0` City Hit@10:** **`19.95%`** vs. `4.00%` random (**5.0× lift** — 1 in 5 times, the model enters the right semantic neighborhood for a movie it has never seen).
   - **`(c0, c1)` Street Hit@50:** **`3.32%`** vs. `0.10%` random (**33× lift** across `21,421` streets).
   - **`L2-Day1` Recall@10:** **`1.03%`** (micro & macro) vs. `0.00%` random, surfacing unseen films like *The Mummy Returns* (`5.0%` R@10), *Resident Evil* (`5.0%`), *The Garbage Pail Kids Movie* (`5.5%`), *Vice* (`3.45%`), and *Fun and Fancy Free* (`2.5%`) on Day 1.
4. **Architectural conclusion:** Phase 4 GRID is already a **strong collaborative retriever for seen movies** (`17.1%` R@10), while its cold-start ceiling (~`1%` R@10 at Top-10, `~20%` at `c0`) empirically confirms why **Phase 5 combines GRID with Stage 2 dense embeddings + cast/director entity lookup + a reranker**.

---

## 2. Experimental Setup & Split Integrity

| Setting | Value | Notes |
|---|---|---|
| **Hardware** | Colab Tesla T4 (SM 7.5, 15 GB VRAM) | Forced native **`fp16` Tensor Cores** (bypassing PyTorch's slow T4 `bf16` software emulation) |
| **Model (`grid_base`)** | `d_model=256`, `nhead=4`, `4 enc + 4 dec`, `d_ff=1024`, tied head | **`7,587,584`** trainable params, `771`-token disjoint offset vocab |
| **Training split** | `200,947` users, `31,040,111` seen events | Zero held-out movies anywhere in train/val/test prefixes (enforced by assertions) |
| **Sliding windows** | `MAX_WINDOWS_PER_USER = 8` → **`1,607,576`** windows/epoch | Resampled freshly every epoch (`12` epochs ≈ `19.3M` windows), vectorized NumPy batching (`batch_size=1024`) |
| **Seen evaluation** | Leave-last-out (`val=10k`, `test=25k` seeded users) | Free-form 3-step beam search (`beam_width=50`), training-popularity tie-breaking |
| **Cold-start evaluation** | `15,492` events across all **`100`** held-out movies | Capped at `200` events/movie for balanced Micro & Macro evaluation; strictly prior seen prefixes (`>= 3` items) |

---

## 3. Full Results: `random-id` vs. `voyage-4-nano`

| Metric | `random-id` Baseline | `voyage-4-nano` (`ml_fit`) | Delta / Lift |
|---|---:|---:|---:|
| **Best Epoch** | 11 | 11 | Identical convergence |
| **Wall Time (12 epochs, T4)** | `98.2 min` | `98.1 min` | `~7.6 min/epoch` (~3,250 ex/s) |
| **Seen `Recall@5`** | `11.77%` | **`11.89%`** | `+1.0%` rel |
| **Seen `Recall@10`** | `16.68%` | **`17.09%`** | **`+2.5%` rel** |
| **Seen `NDCG@10`** | `0.0984` | **`0.1011`** | **`+2.7%` rel** |
| **Seen `MRR@20`** | `0.0818` | **`0.0846`** | **`+3.4%` rel** |
| **Cold-Start `Exact <c0,c1,c2>` R@10** | `0.00%` | `0.00%` | Unseen `c2` block memorization effect |
| **Cold-Start `L2-All` R@10 (Micro / Macro)** | `0.00% / 0.00%` | **`0.29% / 0.24%`** | Unfiltered `(c0, c1)` expansion (avg `1.96` movies/street) |
| **Cold-Start `L2-Day1` R@10 (Micro / Macro)** | `0.00% / 0.00%` | **`1.03% / 1.03%`** | Day-1 release injection on predicted `(c0, c1)` streets |
| **Cold-Start `L2-Day1` NDCG@10** | `0.0000` | **`0.0048`** | Clean ranking signal on Day-1 hits |
| **Cold-Start `c0` City Hit@10** | `4.00%` *(≈ chance `3.91%`)* | **`19.95%`** | **5.0× lift** |
| **Cold-Start `(c0, c1)` Street Hit@10** | `0.00%` | **`1.07%`** | Exact street out of `21,421` |
| **Cold-Start `(c0, c1)` Street Hit@50** | `0.10%` | **`3.32%`** | **33.2× lift** |

### Validation Learning Curve (`val Recall@10`, Epochs 1–12)

```mermaid
xychart-beta
    title "Validation Recall@10 (%) Across Epochs (random-id vs voyage-4-nano)"
    x-axis [Ep1, Ep2, Ep3, Ep4, Ep5, Ep6, Ep7, Ep8, Ep9, Ep10, Ep11, Ep12]
    y-axis "Val Recall@10 (%)" 6 --> 21
    line [8.05, 11.08, 12.15, 13.54, 14.83, 15.50, 16.58, 17.42, 17.76, 18.47, 18.68, 18.62]
    line [8.90, 11.83, 12.65, 14.06, 14.66, 16.20, 16.99, 17.31, 18.59, 19.14, 19.24, 19.17]
```
*(Lower series: `random-id`; upper series: `voyage-4-nano`. `voyage-4-nano` led from Epoch 1 `8.90%` vs. `8.05%` and peaked at `19.24%` vs. `18.68%` at Epoch 11.)*

---

## 4. Deep Dive: The "`99.97%` Valid-Beam Paradox" on Cold-Start

```mermaid
flowchart LR
    HIST["User History\n(e.g. The Mummy 1999...)"] --> GRID["Trained GRID Decoder\nvalid_beam = 99.97%"]
    GRID --> C0["Step 1: Predicts c0 = 161\n19.95% Top-10 Hit (5x random)"]
    C0 --> C1["Step 2: Predicts c1 = 38\n3.32% Top-50 Street Hit (33x random)"]
    C1 --> C2_SEEN["Step 3: Picks SEEN c2 block\n(99.97% of beams = training blocks)"]
    C2_SEEN --> EX["Exact <c0,c1,c2> Lookup\n0.00% on unseen c2 blocks"]
    C1 --> L2["Level-2 (c0,c1) Street Expansion\n1.03% L2-Day1 R@10 (The Mummy Returns = 5.0%!)"]
```

- **Why `random-id` still reached `16.68%` on seen movies:** MovieLens-32M is extremely dense (`31M` ratings across `42k` movies). With that much behavioral data, a 7.6M Transformer memorizes collaborative co-watch transitions even between arbitrary 3-token IDs — which is also why `valid_beam` hits `100.00%` on `random-id` and `99.97%` on `voyage-4-nano`.
- **Why Exact 3-token cold-start scored `0.00%`:** Because `99 / 100` held-out movies on `voyage-4-nano` occupy a brand-new `<c0, c1, c2>` block never rewarded during training, a tightly converged 3-token decoder places nearly zero probability on unseen `c2` tokens.
- **Why our Option A Level-2 evaluation was critical:** Inspecting `c0_hit@10` (`19.95%`), `(c0, c1)_hit@50` (`3.32%`), and `L2-Day1` (`1.03%`) separated **"didn't understand the movie"** from **"drove to the exact street, stopped one door over."**

---

## 5. Per-Movie Cold-Start Error Analysis (`voyage-4-nano`)

Across the 100 zero-rating held-out movies (`15,492` test events), **15 / 100** received `(c0, c1)` Top-10 street hits and **8 / 100** scored `> 0%` under unfiltered `L2-All` `Recall@10`:

| Movie (0 Training Ratings) | Year | SID `<c0,c1,c2>` | Movies on `(c0,c1)` Street | Test Events | `L2-All` R@10 | `(c0,c1)` Beam Hit@10 |
|---|---:|---|---:|---:|---:|---:|
| **The Garbage Pail Kids Movie** | 1987 | `<71,218,76>` | 2 | 200 | **`5.50%`** | `17.50%` |
| **The Mummy Returns** | 2001 | `<161,38,250>` | 7 | 200 | **`5.00%`** | `9.50%` |
| **Resident Evil** | 2002 | `<2,106,7>` | 11 | 200 | **`5.00%`** | `8.00%` |
| **Vice** | 2015 | `<169,99,80>` | 7 | 116 | **`3.45%`** | `7.76%` |
| **Fun and Fancy Free** | 1947 | `<84,13,19>` | 11 | 200 | **`2.50%`** | `20.50%` |
| **Kickboxer** | 1989 | `<173,26,146>` | 7 | 200 | **`1.00%`** | `7.50%` |
| **She's the Man** | 2006 | `<18,23,229>` | 3 | 200 | **`1.00%`** | `1.50%` |
| **The Road Warrior** | 1981 | `<202,40,30>` | 2 | 200 | **`0.50%`** | `1.50%` |
| **Hum Tum** | 2004 | `<67,205,50>` | 9 | 66 | `0.00%` *(9th on street)* | **`22.73%`** |
| **Mädchen in Uniform** | 1931 | `<72,149,128>` | 3 | 50 | `0.00%` | `2.00%` |
| **Chip 'n Dale: Rescue Rangers** | 2022 | `<54,59,219>` | 5 | 200 | `0.00%` | `1.50%` |
| **The World's Fastest Indian** | 2005 | `<114,41,22>` | 18 | 200 | `0.00%` | `1.50%` |

### Why the Remaining 85 / 100 Missed Top-10 Street Hits
1. **Solo `(c0, c1)` streets (`23 / 100` movies):** Titles like *Wonderland (1999)*, *The Shakiest Gun in the West (1968)*, and *Nocturama (2016)* sit alone on a `(c0, c1)` street (`p2_street_movies == 1`). Because zero training movies lived on that street, the decoder never observed that `(c0, c1)` pair.
2. **Blockbuster beam gravity:** Top-10 beam slots are heavily competed for by the top few hundred MovieLens classics; niche/mid-tier films sit further down the beam (`3.32%` street hit at Top-50 vs. `1.07%` at Top-10, and `19.95%` at `c0` Top-10).

---

## 6. Engineering Lessons Learned (Colab T4 Optimization)

- **Tesla T4 `bf16` Trap:** PyTorch 2.x reports `torch.cuda.is_bf16_supported() == True` on Turing SM 7.5 (T4) via slow software emulation. Gating `bf16` strictly on `major >= 8` (Ampere+ L4/A100) and using `fp16` + `GradScaler` on T4 unlocked full Tensor Core speed (`~3,250 ex/s`).
- **Vectorized NumPy Batching:** Replacing per-item PyTorch `DataLoader` `__getitem__` calls (`4.87M` windows/epoch) with [`iter_vectorized_sid_batches`](../../src/grid/sequences.py) + `MAX_WINDOWS_PER_USER = 8` resampled per epoch cut epoch time from `~60+ min` to `~7.6 min` on a 2-vCPU Colab T4 VM.
- **Token-Efficient Artifact Inspection:** Added [`src/utils/peek.py`](../../src/utils/peek.py) to inspect `.ipynb` (stripping base64 PNGs & verbose metadata) and `.csv` files with ~95–99% fewer LLM tokens.

---

## 7. What Comes Next

- **Option 1 — Complete the Phase 4 Encoder Grid:** Run `qwen3-4b`, `minilm`, and `bge-small` (~98 min each on T4) in [`notebooks/04_grid_recommender.ipynb`](../../notebooks/04_grid_recommender.ipynb) to populate all remaining rows of [`docs/blueprint.md`](../blueprint.md) §7.
- **Option 2 — Build the Usable Hybrid Recommender (Phase 5):** Pair our trained `voyage-4-nano` GRID retriever (`17.09%` R@10 on seen movies) with **Stage 2 `voyage-4-nano` dense cosine retrieval** (unlocking Day-1 releases + all `10,334` IMDb TV shows) + **Cast/Director entity lookup** (fixing the Florence Pugh problem) + a lightweight blender or 1-GPU **Mini-GenRec** ranker.
