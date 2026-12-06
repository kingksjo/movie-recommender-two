# Phase 4 Design Spec: GRID Retriever & Phase 5 Mini-GenRec Roadmap

**Goal of Phase 4:** Train a small Encoder-Decoder Transformer **from scratch** on MovieLens-32M watch histories expressed purely as 3-token Semantic IDs (`<c0, c1, c2>`), and answer two make-or-break questions:
1. **Do Semantic IDs beat a Random-ID baseline** on seen movies (`Recall@10`, `NDCG@10`)?
2. **Can a frozen-centroid SID model recommend our 100 brand-new held-out movies on Day 1** (where a Random-ID model scores `0.0%`)?

---

## 1. How Phase 4 Learns & Recommends (GRID Retrieval)

Unlike a pretrained LLM, the Phase 4 model does **not** read English words. Its entire vocabulary is just **`768` offset SID tokens** (`c0`: `0..255`, `c1`: `256..511`, `c2`: `512..767`, plus `<pad>/<bos>/<eos>`).

```mermaid
flowchart TB
    subgraph INPUT["1. User Watch History (MovieLens-32M)"]
        H1["Inception\n<12, 44, 9>"] --> H2["Interstellar\n<169, 191, 57>"] --> H3["Arrival\n<169, 191, 83>"]
    end

    subgraph MODEL["2. Small Encoder-Decoder Transformer (From Scratch)"]
        ENC["Encoder\nReads sequence of offset SID tokens\nLearns collaborative taste transitions"]
        DEC["Decoder\nPredicts next address left-to-right:\nP(c0 | hist) -> P(c1 | hist, c0) -> P(c2 | hist, c0, c1)"]
        ENC --> DEC
    end

    subgraph SERVE["3. Inference & Lookup"]
        BEAM["Free-Form Beam Search (width = 50+)\nGenerates Top-50 <c0, c1, c2> addresses"]
        LUT["SID Lookup Table (Option 2 ml_fit)\nMaps <c0, c1, c2> -> Movie Titles\n(lookup-time tie-breaking on collisions)"]
        RANK["Top-K Ranked Recommendations\nScored by Recall@10 & NDCG@10"]
        BEAM --> LUT --> RANK
    end

    INPUT --> ENC
    DEC --> BEAM
```

### Why the Model Learns Real Taste (Not Just "Similar Genres")
- **Collaborative signal:** Minimizing cross-entropy across millions of real user timelines teaches cross-genre bridges (e.g., *Nolan sci-fi* `c0=169` → *Tarantino thrillers* `c0=42`) and session momentum.
- **Semantic sharing:** Because *Interstellar* (`<169, 191, 57>`) and *Arrival* (`<169, 191, 83>`) share `c0=169` and `c1=191`, every interaction updates those shared token embeddings — transferring behavioral knowledge to rare and cold-start movies in the same neighborhood.
- **What learns vs. what stays frozen:** The `movie -> <c0, c1, c2>` lookup table stays **frozen** from Stage 3; the Transformer's **768 token embeddings and attention weights** are what learn.

---

## 2. Locked Engineering Rules for Phase 4

| Rule | Locked Decision | Why |
|---|---|---|
| **Token length** | Predict **3 tokens `<c0, c1, c2>`** (not 4 with `c3`) | Avoids the **Cold-Start `c3` Trap**: held-out near-twins get `c3 >= 1` (unseen during training). Resolving colliding buckets at lookup time keeps cold-start twins reachable. |
| **Offset vocabulary** | `c0` in `[0..255]`, `c1` in `[256..511]`, `c2` in `[512..767]` | Prevents `c0=10`, `c1=10`, and `c2=10` from sharing one embedding vector. |
| **Input SID table** | `artifacts/sids/ml_fit/sid_ml_tags0_plot1_{encoder}.csv` (`in_movielens == True`) | Zero dead MovieLens clusters, highest L1 entropy (`7.83–7.92` bits), and clean `c3` priority. |
| **Training augmentation** | **Sliding windows** over each user's time-ordered history | Single largest accuracy gain in Snap's GRID handbook (`+33%` relative Recall@10). |
| **Leakage guard** | Remove all `100` `heldout_ids.csv` movies from training windows | Guarantees the Transformer never sees a held-out movie during training. |
| **Mandatory baseline** | **Random-ID baseline** (random `<r0, r1, r2>`, identical model & windows) | Proves whether semantic structure beats arbitrary hierarchical IDs. |
| **Partner parity** | Partner's `tags1_plot1` lane should also run **Option 2 (MovieLens-only fit)** | Keeps `tags0_plot1` vs. `tags1_plot1` apples-to-apples in Phase 4. |

### Two Open Choices to Lock Before Training Run #1
1. **Rating threshold for positive interactions:**
   - **Implicit (all ratings):** Closest to GRID's Amazon review setup; preserves all `~222k` held-out test cases.
   - **Positive-only (`rating >= 3.5` or `4.0`):** Trains the model to predict movies the user *enjoyed* rather than hated. *(Check how many of the 100 held-out movies retain >= 50 positive test cases before locking.)*
2. **Cold-start lookup strategy (Ablation):**
   - **Exact 3-token lookup:** Relies on compositional generalization (since `99/100` held-out movies on `voyage-4-nano` occupy a brand-new `<c0, c1, c2>` trio).
   - **Level-2 `(c0, c1)` prefix expansion fallback:** Because `76–77 / 100` held-out movies share `(c0, c1)` with seen MovieLens titles, expanding top predicted `(c0, c1)` streets to include fresh/cold-start items gives a clean fallback if exact 3-token beam search under-predicts unseen blocks.

---

## 3. Day-1 New Release Cold-Start Flow (Zero Retraining)

When a movie releases tomorrow with **0 user ratings**, the Phase 4 model does **not** need retraining:

```mermaid
sequenceDiagram
    participant TMDB as TMDB / Catalog Sync
    participant ENC as Frozen Stage 2 Encoder
    participant Q as Frozen Stage 3 Centroids (.npz)
    participant LUT as Live SID Lookup Table
    participant GRID as Trained Phase 4 Transformer

    TMDB->>ENC: New movie metadata -> feature_soup
    ENC->>Q: Unit-normalized embedding vector (~10ms)
    Q->>LUT: Assign <c0, c1, c2> -> Insert 1 new row
    Note over GRID: Zero retraining required
    GRID->>LUT: Beam Search predicts Top-50 <c0, c1, c2>
    LUT-->>GRID: Surfaces new movie immediately on Day 1
```

---

## 4. Phase 5 Roadmap: Multi-Generator Retrieval + 1-GPU "Mini-GenRec"

### Why Phase 4 Alone Isn't Enough ("The Florence Pugh Problem")
A single 3-token postal address (`24` bits) is dominated by genre, plot, and tone rather than one cast member. In our actual Option 2 `voyage-4-nano` SIDs:
- *Midsommar* (`c0=238`), *Little Women* (`c0=176`), *Black Widow* (`c0=74`), *Puss in Boots* (`c0=54`), and cold-start *We Live in Time (2024)* (`c0=163`) land in **five different `c0` cities**.
- A SID-only Phase 4 model has no explicit `"Florence Pugh"` token linking those 5 genres.

### Realistic 1-GPU Architecture (Fits on a Single Colab T4 / L4)
Instead of replicating Netflix's 10B-parameter cluster, Phase 5 combines **parallel candidate retrieval** with a lightweight **1.5B–3B QLoRA prefill-only ranker**:

```mermaid
flowchart TB
    USER["User History\n(Movies + Star Ratings + Cast/Directors)"]

    subgraph STEP1["Step 1: Multi-Generator Retrieval (~70-90 Candidates)"]
        G1["Generator 1: Phase 4 GRID\n~50 sequential SID candidates"]
        G2["Generator 2: Entity Graph Lookup\n~20 candidates from favorite actors/directors\n(catches Florence Pugh across all genres!)"]
        G3["Generator 3: Dense Content NN\n~20 Stage 2 embedding neighbors"]
    end

    MERGE["Deduplicated Candidate Pool (~70-90 Movies)\nIncludes Day-1 Cold-Start Releases"]

    subgraph STEP2["Step 2: 1-GPU Mini-GenRec Ranker (Phase 5)"]
        CTX["Context Engineering (CPU)\nLast 15-20 rated titles + top cast/director\nCompressed to ~350-450 tokens"]
        LLM["Qwen2.5-1.5B / 3B (4-bit QLoRA)\nPrefill-Only (1 forward pass -> user vector u)"]
        HEAD["Content Scoring Head\nScore(i) = u · (W * frozen_stage2_emb_i)\nWorks on Day-1 cold-start with zero item IDs!"]
        CTX --> LLM --> HEAD
    end

    TOP10["Final Top-10 Personalized Recommendations"]

    USER --> G1 & G2 & G3
    G1 & G2 & G3 --> MERGE
    USER --> CTX
    MERGE --> HEAD --> TOP10
```

| Phase | Compute Target | Estimated Run Time | Goal |
|---|---|---|---|
| **Phase 4 (GRID)** | 1 Colab T4 / L4 GPU | ~30–90 min per encoder | Prove SIDs beat Random IDs & measure Day-1 cold-start Recall@10 |
| **Phase 5a (Entity + Zero-Shot Check)** | Local CPU / small LLM API | Minutes | Measure lift from adding cast/director retrieval + text reranking |
| **Phase 5b (Mini-GenRec QLoRA)** | 1 Colab L4 (24 GB) or T4 (16 GB) | ~1–4 hrs (50k–100k timelines) | Train prefill-only dot-product ranker over Top-70 candidates |
