# **Movie RecSys Blueprint v2 (Living Spec)**

Updated through **Stage 4 (GRID Recommender — `random-id` vs. `voyage-4-nano` complete)** on the active `tags0_plot1` lane (`66,395` titles, `42,055` matched to MovieLens-32M). See [findings/04-grid-results.md](findings/04-grid-results.md) for full Phase 4 results and [phase4-grid-plan.md](phase4-grid-plan.md) for the Phase 5 Mini-GenRec roadmap.

## **1\. The project in one breath**

Build a movie/TV recommender that works like a language model: read a watch history, predict what comes next. The "feature soup" idea (turn a movie's genre, cast, director, plot and tags into one text string so brand-new titles can be addressed on day one) is what the field calls **Semantic IDs (SIDs)**.

Two research families inform the plan:

* **GRID (Snap):** items become short SID codes like `<32, 61, 55>`. A small transformer generates the next item's codes, and beam search turns that into a ranked list. Sits at the **retrieval** stage. This is our MVP path.  
* **GenRec (Netflix):** an LLM reads the history as text, and a scoring head ranks every catalog title in one pass. Sits at the **ranking** stage. This is the later hybrid path.

## **2\. Where we are**

| \# | Step | Status | Artifact / Findings |
| ----- | ----- | ----- | ----- |
| 1 | Get the data: MovieLens histories, IMDb metadata, TMDB plots, tags, held-out list | **Done** (`notebooks/01_data_and_soup.ipynb`) | [pipeline/00-overview.md](pipeline/00-overview.md) |
| 2a | Build the feature soup (`tags0_plot1` frozen; partner runs `tags1_plot1`) | **Done** | `data/processed/soup_v2_cast5_tags0_plot1.csv` |
| 2b | Embed the soups with four encoders (`minilm`, `bge-small`, `voyage-4-nano`, `qwen3-4b`) | **Done** (`notebooks/02_embeddings.ipynb`) | [findings/02-embeddings.md](findings/02-embeddings.md) |
| 3 | Quantize: Option 2 MovieLens-only RK-Means `3 x 256`, tiered `c3` de-dup, centered $R^2$ | **Done** (`src/sid/`, `notebooks/03_semantic_ids.ipynb`) | [findings/03-semantic-ids.md](findings/03-semantic-ids.md) |
| 4 | Build & train GRID small encoder-decoder on 3-token SID sequences | **In Progress (`voyage-4-nano` done; 3 encoders optional)** (`src/grid/`, `notebooks/04_grid_recommender.ipynb`) | [findings/04-grid-results.md](findings/04-grid-results.md) |
| 5 | Baseline: plain random-ID model on the same data | **Done** (`16.68%` Seen R@10 vs `17.09%` `voyage-4-nano`) | [findings/04-grid-results.md](findings/04-grid-results.md) |
| 6 | Cold-start test on the 100 held-out movies | **Done (`voyage-4-nano`)** (`19.95%` `c0` hit@10, `3.32%` `(c0,c1)` hit@50, `1.03%` `L2-Day1` R@10) | [findings/04-grid-results.md](findings/04-grid-results.md) |
| 7 | Context engineering + multi-generator entity retrieval | **Planned** (Phase 5a) | — |
| 8 | Realistic 1-GPU **Mini-GenRec** ranker (1.5B–3B QLoRA + prefill-only content head) | **Parked until Phase 4 MVP is scored** (Phase 5b) | [phase4-grid-plan.md](phase4-grid-plan.md) |

### **What notebook 1 produced (frozen `tags0_plot1` catalog on disk)**

| Item | Result |
| ----- | ----- |
| Catalog | **66,395 titles** (episodes, shorts, videos, and games excluded; vote floor: `> 1,000` IMDb votes; ID fingerprint `db7a508e21`). |
| MovieLens match | **42,055 titles (63.3%)** (`41,955` train + `100` held-out). Remaining `24,340` are unrated IMDb/TV titles (`10,334` unrated TV series). |
| Behaviour kept | 98.9% of ratings survive (~31.6M of 32.0M). About 200,947 users, median 72 ratings each. |
| Tags metadata | Unused in `tags0_plot1` (`0 / 66,395` rows leak `\| Tags:` into `feature_soup`). Raw `tags` metadata column is non-empty for `48.2%` of catalog (`27.4%` in early Genome-focused count; newer 2020s films remain sparse). |
| Plots | ~98.5% coverage from TMDB (`986` titles without plot). |
| Held-out list | **100 seeded movies** (`SEED = 42`, `>= 50` ratings each, all 100 in MovieLens and all 100 have plots) in `data/manifests/heldout_ids.csv`. |

### **Key tracked manifests & local files**

* `data/manifests/id_map.csv` (`tconst`, `movieId`, `tmdbId` — 42,055 rows, tracked)
* `data/manifests/heldout_ids.csv` (100 cold-start movies, tracked)
* `data/manifests/ids_tags0_plot1.csv` (canonical 66,395-row order, tracked)
* `data/processed/soup_v2_cast5_tags0_plot1.csv` (local, git-ignored)
* `artifacts/embeddings/emb_tags0_plot1_*.npy` (local, git-ignored) + `embed_log_tags0_plot1.csv` (tracked)
* `artifacts/sids/ml_fit/sid_ml_tags0_plot1_*.csv` & `rkmeans_ml_*.npz` (local, git-ignored) + `sid_log_ml_tags0_plot1.csv` (tracked)
* `artifacts/grid/grid_results_tags0_plot1_implicit.csv` & `coldstart_breakdown_tags0_plot1_voyage-4-nano.csv` (tracked)

## **3\. Findings, source by source**

| Source | Main findings |
| ----- | ----- |
| **GRID handbook** (Snap, Jul 2025, preprint) | Tested on Amazon Beauty/Toys/Sports, offline, small models, 5 seeds. RK-Means tokenizer is as good as or better than RQ-VAE and much simpler. A bigger text encoder (780M to 11B) gave only tiny gains. 3 levels x 256 codes was the sweet spot; more levels hurt. Encoder-decoder beats decoder-only by a lot (Beauty Recall@10 0.0597 vs 0.0438). Sliding-window augmentation is a must (0.0597 vs 0.0447 without). User tokens did not help. De-duplicating colliding SIDs helps slightly; a random pick is nearly as good. Constrained beam search is not needed. |
| **GenRec (Netflix paper, blog, summary)** | Two phases: Phase 1 adapts an open LLM to Netflix data (rarely updated); Phase 2 post-trains it to rank (updated often, cost-constrained). Verbalization and context engineering: keep strong signals, drop weak ones, compress repeats, add detail for cold-start titles. Tokens cut to about 1/3 with negligible quality loss. Loss mix: catalog cross-entropy plus language-modeling loss plus reward-weighted examples. Catalog-aware scoring head, prefill-only serving. Results: \+1.6% MRR with about 40x fewer Phase-2 labels; A/B on about 10% of traffic for 4 weeks gave \+0.115% short-term and \+0.006% long-term (both significant). |
| **Our chats** | Strategy A (generate titles) is flexible but hallucinates; Strategy B (item tokens) is precise and fast; SIDs sit between them. A real pipeline is retrieval, then ranking, then re-ranking. Using an LLM with SIDs needs an alignment stage first. The item-to-SID table is fixed; the embedding table learns. |

## **4\. Honest caveats**

* **GRID never tests cold-start.** Its split is leave-one-out on items the model has seen. "New movies work on day one" is a sound hypothesis, not a proven result. Our held-out test is the first real check.  
* **Amazon is not Netflix.** GRID is shopping data, offline only. Treat it as a strong hint, not law.  
* **Netflix gains are tiny but real at their scale.** GenRec has no SIDs, so its cold-start answer is "add richer metadata to the prompt".  
* **Decoder-only vs LLM tension.** GRID's decoder-only models were tiny and trained from scratch. That does not prove a pretrained LLM would lose, but it says start with encoder-decoder.  
* **Tag Genome leakage.** Genome tags are partly computed from ratings, so a held-out movie's tags carry a faint trace of rating behaviour that a truly new movie would not have. The with/without-tags comparison (section 5\) is how we measure this.  
* **MovieLens timestamps are rating times, not watch times.** "Next item" is noisier than it sounds.  
* **The held-out list skews popular** (needs 50+ ratings to be scoreable), and 96 of 100 have tags.  
* **The encoder-size finding is from Flan-T5 on Amazon data.** GRID saying size barely matters is a hint for our four-encoder test, not a guarantee.

## **5\. The soup: two variants**

The soup is a labelled, fixed-order string, fields separated by `|`, empty fields skipped. Order: Title, Original title (only if different), Type (type, decade, runtime words), Director, Writer, Cast (top 5), Genres, Tags, Plot.

Example (full variant):

```
Title: Ingeborg Holm (1913) | Type: movie, 1910s, 90 to 120 minutes | Director: Victor Sjöström | Writer: Nils Krok | Cast: Hilda Borgström, Georg Grönroos, Aron Lindgren, William Larsson, Erik Lindholm | Genres: Drama | Tags: poverty, workhouse | Plot: After Ingeborg Holm's husband becomes sick and dies, ...
```

| Variant | Settings | File | What it contains | Status |
| ----- | ----- | ----- | ----- | ----- |
| **Active (`tags0_plot1`)** | `USE_TAGS = False`, `USE_PLOT = True` | `soup_v2_cast5_tags0_plot1.csv` | Title, type, people, genres + TMDB plot (no tags — zero rating-tag leakage, honest day-one cold-start). | **Completed Stages 1–3** |
| **A: full (`tags1_plot1`)** | `USE_TAGS = True`, `USE_PLOT = True` | `soup_v2_cast5_tags1_plot1.csv` | Everything including tags (partner lane for A vs. tagless comparison). | Partner lane |
| **B: lean (`tags0_plot0`)** | `USE_TAGS = False`, `USE_PLOT = False` | `soup_v2_cast5_tags0_plot0.csv` | Title, type, people, genres only (~35 words avg). | Optional ablation |

How to produce B: set both flags to False in cell 1 of notebook 1, re-run cell 1, then re-run cell 24\. The file name changes automatically, so A is never overwritten.

**Why two variants:**

1. **Cold-start honesty.** A brand-new movie has no tags (Genome tags come partly from ratings) and may not have a clean plot yet. B is the "what if all we know is metadata" case.  
2. **Coverage skew.** In A, 72.6% of soups have no tags and about 27% do, and soups with tags are roughly 10 words longer. The encoder could end up grouping movies partly by how much text they have. B removes that effect.  
3. **Leakage check.** A vs B on the held-out movies tells us whether Genome tags are helping because they describe vibe, or because they smuggle in rating behaviour.

**Optional extra ablations (not planned by default):** tags only, plot only, cast size 0 / 5 / 99\. The notebook supports all of them through the same flags. Add them only after the main grid is read.

**Freeze rule:** the soup files are frozen before embedding starts. Any later change to the soup (tag-quality fix, TMDB keywords, plot truncation) is a new experiment round, not an edit to the current one.

## **6\. The four encoders**

| Encoder | Dimensions | Context | Size | Notes |
| ----- | ----- | ----- | ----- | ----- |
| **all-MiniLM-L6-v2** | 384 | 256 tokens | about 22M | Fast baseline. Truncates from the end, so on a long soup it loses the Plot first. |
| **bge-small-en-v1.5** | 384 | 512 tokens | small | Longer context, English only. |
| **voyage-4-nano** | 1024 default (256, 512, 2048 available) | 32,000 tokens | about 340M | Open weights, Apache 2.0, not gated, built on a bidirectional Qwen3 backbone. Loads with `trust_remote_code=True`. **Set the dimension explicitly:** one converted build advertises 2048, which contradicts the 1024 default in Voyage's docs. |
| **Qwen3-Embedding-4B** | Check model card (my recollection is 2560, unverified) | 32K (family spec) | about 4B | Needs a GPU, likely a bigger one than the other three. Needs the instruction prefix. Supports Matryoshka slicing per the family docs. |

What is **not verified** and must be checked on each model card before the first run: the exact query/document prefix for voyage-4-nano, the exact instruction prefix and native dimension for Qwen3-4B, and the VRAM needed for Qwen3-4B on whatever Colab tier you use.

**Token check before anything else:** the full soup maxes out at 168 words, which at roughly 1.3 tokens per word is about 220 tokens. That is close to MiniLM's 256-token cap, and names and non-English titles tokenize longer. Count real tokens with each model's tokenizer on variant A. If any soup exceeds a model's limit, record how many do. Do not silently let the comparison favour the long-context models without noting it.

BGE-M3 was the earlier recommendation. It is not in the four-model test. Keep it as a fallback if the results suggest a mid-size multilingual encoder is worth adding.

## **7\. The experiment grid**

Four encoders times two soup variants gives **8 embedding sets**, then 8 SID tables, then 8 recommender runs, plus one random-ID baseline.

```
                 SOUP A (full)          SOUP B (lean)
MiniLM           A-MiniLM               B-MiniLM
bge-small        A-bge                  B-bge
voyage-4-nano    A-voyage               B-voyage
Qwen3-4B         A-qwen                 B-qwen

plus: BASELINE (random item IDs, same data, same model)
```

### **Fairness rules (the only thing allowed to change is the encoder, or the soup variant)**

1. Same catalog, same soup text per variant, same held-out list (`heldout_ids.csv`).  
2. Each encoder embeds at its **native dimension** first. Fixed-size variants (voyage 256/512, Qwen sliced) are a separate, later ablation, because dimension is otherwise a hidden variable in RK-Means.  
3. L2-normalize every embedding before RK-Means.  
4. Same RK-Means settings: 3 levels x 256, `SEED = 42`, same iteration budget.  
5. Same collision handling (de-dup digit or random pick, pick one and keep it).  
6. Same recommender architecture, hyperparameters, sliding-window settings and beam width across all runs.  
7. Per-model prefixes are applied as each model card requires, and **recorded** in the results table.  
8. Frozen quantizer for the cold-start test: **fit RK-Means on the non-held-out catalog, then assign the 100 held-out movies to their nearest codes.** This mimics a new movie arriving after the codebook is fixed. (Recommended design; fitting on everything is simpler but lets held-out movies shape the codebook.)  
9. Report across seeds where compute allows. GRID averaged 5 runs, and small differences can be noise.

### **Results table (`tags0_plot1` Option 2 ML-fit + Phase 4 GRID `random-id` & `voyage-4-nano` populated)**

| Encoder | Soup | Dims | Embed time (T4) | ML Unique 3-Tok (of 42,055) | Max ML Group | Centered $R^2$ (ML / HO) | ML L1 Entropy | Held-Out `(c0,c1)` Hit | Recall@10 seen | Recall@10 held-out (Exact / L2-Day1) | NDCG@10 held-out (L2-Day1) |
| ----- | ----- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`minilm`** | `tags0_plot1` | 384 | 1.9 min | 98.06% (41,240) | 7 | 39.1% / 34.6% | 7.87 bits | 69 / 100 | *(pending)* | *(pending)* | *(pending)* |
| **`bge-small`** | `tags0_plot1` | 384 | 3.8 min | 98.03% (41,227) | 8 | 36.3% / 31.2% | 7.83 bits | 70 / 100 | *(pending)* | *(pending)* | *(pending)* |
| **`voyage-4-nano`** | `tags0_plot1` | 2048 | 39.3 min | 96.51% (40,586) | 12 | **42.5% / 38.8%** | **7.92 bits** | **77 / 100** | **`17.09%`** (`NDCG 0.1011`) | **`0.00%` / `1.03%`** (`c0@10: 19.95%`) | **`0.0048`** |
| **`qwen3-4b`** | `tags0_plot1` | 2560 | 97.6 min | 96.02% (40,383) | 10 | 39.6% / 38.0% | 7.89 bits | 76 / 100 | *(pending)* | *(pending)* | *(pending)* |
| **Random-ID baseline** | n/a | n/a | n/a | 99.87% (42,002) | — | n/a | n/a | 49 / 100 | `16.68%` (`NDCG 0.0984`) | `0.00%` / `0.00%` (`c0@10: 4.00%`) | `0.0000` |

*(See [findings/04-grid-results.md](findings/04-grid-results.md) for full Phase 4 learning curves, `L2-All` unfiltered street scores, and per-movie cold-start breakdown. Partner's `tags1_plot1` rows will be appended once run with matching Option 2 MovieLens-only RK-Means.)*

Two extra diagnostics worth recording on variant A: whether the first SID code correlates with "has tags", and how many soups exceeded each model's token limit.

## **8\. Notebook phases**

One notebook per major phase, so none gets jam-packed.

| Notebook | Job | Reads | Writes |
| ----- | ----- | ----- | ----- |
| **1\. Soup** (done) | Catalog, tags, plots, held-out list | IMDb, MovieLens, TMDB | `soup_v2_..._tags1_plot1.csv`, `soup_v2_..._tags0_plot0.csv`, `id_map.csv`, `heldout_ids.csv`, `plots_cache.csv` |
| **2\. Embeddings** | Soup to vectors, per encoder and variant | both soup CSVs | one `.npy` (plus ID order file) per encoder and variant, 8 in total; token-limit report |
| **3\. SIDs** | RK-Means, collision check, de-dup | the `.npy` files, `heldout_ids.csv` | one SID table per encoder and variant; collision and codebook-use stats |
| **4\. Recommender** | Training sequences, sliding windows, GRID fork, baseline, evaluation | SID tables, `id_map.csv`, `heldout_ids.csv`, MovieLens ratings | scores for the results table |

**Where training sequences live:** notebook 4, not the soup or embedding notebooks. Soup and embeddings describe items; sequences describe users. The two only meet when each movieId in a user's history is swapped for its SID. Notebook 4 needs `train_ratings`, which exists only in memory in notebook 1\. Re-derive it there: download `ratings.csv`, keep movies in `id_map.csv`, drop the IDs in `heldout_ids.csv`, sort by user and timestamp. That is cheap and fits the re-run-don't-store approach.

## **9\. Pipeline Flow & Two-Stage Architecture**

### Offline Build + Phase 4 Retrieval (MVP)

```mermaid
flowchart TB
    S1["Stage 1: Feature Soup\n66,395 IMDb/TMDB titles (42,055 MovieLens)"] --> S2["Stage 2: Dense Embeddings (Colab GPU)\n4 unit-normalized encoders"]
    S2 --> S3["Stage 3: Option 2 RK-Means 3x256 (Local CPU)\nFit on 41,955 seen ML titles -> Freeze centroids"]
    S3 --> LUT["Item-to-SID Table\n<c0, c1, c2> + tiered c3"]
    ML["MovieLens-32M Ratings\n(Drop 100 held-out from train)"] --> SEQ["Time-Ordered SID Sequences\n+ Sliding Windows"]
    LUT --> SEQ
    SEQ --> GRID["Stage 4: Small Encoder-Decoder (GRID)\n768-token vocab (3 x 256)"]
    GRID --> BEAM["Beam Search (width 50+)\nLookup-time tie-break on <c0, c1, c2>"]
    BEAM --> EVAL["Evaluate: Recall@10 & NDCG@10\nSeen Movies vs. 100 Cold-Start Movies"]
```

### Day-1 New Release Cold-Start Lane (Zero Retraining)

```mermaid
flowchart LR
    NEW["Brand-New Release\n(0 user ratings)"] --> META["TMDB Metadata -> feature_soup"]
    META --> ENC["Frozen Stage 2 Encoder\n(e.g. voyage-4-nano)"]
    ENC --> QUANT["Frozen Stage 3 Centroids\n(rkmeans_ml_*.npz)"]
    QUANT --> ROW["Insert 1 Row Into Live SID Table\n<c0, c1, c2> -> New Title"]
    ROW --> REC["Recommendable Immediately\nvia Phase 4 Beam Search"]
```

### Known Limit ("The Florence Pugh Problem") & Realistic 1-GPU Phase 5 (Mini-GenRec)

* **Single-address SID limit:** One 3-token postal address (`24` bits) is dominated by genre, plot, and tone rather than a single cast member. An actress with a diverse filmography (e.g., *Florence Pugh* across *Midsommar* `c0=238`, *Little Women* `c0=176`, *Black Widow* `c0=74`, *Puss in Boots* `c0=54`, and cold-start *We Live in Time* `c0=163`) spans completely different `c0` clusters. Pure SID-only Phase 4 cannot infer an unseen actor thread across genres.
* **Realistic 1-GPU Phase 5 ("Mini-GenRec"):** Rather than replicating Netflix's 10B-parameter cluster, Phase 5 pairs **multi-generator retrieval** (Phase 4 GRID ~50 candidates + Actor/Director entity lookup ~20 candidates) with a **1.5B–3B QLoRA prefill-only ranker** reading ~350-token compressed text histories (titles, cast, directors, star ratings) and scoring the ~70 candidates via dot product against their **frozen Stage 2 embeddings**. See [phase4-grid-plan.md](phase4-grid-plan.md) for the full diagram and build plan.

For the MVP, stop at Phase 4 retrieval ("ranked candidates") and measure `Recall@10` / `NDCG@10`. Multi-generator retrieval and the Mini-GenRec ranker layer on top in Phase 5.

## **10\. What we pick, skip, test, park**

| Decision | From | Why |
| ----- | ----- | ----- |
| PICK RK-Means tokenizer, 3 x 256 | GRID | Simplest, best or tied-best, no autoencoder to babysit. |
| PICK Small encoder-decoder transformer, trained from scratch | GRID | Clear win over decoder-only; light enough for one GPU. |
| PICK Sliding-window training samples | GRID | Biggest single boost per effort. |
| PICK Collision de-dup (extra digit or random pick) | GRID \+ chat | Cheap, small gain. |
| PICK Free-form beam search, width 50+ | GRID | Same quality, cheaper; gives a ranked list. |
| PICK Four-encoder x two-soup grid | Our plan | Tests whether the encoder or the soup content matters more, on identical downstream settings. |
| PICK Random-ID baseline | GRID \+ chat | SIDs must beat it or the idea has no edge. |
| PICK Eval: Recall@K, NDCG@K, MRR | Both | Retrieval judged by top-K hit; ranking by where the first hit lands. |
| SKIP RQ-VAE, user tokens, constrained beam search | GRID | More effort, no measured gain. |
| TEST Cold-start on 100 held-out movies, frozen quantizer | Our idea | Validates the whole feature-soup claim. |
| TEST Native dimension vs fixed dimension | Our plan | Separates "better encoder" from "smaller vector". |
| TEST Content-derived item vectors in a scoring head | GenRec \+ SIDs | Could make new titles rankable immediately. Untested. |
| TEST PCA or Matryoshka slicing before RK-Means | Embedding chat | Plausible but unproven claim that high dimensions hurt K-means. GRID ran RK-Means fine on 2,048-dim embeddings, so try it only as an ablation. |
| LATER Context engineering on histories | GenRec | Drop weak events, compress binges. Re-measure one change at a time. |
| LATER Pretrained LLM \+ LoRA \+ alignment stage | GenRec \+ chat | Adds steering and text onboarding; costs an extra stage and far more compute. |
| LATER Reward-weighted loss, distillation, prefill-only serving, re-ranking | GenRec | Matter once there are real users and traffic. |

## **11\. What to do, in order**

1. **Freeze the soups.** Produce variant B (flip both flags, re-run cells 1 and 24). Keep both CSVs. Do not touch the soup again until the grid is read.  
2. **Notebook 2: verify model cards** (prefixes, native dimensions, Qwen3-4B VRAM). Run the token-limit check per tokenizer on variant A.  
3. **Embed** all 8 combinations. Normalize and save. Spot-check neighbours of 20 films you know well (does Interstellar land near Arrival and Contact?).  
4. **Notebook 3: quantize.** RK-Means 3 x 256, seeded, fit on the non-held-out catalog. Count collisions, codebook use, and the first-code vs has-tags correlation. Add de-dup.  
5. **Notebook 4: sequences and GRID.** Re-derive `train_ratings`, build time-ordered sequences, fork GRID, train a random-ID baseline first.  
6. **Train and evaluate** one run per SID table. Fill the results table.  
7. **Read the grid.** Encoder effect, tags/plot effect, seen vs held-out gap.  
8. **Only then:** borrow context engineering, and decide on the LLM hybrid.

## **12\. Loose ends (parked until after the first grid)**

* **Tag quality:** "original" appears in 3,800 genome-tagged soups and "criterion" in 1,087. Ranking tags by distinctiveness (relevance minus the tag's average relevance) is the proposed fix. Not built.  
* **TMDB keywords, original language, country, tagline:** would give every title tags and fix the has-tags coverage skew. Not built. Would be soup v3 and a new round.  
* **Plot truncation:** plots are cut at 80 words (cell 1 `PLOT_MAX_WORDS`), sometimes mid-sentence with "...". The cache holds full overviews, so a fix means re-running cells 23 and 24 only.  
* **TV series:** only 68 have MovieLens behaviour, so they get SIDs from content but cannot be evaluated. Treat as a content-space experiment.  
* **Licensing:** MovieLens, IMDb and TMDB are all non-commercial. Fine for research or a prototype; plan to swap in your own interaction data and licensed metadata before anything commercial.

## **13\. Still open**

* **Product question:** what are you and your friend actually building (standalone recommender, a feature inside an existing product, a research project)? It decides lean MVP vs full architecture.  
* **Compute:** which Colab tier or GPU covers Qwen3-Embedding-4B.  
* **Collision handling** at 66K items, and whether a retrieval stage is needed at MVP scale.  
* **Whether content-derived item vectors beat learned ones** for cold-start.

