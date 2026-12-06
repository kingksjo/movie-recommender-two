# **Movie RecSys Blueprint v2**

Updated for the four-encoder test and the two soup variants (with and without tags and plot). Status reflects the soup notebook (v3) as it stands today.

## **1\. The project in one breath**

Build a movie/TV recommender that works like a language model: read a watch history, predict what comes next. The "feature soup" idea (turn a movie's genre, cast, director, plot and tags into one text string so brand-new titles can be addressed on day one) is what the field calls **Semantic IDs (SIDs)**.

Two research families inform the plan:

* **GRID (Snap):** items become short SID codes like `<32, 61, 55>`. A small transformer generates the next item's codes, and beam search turns that into a ranked list. Sits at the **retrieval** stage. This is our MVP path.  
* **GenRec (Netflix):** an LLM reads the history as text, and a scoring head ranks every catalog title in one pass. Sits at the **ranking** stage. This is the later hybrid path.

## **2\. Where we are**

| \# | Step | Status |
| ----- | ----- | ----- |
| 1 | Get the data: MovieLens histories, IMDb metadata, TMDB plots, tags, held-out list | **Done** (notebook 1\) |
| 2a | Build the feature soup | **Done**, two variants to be frozen (section 5\) |
| 2b | Embed the soups with four encoders | **Next** (notebook 2\) |
| 3 | Quantize: RK-Means 3 x 256, collision check, de-dup | Not started (notebook 3\) |
| 4 | Fork GRID, build training sequences, swap in our data | Not started (notebook 4\) |
| 5 | Baseline: plain random-ID model on the same data | Not started |
| 6 | Cold-start test on the 100 held-out movies | Not started |
| 7 | Context engineering on histories | Not started |
| 8 | LLM hybrid decision (Qwen/Llama \+ LoRA \+ alignment stage) | Parked until the MVP works |

### **What notebook 1 produced (real numbers from the run)**

| Item | Result |
| ----- | ----- |
| Catalog | 66,319 titles (movie 49,437; tvSeries 10,383; tvMovie 3,310; tvMiniSeries 2,601; tvSpecial 588). Episodes, shorts, videos and games excluded. Vote floor: more than 1,000 IMDb votes. |
| MovieLens match | 42,045 titles (63.4%). Movies 78.5% matched, TV series 0.7%. |
| Behaviour kept | 98.9% of ratings survive (31.6M of 32.0M). About 200,947 users, median 72 ratings each. |
| Tags | 18,177 titles (27.4%): 13,244 from the Tag Genome, 4,933 from user tags. 9,884 matched movies have no tag data at all. Newer films are barely tagged (2020s: 4.6%). |
| Plots | 65,329 titles (98.5%) from TMDB, cached in `plots_cache.csv`. |
| Soup length (full) | Average 88 words, max 168\. |
| Held-out list | 100 seeded movies (SEED 42, at least 50 ratings each). 82 have Genome tags, 14 user tags, 4 none. All 100 have a plot. Gives 222,128 test cases from 103,756 users, 98.1% with 5+ earlier ratings. |

### **Files that exist**

* `soup_v2_cast5_tags1_plot1.csv` (full soup)  
* `soup_v1_cast5.csv` (older soup, no tags or plot; **not** the same as the lean variant below, see section 5\)  
* `id_map.csv` (tconst, movieId, tmdbId)  
* `heldout_ids.csv`  
* `plots_cache.csv`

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

| Variant | Settings | File | What it contains |
| ----- | ----- | ----- | ----- |
| **A: full** | `USE_TAGS = True`, `USE_PLOT = True` | `soup_v2_cast5_tags1_plot1.csv` | Everything. Tags on 27.4% of titles, plot on 98.5%. About 88 words on average. |
| **B: lean** | `USE_TAGS = False`, `USE_PLOT = False` | `soup_v2_cast5_tags0_plot0.csv` | Title, type, people, genres only. Roughly 35 words on average. |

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

### **Results table template**

| Encoder | Soup | Dims | Embed time | Unique SIDs (of N) | Largest collision group | Codebook use L1/L2/L3 | Neighbour sanity (20 films) | Recall@10 seen | Recall@10 held-out | NDCG@10 held-out |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| MiniLM | A | 384 |  |  |  |  |  |  |  |  |
| MiniLM | B | 384 |  |  |  |  |  |  |  |  |
| bge-small | A | 384 |  |  |  |  |  |  |  |  |
| bge-small | B | 384 |  |  |  |  |  |  |  |  |
| voyage-4-nano | A |  |  |  |  |  |  |  |  |  |
| voyage-4-nano | B |  |  |  |  |  |  |  |  |  |
| Qwen3-4B | A |  |  |  |  |  |  |  |  |  |
| Qwen3-4B | B |  |  |  |  |  |  |  |  |  |
| Random-ID baseline | n/a | n/a | n/a | n/a | n/a | n/a | n/a |  | n/a | n/a |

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

## **9\. Pipeline flow**

```
OFFLINE (per encoder x soup variant)
  soup CSV -> encoder -> L2-normalize -> RK-Means 3x256 -> item-to-SID table (+ de-dup)
                                                              |
  MovieLens ratings -> sequences -> swap movieId for SID ------+--> sliding windows
                                                                        |
                                                              train encoder-decoder
                                                                        |
                                                       beam search -> ranked candidates
                                                                        |
                                       evaluate: Recall@K, NDCG@K on seen AND held-out

NEW MOVIE (the claim we are testing)
  new soup -> same frozen encoder -> same frozen quantizer -> SID -> recommendable on day one?
```

For the MVP, stop at "ranked candidates" and read Recall@K. Ranking and re-ranking layers come later.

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

