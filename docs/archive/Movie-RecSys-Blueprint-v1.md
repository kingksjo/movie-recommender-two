---
title: "Movie RecSys Blueprint"
source_pdf: "Movie RecSys.pdf (9 pages; pp. 8-9 blank)"
doc_type: "project blueprint: synthesis + decisions + architecture + build order"
tldr: "Movie/TV recommender that reads watch history and predicts next title. Items become
  Semantic-ID codes (RK-Means 3x256 over a genre/cast/director/plot 'feature soup') generated
  by a small encoder-decoder transformer (GRID-style retrieval); GenRec-style scoring/ranking
  comes later. MVP = MovieLens+TMDB, sliding windows, beam search, Recall@K; cold-start test
  on ~100 held-out movies is the make-or-break experiment."
key_decisions:
  pick: ["RK-Means tokenizer 3x256", "small encoder-decoder from scratch", "sliding-window samples",
    "collision de-dup", "free-form beam search 50+", "context engineering", "Recall@K/NDCG@K/MRR"]
  skip: ["RQ-VAE", "user tokens", "constrained beam search", "giant text encoders"]
  test: ["cold-start: hold out ~100 movies", "content-derived item vectors in scoring head"]
  later: ["pretrained LLM (Qwen/Llama) + LoRA + alignment", "reward-weighted loss, distillation,
    prefill-only serving, re-ranking layer"]
key_numbers:
  sid_config: "3 levels x 256 codes (GRID sweet spot)"
  grid_encoder_decoder_vs_decoder_only: "Beauty Recall@10 0.0597 vs 0.0438"
  sliding_window_gain: "0.0597 vs 0.0447 without"
  beam_search: "free-form ~= constrained; use width 50+"
  genrec_tokens: "context engineering cuts ~5000 to ~1700 tokens, ~1/3 serving cost"
  genrec_results: "+1.6% MRR at ~40x fewer Phase-2 labels; A/B +0.115% short-term, +0.006% long-term"
  genrec_scale: "Phase 1 +10-20%, Phase 2 +35-50%; models 1B->10B kept improving"
  mvp_eval: "Recall@5/10, NDCG, cold-start set"
  cold_start_holdout: "~100 movies + last item per user"
  grid_repo: "github.com/snap-research/GRID"
sections:
  - { heading: "1. The project in one breath", anchor: "#1-the-project-in-one-breath",
      about: "goal, feature-soup=SIDs idea, Family A GRID (retrieval) vs Family B GenRec (ranking)" }
  - { heading: "2. Findings, source by source", anchor: "#2-findings-source-by-source",
      about: "GRID handbook results table, GenRec two-phase/loss/serving/results, chat takeaways" }
  - { heading: "3. Honest caveats", anchor: "#3-honest-caveats",
      about: "GRID never tests cold-start; Amazon!=Netflix; Netflix gains tiny but real; decoder-only vs LLM" }
  - { heading: "4. What we pick, skip, test, and park", anchor: "#4-what-we-pick-skip-test-and-park",
      about: "PICK/SKIP/TEST/LATER decision table with reasons" }
  - { heading: "5. Flow charts", anchor: "#5-flow-charts",
      about: "Chart 1 big-picture pipeline; Chart 2 MVP vs hybrid training; Chart 3 offline/online/cold-start lanes" }
  - { heading: "6. What to do, in order", anchor: "#6-what-to-do-in-order",
      about: "8 build steps: data -> soup -> quantize -> fork GRID -> baseline -> cold-start test -> context eng -> LLM call" }
  - { heading: "7. Still open", anchor: "#7-still-open",
      about: "product question + 4 technical choices" }
glossary:
  SID: "Semantic ID: short code (e.g. <32, 61, 55>) for an item derived from its content features"
  feature_soup: "one text string per movie (genre, cast, director, plot) embedded then quantized"
  RK-Means: "Residual K-Means tokenizer picked over RQ-VAE (simpler, as good or better)"
  beam_search: "generates 50+ candidate SID paths -> ranked list (retrieval stage)"
  alignment_stage: "needed before an LLM can use SIDs; new code embeddings start as random noise"
  item_to_SID_table: "fixed mapping; embedding lookup table is what learns"
visuals:
  - { diagram: "Chart 1 mermaid below", shows: "rows: live request / offline build / user-visible output" }
  - { diagram: "Chart 2 mermaid below", shows: "MVP all-token path vs later LLM-hybrid path + decision gate" }
  - { diagram: "Chart 3 mermaid below", shows: "offline jobs, online request, new-movie cold-start lane" }
open_questions: ["standalone vs feature vs research project?", "which soup embedding model?",
  "collision handling at catalog size?", "retrieval stage needed at MVP scale?",
  "content-derived vs learned item vectors for cold-start?"]
---

# Movie RecSys Blueprint

Everything from the GRID handbook, the three GenRec sources and our chats, boiled down to: what each says, what we pick, what we skip, and how the pieces plug together.

## 1. The project in one breath

Build a movie/TV recommender that works like a language model: read a watch history, predict what comes next. The "feature soup" idea (turn a movie's genre, cast, director, plot into tokens so brand-new titles work on day one) is exactly what the field calls **Semantic IDs (SIDs)**.

Two research families are on the table. They solve the same problem differently, and our plan borrows from both.

| Family A: GRID (Snap) | Family B: GenRec (Netflix) |
|---|---|
| Items become short SID codes like `<32, 61, 55>`. A small transformer generates the next item's codes. Beam search turns that into a ranked list. Sits at the **retrieval** stage. | An LLM reads the history as text. A **scoring head** compares the user state against one vector per catalog title and ranks them in one pass. Sits at the **ranking** stage. |

## 2. Findings, source by source

| Source | Main findings |
|---|---|
| **GRID handbook** (Snap, Jul 2025, preprint) | Tested on Amazon Beauty/Toys/Sports, offline, small models, 5 seeds. **RK-Means** tokenizer is as good as or better than RQ-VAE and much simpler. Bigger text encoder (780M to 11B) gave only tiny gains. **3 levels x 256 codes** was the sweet spot; more levels hurt. **Encoder-decoder beats decoder-only** by a lot (Beauty Recall@10 0.0597 vs 0.0438). **Sliding-window augmentation is a must** (0.0597 vs 0.0447 without). User tokens did not help (zero was best). De-duplicating colliding SIDs helps slightly; random pick is nearly as good. Constrained beam search is not needed; free-form is similar and cheaper. |
| **GenRec paper, Netflix blog, ByteByteGo-style summary** | **Two phases:** Phase 1 adapts an open LLM to Netflix data (rarely updated). Phase 2 post-trains it to rank (updated often, cost-constrained). **Verbalization + context engineering:** keep strong signals, drop weak ones (2-second hovers), compress repeats (binges), add detail for cold-start titles. Tokens cut to about 1/3 (about 5,000 to 1,700) with negligible quality loss and about 1/3 serving cost. **Loss mix:** catalog cross-entropy ranking + language-modeling loss + reward-weighted examples (long-term satisfaction, content rebalancing). **Catalog-aware head:** pooled user state x learned item embedding, softmax, rank. Cannot recommend out-of-catalog. **Prefill-only serving** on vLLM: one forward pass, no word-by-word decoding. Plus distilled models and prefix caching. **Results:** +1.6% MRR with about 40x fewer Phase-2 labels. A/B on about 10% traffic for 4 weeks: +0.115% short-term, +0.006% long-term (both significant). Phase 1 adds 10-20%, Phase 2 adds 35-50% (about 80% after 2 weeks). Bigger models and more data kept improving results (1B to 10B). |
| **Our chats** | Strategy A (generate titles) is flexible but hallucinates. Strategy B (item tokens) is precise and fast. SIDs sit between them. A pipeline is retrieval, then ranking, then re-ranking (diversity, freshness, rules). One list is not a feed. Using an LLM with SIDs needs an **alignment stage** first, because new code embeddings start as random noise. The embedding lookup table turns a code number into a trainable vector. The item-to-SID table is fixed; the embedding table learns. |

## 3. Honest caveats

| Caveat | Detail |
|---|---|
| **GRID never tests cold-start** | Its split is leave-one-out on items the model has seen. "New movies work on day one" is a sound hypothesis, not a proven result. Our held-out-movies test is the first real check. |
| **Amazon is not Netflix** | GRID is shopping data, offline only. Use it as a strong hint on what to try first, not as law. |
| **Netflix gains are tiny but real** | +0.006% is meaningful at their scale, not a promise for ours. GenRec also has no SIDs, so its cold-start answer is "add richer metadata to the prompt". |
| **Decoder-only vs LLM tension** | GRID's decoder-only models were tiny and trained from scratch, so it does not prove a pretrained LLM would lose. It does say: start with encoder-decoder. |

## 4. What we pick, skip, test, and park

| Decision | From | Why |
|---|---|---|
| **PICK** RK-Means tokenizer, 3 x 256 | GRID | Simplest, best or tied-best, no autoencoder to babysit. |
| **PICK** Small encoder-decoder transformer, trained from scratch | GRID | Clear win over decoder-only; light enough for one GPU. |
| **PICK** Sliding-window training samples | GRID | Biggest single boost per effort. |
| **PICK** Collision de-dup (extra digit or random pick) | GRID + chat | Cheap, small gain. Keeps every movie addressable. |
| **PICK** Free-form beam search, width 50+ | GRID | Same quality, cheaper. Gives a ranked list, not one item. |
| **PICK** Context engineering on histories | GenRec | Drop weak events, compress binges, richer metadata for new titles. Works for any model. |
| **PICK** Eval: Recall@K, NDCG@K, MRR | Both | Retrieval is judged by "is it in the top K"; ranking by where the first hit lands. |
| **SKIP** RQ-VAE, user tokens, constrained beam search, giant encoders | GRID | More effort, no measured gain. |
| **TEST** Cold-start: hold out about 100 movies | Our idea | Validates the whole feature-soup claim. |
| **TEST** Content-derived item vectors in a scoring head | GenRec + SIDs (my suggestion) | GenRec learns one vector per title, which a new title lacks. Building that vector from the feature soup could make new titles rankable immediately. Untested. |
| **LATER** Pretrained LLM (Qwen/Llama) + LoRA + alignment stage | GenRec + chat | Adds steering and text onboarding, costs an extra stage and far more compute. |
| **LATER** Reward-weighted loss, distillation, prefill-only serving, re-ranking layer | GenRec | Matter once you have real users and real traffic. |

## 5. Flow charts

### Chart 1: The Big Picture Pipeline

**Row 1 — live request**

```mermaid
flowchart TB
    n0["<b>Watch History</b><br/>plays, thumbs, time, device"]
    n1["<b>Context Engineering</b><br/>keep strong, drop weak, compress repeats"]
    n2["<b>Sequence Model</b><br/>history as SIDs in, next SIDs out"]
    n3["<b>Beam Search</b><br/>width 50+, 50+ candidate paths"]
    n0 --> n1 --> n2 --> n3
```

**Row 2 — built offline, feeds row 1**

```mermaid
flowchart TB
    n0["<b>Movie Catalog + Metadata</b><br/>genre, cast, director, plot, runtime"]
    n1["<b>Text Encoder</b><br/>feature soup becomes one vector"]
    n2["<b>RK-Means 3 x 256</b><br/>vector becomes a code like 32-61-55"]
    n3["<b>Item to SID table</b><br/>fixed, with de-dup for collisions"]
    n0 --> n1 --> n2 --> n3
```

**Row 3 — what the user sees**

```mermaid
flowchart TB
    n0["<b>Candidates (retrieval)</b><br/>hundreds of plausible titles"]
    n1["<b>Ranker</b><br/>GenRec-style scoring, richer signals"]
    n2["<b>Re-ranking</b><br/>variety, freshness, business rules"]
    n3["<b>Home Screen Rows</b><br/>Because you watched..., Top picks"]
    n0 --> n1 --> n2 --> n3
```

Full box-by-box text:

- **Row 1 (live request):** Watch History (plays, thumbs, time, device) → Context Engineering (keep strong, drop weak, compress repeats) → Sequence Model (history as SIDs in, next SIDs out) → Beam Search (width 50+ gives 50+ candidate paths)
- **Row 2 (built offline, feeds row 1):** Movie Catalog + Metadata (genre, cast, director, plot, runtime) → Text Encoder (feature soup becomes one vector) → RK-Means 3 x 256 (vector becomes a code like 32-61-55) → Item to SID table (fixed, with de-dup for collisions)
- **Row 3 (what the user sees):** Candidates (retrieval) (hundreds of plausible titles) → Ranker (GenRec-style scoring, richer signals) → Re-ranking (variety, freshness, business rules) → Home Screen Rows ("Because you watched…", "Top picks")
- Note: Row 1 is the live request. Row 2 is built offline and feeds row 1. Row 3 is what the user sees. For the MVP, stop at "Candidates" and check Recall@K.

### Chart 2: Training Stages, MVP vs Later Hybrid

**MVP path — all-token, GRID-style (build this first)**

```mermaid
flowchart TB
    n0["<b>MovieLens + TMDB</b><br/>histories + metadata"]
    n1["<b>Build SIDs</b><br/>encoder + RK-Means, de-dup"]
    n2["<b>Sliding windows</b><br/>one history becomes many samples"]
    n3["<b>Train enc-dec</b><br/>predict next item's SIDs"]
    n4["<b>Evaluate</b><br/>Recall@5/10, NDCG, cold-start set"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Later path — pretrained LLM hybrid (only if MVP works)**

```mermaid
flowchart TB
    n0["<b>Open LLM</b><br/>Qwen / Llama"]
    n1["<b>Alignment stage</b><br/>warm-start rows, code-to-text tasks"]
    n2["<b>Phase 1: domain-aware model</b><br/>slow cadence"]
    n3["<b>Phase 2: rank post-training</b><br/>ranking + language + reward loss"]
    n4["<b>Serve</b><br/>distilled, prefix cache, prefill-only"]
    n0 --> n1 --> n2 --> n3 --> n4
```

Full box-by-box text:

- **MVP path: all-token, GRID-style (build this first):** MovieLens + TMDB (histories + metadata) → Build SIDs (encoder + RK-Means, de-dup) → Sliding windows (one history becomes many samples) → Train enc-dec (predict next item's SIDs) → Evaluate (Recall@5/10, NDCG, cold-start set)
- **Later path: pretrained LLM hybrid, GenRec-inspired (only if MVP works):** Open LLM (Qwen / Llama) → Alignment stage (teach SID codes meaning: warm-start rows, code-to-text tasks) → Phase 1: domain-aware model (slow cadence) → Phase 2: rank post-training (ranking loss + language loss + reward weights) → Serve (distilled model, prefix cache, prefill-only)
- Decision gate: build the hybrid only if it clearly beats the MVP baseline on the same held-out data.

### Chart 3: Who Talks to Whom

**Offline jobs — run in batches**

```mermaid
flowchart TB
    n0["<b>Job A: Item Tokenizer</b><br/>metadata in, SID table out"]
    n1["<b>Job B: Trainer</b><br/>histories + SID table in, model weights out"]
    n2["<b>Job C: Evaluator</b><br/>weights + held-out data in, scores out"]
    n0 --> n1 --> n2
```

**Online request — per user visit**

```mermaid
flowchart TB
    n0["<b>App / Backend</b><br/>fetches recent history"]
    n1["<b>History Builder</b><br/>filter, compress, map titles to SIDs"]
    n2["<b>Model Server</b><br/>beam search, top-K SID paths"]
    n3["<b>SID Lookup</b><br/>paths back to movie IDs"]
    n4["<b>Filters + Rows</b><br/>seen, region, diversity"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**New movie arrives — the cold-start path**

```mermaid
flowchart TB
    n0["<b>New title metadata</b><br/>no watch data yet"]
    n1["<b>Job A, same encoder + quantizer</b><br/>frozen, so codes stay consistent"]
    n2["<b>SID table updated</b><br/>no retraining of the model"]
    n3["<b>Recommendable on day one</b><br/>if codes sit near ones the model knows"]
    n0 --> n1 --> n2 --> n3
```

Full box-by-box text:

- **Offline jobs (run in batches):** Job A: Item Tokenizer (metadata in, SID table out) → Job B: Trainer (histories + SID table in, model weights out) → Job C: Evaluator (weights + held-out data in, scores out)
- **Online request (per user visit):** App / Backend (fetches recent history) → History Builder (filter, compress, map titles to SIDs) → Model Server (beam search, top-K SID paths) → SID Lookup (paths back to movie IDs) → Filters + Rows (seen, region, diversity)
- **New movie arrives (the cold-start path):** New title metadata (no watch data yet) → Job A (same encoder + quantizer) (frozen, so codes stay consistent) → SID table updated (no retraining of the model) → Recommendable on day one (if its codes sit near ones the model already knows)
- Note: The new-movie lane is the claim we need to prove. Freeze the encoder and quantizer after training, or codes drift and the model's learned patterns break.

## 6. What to do, in order

1. **Get the data.** MovieLens histories joined to TMDB metadata (title, genres, cast, director, overview, runtime). Hold out about 100 movies completely, plus the last item per user for testing.
2. **Build the feature soup.** One text string per movie, then embed it with a sentence encoder from Hugging Face. Bigger encoders barely help, so pick a small one.
3. **Quantize.** Residual K-Means, 3 levels x 256. Check how many movies collide. Add a de-dup digit or pick randomly.
4. **Fork GRID.** The repo (github.com/snap-research/GRID) already has the tokenizer, encoder-decoder model, sliding windows and beam search. Swap in your data instead of rebuilding.
5. **Baseline first.** Train a plain random-ID version on the same data. SIDs must beat it, or the idea has no edge.
6. **Run the cold-start test.** Tokenize the 100 held-out movies, add them to the SID table, and see if the model recommends them sensibly to users who like similar movies.
7. **Borrow context engineering.** Drop tiny plays, collapse binges, keep recent history […] detailed. Re-measure after each change, one change at a time. *(Note: a few words between "history" and "detailed" are clipped by the page break in the source PDF and could not be recovered.)*
8. **Decide on the LLM.** Only if the MVP works: try Qwen + LoRA with an alignment stage, and compare cost against gain.

## 7. Still open

| Area | Question / choices |
|---|---|
| **Product question** | What are you and your friend actually building (standalone recommender, a feature in an existing product, a research project)? It decides lean MVP vs full architecture. |
| **Technical choices** | Which embedding model for the soup; collision handling at your catalog size; whether a retrieval stage is needed at MVP scale; whether content-derived item vectors beat learned ones for cold-start. |
