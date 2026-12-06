# 10. Plots + Held-out — TMDB Without Rate Limits

**Approach (adopted from the working v3 notebook):** no Kaggle seed — straight to the TMDB
`find/{tconst}` endpoint, which returns the overview in one call and works for
non-MovieLens titles and TV series too.

**Plots (Cells 21–22, resumable `plots_cache.csv` with `tconst,status,overview`):**
- Cell 21 reads the key from Colab Secrets (`TMDB_API_KEY`, Notebook access ON) or the
  `TMDB_API_KEY` env var. Handles **both key types** (long `eyJ...` token → header,
  short key → URL param) and raises `PermissionError` on 401/403 instead of silently
  blanking. Connection-test on Toy Story (`tt0114709`) should print `ok`.
- Cell 22 fetches most-popular-first in batches of 500 with 8 parallel workers,
  saves + downloads the cache after every batch, retries `error` rows, never re-fetches
  `ok/empty/notfound`. First run can trial with `PLOT_LIMIT = 200`; `None` = everything.
- Upload an older `plots_cache.csv` (either format) before running to resume.

**Soup flags (Cell 1):** `USE_TAGS=False, USE_PLOT=True, PLOT_MAX_WORDS=80`. Pipe format:
`Title | [Original title] | Type | Director | Writer | Cast | Genres | [Tags] | [Plot]`.
File name carries flags: `soup_v2_cast5_tags0_plot1.csv`.

**Held-out (Cell 19, `heldout_ids.csv`):** counts `ratings.csv` per `movieId` in `CHUNK`
slices, keeps `>= HELDOUT_MIN_RATINGS (50)`, seeded sample `HELDOUT_N (100)` with
`SEED=42`. Frozen before embeddings — Notebooks 2-3 fit on the rest and assign these
with the frozen encoder+centroids.
