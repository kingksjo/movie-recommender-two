# 9. Tag Genome — Where Tags Come From

**Files (in `ml-32m/`):**
- `genome-tags.csv` — `tagId,tag` (~1,128 fixed words: `funny`, `dark comedy`...)
- `genome-scores.csv` — `movieId,tagId,relevance` (0–1, machine-learned). Big: tens of millions of rows.
- `tags.csv` — raw fallback: `userId,movieId,tag` (noisy free text).

**Notebook (Cells 17–18, chunked):**
- Cell 17 reads scores in `CHUNK` slices, keeps our `ml` movies with `relevance >= GENOME_MIN_RELEVANCE (0.5)`, maps ids to words, keeps top `GENOME_TOP_N (12)` per movie.
- Cell 18 fills gaps from `tags.csv` (most frequent, top `TAG_FALLBACK_N (8)`), writes one `tags` column via `movieId → tconst`, rebuilds `feature_soup` so `Tags:` appears.
- Saves a new `_tagged` CSV; the untagged snapshot stays frozen.

**Untagged movies (new IMDb titles, obscure films):**
`tags = ""`, soup skips `Tags:`, recs back off to genres/cast/crew. Tags are bonus, never required. Track `tag_coverage`. Refresh with a newer MovieLens + `links.csv` to gain tags over time.
