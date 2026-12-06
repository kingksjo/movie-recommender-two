# 5. Final Catalog — Keep vs Throw Away

After `base ⨝ ratings` we have ~103k rows.

1. Drop junk types (V1 + V2): `short, video, videoGame, tvShort`.
2. Drop ALL `tvEpisode` (~37k) — V2 only. Why: episodes flood recs ("liked S3E4 → here's S3E5"). V2 wants movies/series as single rows.

Left: **~66k** — `movie ~49k, tvSeries ~10k, tvMovie ~3k, rest ~4k`.

V2 also adds 3 helper columns (cell 20):
- `type_label`: `tvSeries` → `TV series`
- `decade`: `1911` → `1910s`
- `runtime_label`: `65` → `under 90 minutes`, series → `X-minute episodes`

If you ever want episode-level recs, keep a `KEEP_EPISODES` flag instead of hard-dropping.
