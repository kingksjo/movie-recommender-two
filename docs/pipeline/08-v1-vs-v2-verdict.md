# 8. V1 vs V2 Verdict + Fixes

**V2 wins for recommendations:** fixed people, capped/deduped names, structured soup, episode drop, MovieLens keys.

**Carry over from efficient/V1:**
1. Memory hygiene — `dtype=` + `del + gc.collect()` per stage (V2 still warns `DtypeWarning col 7`).
2. Delete dead code — V2 cells 14–17 build full `principal_names` then drop it in cell 19. Wasted ~2M sort/groupby.
3. Keep options — `KEEP_EPISODES` flag + `CAST_N/DIRECTOR_N/WRITER_N` dials + keep old 15-col CSV so old code doesn't break. Full cast has better recall for niche queries.

**Known quirks fixed/doc'd:**
- Efficient cell 11 old line `value_counts().index.isin(...)` → length-6 mask on 103k rows → `ValueError`. Replaced with `shape + value_counts()` and `_yr` normalise (`2023.0` → `2023`).
- `startYear` is float after `na_values` → compare via `astype(str).str.replace(r"\.0$", "", regex=True)`.
- Cell 12 `startYear == "2025"` string-compare is broken on numeric col — use numeric compare.
