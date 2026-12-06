# 3. Loading in Slices — Not Crashing

V1 loaded full 12M / 102M / 15M tables → 8–12GB RAM → Colab dies.

V2 (cell 3, backported into the efficient notebook) reads 2M rows at a time:

```python
for chunk in pd.read_csv(url, usecols=cols, na_values=["\\N"], chunksize=2_000_000):
    keep only rows on the guest list
```

Helpers:

- `usecols` — only load columns we use.
- `na_values=["\\N"]` — IMDb's blank marker becomes real blank.
- `dtype` (efficient only) — `string / category / int16` instead of `object`.

Result: principals `102M → ~1.9M`, names `15.7M → ~393k`, peak <1GB.

Carry-over note: V2 still lacks the efficient notebook's `dtype=` + `del + gc.collect()` per stage and throws `DtypeWarning col 7`. Copy that over.
