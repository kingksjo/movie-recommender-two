# 7. MovieLens Link — Ratings Later

V2 cell 27 only bridges IDs, it does not load ratings yet:

```python
merged_data["imdbId"] = merged_data["tconst"].str[2:].astype(int)  # tt0114709 -> 114709
ml = merged_data.merge(links[["movieId", "imdbId", "tmdbId"]], on="imdbId", how="inner")
```

Logged result: `catalog: 66233 → matched: 42022`, no dupes. Mostly `movie 38812, tvMovie 2417`.

**Empty slots:** `build_soup` has `Tags:` / `Plot:` code (`r.get("tags","")`), but the table has no such columns → always blank. Fill later with MovieLens `genome-scores / tags.csv` or TMDB overviews and the soup picks them up automatically.

**Still missing for recs:** `ratings.csv` join, train/test split, vectorizer (TF-IDF/embeddings), similarity + precision@k eval.
