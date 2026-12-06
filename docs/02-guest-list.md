# 2. Guest List — Keeping Only Popular Titles

IMDb has ~12M titles. Most have 5 votes and missing data — useless for recommendations.

V2 step (cell 2):

```python
keep_ids = set(ratings[ratings["numVotes"] > 1000]["tconst"])  # ~108k
```

- Load ratings first (small).
- Keep only `numVotes > 1000`.
- Everything after only loads these IDs.

**Why 1000?** Just a heuristic = "enough people saw it to rank it".
Trade-off: we lose obscure-but-good movies. It also confuses popularity with quality — a future fix is ranking with `WR = v/(v+m)*R + m/(v+m)*C`.
