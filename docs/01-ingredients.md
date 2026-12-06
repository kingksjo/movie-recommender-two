# 1. Ingredients — What We Start With

5 big IMDb files (downloaded as `.tsv.gz`):

- `title.basics` — every title: id (`tconst`), type (movie/series/episode), names, year, runtime, genres
- `title.ratings` — id + score (`averageRating`) + vote count (`numVotes`). Small: ~1.7M rows.
- `title.principals` — who acted in what. Giant: ~102M rows. Uses codes (`nconst`), not names.
- `name.basics` — code → real name (`nm0000158` → Tom Hanks). ~15.7M rows.
- `title.crew` — id + director codes + writer codes. Cells can hold many codes: `nm1,nm2`.

1 small helper:

- `links.csv` — translator: `movieId, imdbId, tmdbId`. E.g. IMDb `tt0114709` = MovieLens `114709`.

IMDb gives the *text*. MovieLens will later give the *ratings* (who liked what).
