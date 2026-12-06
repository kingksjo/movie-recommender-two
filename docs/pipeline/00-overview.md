# Movie RecSys — Overview

**End goal:** one table where each movie has one `feature_soup` paragraph.
A recommender reads that paragraph later to find similar movies.

**Pipelines:**
- `mv_data_explorer.ipynb` (V1, legacy, 56 cells) — IMDb only, loads everything at once, crashes on big RAM.
- `mv_data_explorer_efficient.ipynb` (16 cells) — same V1 logic/output, but filter-first + chunked reads. Safe file: `movie_data_efficient.csv`.
- `Data_extractor_for_IMDB_and_Movie_Lens.ipynb` (V2, 28 cells) — better people fix, structured soup, drops episodes, links to MovieLens. Safe file: `movie_data_v2.csv`.

**V2 in 7 steps:** ingredients → guest list → slices → people → catalog → soup → MovieLens link.
Each step has its own file in this folder.