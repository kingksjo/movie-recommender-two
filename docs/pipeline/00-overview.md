# Stage 1 Pipeline — Overview

**End goal:** Build one clean, leakage-free catalog (`66,395` titles, `42,055` linked to MovieLens-32M) where every title has a structured `feature_soup` text description, plus a frozen 100-movie cold-start test list ([heldout_ids.csv](../../data/manifests/heldout_ids.csv)).

## Stage 1 Data Flow

```mermaid
flowchart LR
    IMDB["IMDb TSVs\n(basics, ratings, crew, principals, names)"] --> FILTER["Filter numVotes > 1,000\nDrop episodes/shorts/games"]
    FILTER --> CAT["66,395 Catalog Titles\n(clean cast, directors, writers)"]
    TMDB["TMDB API\n(plots_cache.csv)"] --> SOUP["Build Structured Feature Soup\n(tags0_plot1 / tags1_plot1)"]
    CAT --> SOUP
    ML["MovieLens-32M\n(links.csv + ratings.csv)"] --> LINK["Match 42,055 Titles\n(id_map.csv)"]
    CAT --> LINK
    LINK --> HO["Seeded Cold-Start Split\n100 Held-Out Movies (SEED=42)"]
```

## Notebooks (Active vs. Archived)

- **Active:** [`notebooks/01_data_and_soup.ipynb`](../../notebooks/01_data_and_soup.ipynb) *(V3)* — chunked low-RAM IMDb ingestion, clean cast/director/writer parsing, TMDB plot enrichment, structured soup export (`soup_v2_cast5_tags0_plot1.csv`), MovieLens linking, and seeded 100-movie held-out split.
- **Manifest helper:** [`src/data/regen_ids.py`](../../src/data/regen_ids.py) — regenerates `data/manifests/id_map.csv` and `data/manifests/heldout_ids.csv` directly from `soup_v2_cast5_tags0_plot1.csv` + MovieLens-32M without rerunning the full notebook.
- **Archived legacy notebooks (`notebooks/archive/`):**
  - `mv_data_explorer.ipynb` (V1, legacy, 56 cells) — IMDb only, loads everything at once, OOMs on Colab RAM.
  - `mv_data_explorer_efficient.ipynb` (16 cells) — V1 logic rewritten with filter-first chunked reads.
  - `mv-data-explorer-v2.ipynb` (28 cells) — V2 structured soup before TMDB plot & held-out additions.

## Step-by-Step Guides in This Folder

1. [01-ingredients.md](01-ingredients.md) — Raw IMDb tables and columns
2. [02-guest-list.md](02-guest-list.md) — Vote-floor filtering (`numVotes > 1,000`)
3. [03-loading-in-slices.md](03-loading-in-slices.md) — Chunked low-memory streaming
4. [04-people.md](04-people.md) — Clean top-5 cast, directors, and writers
5. [05-final-catalog.md](05-final-catalog.md) — Dropping episodes/shorts to reach the 66k catalog
6. [06-soup.md](06-soup.md) — Structured `feature_soup` format
7. [07-movielens-link.md](07-movielens-link.md) — Linking IMDb `tconst` to MovieLens `movieId`
8. [08-v1-vs-v2-verdict.md](08-v1-vs-v2-verdict.md) — Why V2/V3 replaced V1
9. [09-tag-genome.md](09-tag-genome.md) — Tag Genome coverage skew & leakage analysis
10. [10-plots-heldout.md](10-plots-heldout.md) — TMDB plots & seeded 100-movie cold-start split
