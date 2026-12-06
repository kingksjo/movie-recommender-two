# Phase 3: Semantic IDs (RK-Means `3 x 256`)

Builds discrete Semantic IDs (`<c0, c1, c2>` + `c3` de-dup) from the 4 embedding matrices in `../embedding/` using Residual K-Means fit strictly on the **66,295 non-held-out** movies, then assigns the **100 cold-start movies** in `../heldout_ids.csv` with frozen centroids.

## Quickstart (Local CPU)

1. Install dependencies into the project's `.venv`:
   ```powershell
   ..\.venv\Scripts\pip.exe install -r requirements.txt
   ```
2. Open `Movie_SIDs_tags0_plot1.ipynb` in VS Code / Jupyter and select the `..\.venv` Python kernel.
3. Run all cells top-to-bottom (~3–8 minutes total on CPU for all 4 encoders).

## Outputs (written to `sid/outputs/`)

* `sid_tags0_plot1_{encoder}.csv` — `tconst, movieId, c0, c1, c2, c3, is_heldout`
* `rkmeans_tags0_plot1_{encoder}.npz` — frozen `(3, 256, D)` centroids for future day-one titles
* `sid_log_tags0_plot1.csv` — metrics table feeding Notebook 4 and `blueprint.md`
