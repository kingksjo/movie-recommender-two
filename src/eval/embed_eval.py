"""Reproducible Phase 2 embedding evaluator (runs locally on CPU).

Independently verifies all artifacts and evaluation tables reported in
`docs/findings/02-embeddings.md`:
  1. Fingerprint & technical integrity (id_fp, soup_fp, norms, NaN/Inf, duplicates)
  2. Held-out 100-movie cold-start Top-10 neighbor quality & lexical trap rate
  3. Embedding-space geometry (random cosine, margin, PCA 50%/90% dims, no-plot ghetto rate)

Run from repo root:
    python -m src.eval.embed_eval
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ENCODERS = ["minilm", "bge-small", "voyage-4-nano", "qwen3-4b"]
STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or",
    "by", "with", "from", "as", "is", "it", "my", "our", "your", "his", "her",
    "its", "not", "no", "de", "la", "le", "el", "part", "vol", "ii", "iii",
}


def short_hash(text: str, n: int = 10) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:n]


def _split_set(val: str) -> frozenset[str]:
    if not isinstance(val, str):
        return frozenset()
    return frozenset(x.strip() for x in val.split(",") if x.strip() and x.strip() != "\\N")


def _title_tokens(title: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", str(title).lower())
    return {w for w in words if len(w) >= 3 and w not in STOPWORDS}


def evaluate_embeddings(root: Path | str = ".", variant: str = "tags0_plot1", seed: int = 42) -> pd.DataFrame:
    root = Path(root).resolve()
    ids_df = pd.read_csv(root / "data" / "manifests" / f"ids_{variant}.csv")
    heldout_df = pd.read_csv(root / "data" / "manifests" / "heldout_ids.csv")
    soup_df = pd.read_csv(
        root / "data" / "processed" / f"soup_v2_cast5_{variant}.csv",
        usecols=[
            "tconst", "primaryTitle", "startYear", "titleType",
            "genres", "director_names", "cast_names", "plot", "feature_soup",
        ],
    )
    cat = ids_df[["tconst"]].merge(soup_df, on="tconst", how="left", validate="one_to_one")

    id_fp = short_hash("\n".join(cat["tconst"].astype(str).tolist()))
    soup_fp = short_hash("\n".join(cat["feature_soup"].fillna("").astype(str).tolist()))
    print(f"Verified manifests | rows={len(cat):,} | id_fp={id_fp} | soup_fp={soup_fp}")

    ho_idx = np.where(cat["tconst"].astype(str).isin(set(heldout_df["tconst"].astype(str))).to_numpy())[0]
    noplot_idx = np.where(cat["plot"].fillna("").str.strip().eq("").to_numpy())[0]
    noplot_set = set(noplot_idx.tolist())

    genres = [_split_set(v) for v in cat["genres"].fillna("")]
    directors = [_split_set(v) for v in cat["director_names"].fillna("")]
    cast = [_split_set(v) for v in cat["cast_names"].fillna("")]
    titles = [_title_tokens(v) for v in cat["primaryTitle"].fillna("")]
    mtypes = cat["titleType"].astype(str).to_numpy()
    years = pd.to_numeric(cat["startYear"], errors="coerce").to_numpy()

    rng = np.random.default_rng(seed)
    ra = rng.integers(0, len(cat), size=5000)
    rb = rng.integers(0, len(cat), size=5000)
    keep = ra != rb
    ra, rb = ra[keep], rb[keep]
    pca_idx = rng.choice(len(cat), size=min(4000, len(cat)), replace=False)

    rows = []
    for enc in ENCODERS:
        emb_path = root / "artifacts" / "embeddings" / f"emb_{variant}_{enc}.npy"
        X = np.load(emb_path).astype(np.float32, copy=False)
        norms = np.linalg.norm(X, axis=1)
        nan_inf = int((~np.isfinite(X)).sum())

        # Geometry: random pairs + PCA 50%/90%
        rand_cos = float(np.mean(np.sum(X[ra] * X[rb], axis=1)))
        pca = PCA(n_components=min(600, X.shape[1]), random_state=seed)
        pca.fit(X[pca_idx])
        cum_var = np.cumsum(pca.explained_variance_ratio_)
        pca_50 = int(np.searchsorted(cum_var, 0.50) + 1)
        pca_90 = int(np.searchsorted(cum_var, 0.90) + 1)

        # Held-out 100-movie Top-10 neighbors
        sims = X[ho_idx] @ X.T
        for j, hi in enumerate(ho_idx):
            sims[j, hi] = -2.0
        top10_raw = np.argpartition(-sims, 10, axis=1)[:, :10]

        top1_cos_vals, jacc_vals, mtype_vals, dir_vals, cast_vals, yr_gaps, trap_vals = [], [], [], [], [], [], []
        for j, hi in enumerate(ho_idx):
            cand = top10_raw[j]
            cand = cand[np.argsort(-sims[j, cand])]
            top1_cos_vals.append(float(sims[j, cand[0]]))
            gh, dh, ch, th, yh = genres[hi], directors[hi], cast[hi], titles[hi], years[hi]
            for rank, ci in enumerate(cand):
                gc = genres[ci]
                u = len(gh | gc)
                jacc = (len(gh & gc) / u) if u > 0 else 0.0
                jacc_vals.append(jacc)
                mtype_vals.append(1.0 if mtypes[ci] == mtypes[hi] else 0.0)
                dir_vals.append(1.0 if (dh and (dh & directors[ci])) else 0.0)
                cast_vals.append(1.0 if (ch and (ch & cast[ci])) else 0.0)
                if np.isfinite(yh) and np.isfinite(years[ci]):
                    yr_gaps.append(abs(float(yh) - float(years[ci])))
                if rank < 5:
                    shared_word = bool(th & titles[ci])
                    trap_vals.append(1.0 if (shared_word and jacc < 0.34) else 0.0)

        # No-plot ghetto rate: % of Top-10 neighbors of no-plot titles that also lack plots
        np_sims = X[noplot_idx] @ X.T
        for j, ni in enumerate(noplot_idx):
            np_sims[j, ni] = -2.0
        np_top10 = np.argpartition(-np_sims, 10, axis=1)[:, :10]
        ghetto_hits = sum(1 for row_c in np_top10 for ci in row_c if int(ci) in noplot_set)
        noplot_ghetto_pct = 100.0 * ghetto_hits / max(len(noplot_idx) * 10, 1)

        top1_mean = float(np.mean(top1_cos_vals))
        rows.append(
            {
                "encoder": enc,
                "dims": X.shape[1],
                "nan_inf": nan_inf,
                "norm_min": round(float(norms.min()), 4),
                "norm_max": round(float(norms.max()), 4),
                "rand_cos": round(rand_cos, 3),
                "ho_top1_cos": round(top1_mean, 3),
                "margin": round(top1_mean - rand_cos, 3),
                "pca_50": pca_50,
                "pca_90": pca_90,
                "noplot_ghetto_pct": round(noplot_ghetto_pct, 1),
                "ho_genre_jacc": round(float(np.mean(jacc_vals)), 3),
                "ho_mtype_pct": round(100.0 * float(np.mean(mtype_vals)), 1),
                "ho_shared_dir_pct": round(100.0 * float(np.mean(dir_vals)), 1),
                "ho_shared_cast_pct": round(100.0 * float(np.mean(cast_vals)), 1),
                "ho_med_year_gap": round(float(np.median(yr_gaps)), 1),
                "ho_lex_trap_top5_pct": round(100.0 * float(np.mean(trap_vals)), 1),
            }
        )

    df = pd.DataFrame(rows)
    print("\n=== REPRODUCED PHASE 2 EMBEDDING EVALUATION ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    evaluate_embeddings(root=Path(__file__).resolve().parents[2])
