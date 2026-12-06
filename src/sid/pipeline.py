"""End-to-end Stage 3 pipeline: Option 2 (Fit RK-Means on MovieLens, Assign Everyone)."""

from __future__ import annotations

import datetime
import gc
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import (
    centered_r2,
    codebook_health,
    cold_start_coverage,
    collision_summary,
    cramers_v,
    hierarchical_coherence,
    noplot_top5_pct,
    reconstruction_cosine,
    uncentered_residual_energy,
)
from .rkmeans import RKMeansConfig, RKMeansTokenizer, assign_dedup_c3, validate_unit_norms

DEFAULT_ENCODERS = ["minilm", "bge-small", "voyage-4-nano", "qwen3-4b"]


@dataclass(frozen=True)
class SIDPaths:
    """Resolved project paths for Stage 3 Semantic ID generation."""

    root: Path
    variant: str = "tags0_plot1"
    run_tag: str = "ml_fit"

    @property
    def ids_file(self) -> Path:
        return self.root / "data" / "manifests" / f"ids_{self.variant}.csv"

    @property
    def id_map_file(self) -> Path:
        return self.root / "data" / "manifests" / "id_map.csv"

    @property
    def heldout_file(self) -> Path:
        return self.root / "data" / "manifests" / "heldout_ids.csv"

    @property
    def soup_file(self) -> Path:
        return self.root / "data" / "processed" / f"soup_v2_cast5_{self.variant}.csv"

    @property
    def emb_dir(self) -> Path:
        return self.root / "artifacts" / "embeddings"

    @property
    def out_dir(self) -> Path:
        return self.root / "artifacts" / "sids" / self.run_tag

    @property
    def log_file(self) -> Path:
        return self.out_dir / f"sid_log_ml_{self.variant}.csv"

    def emb_file(self, encoder: str) -> Path:
        return self.emb_dir / f"emb_{self.variant}_{encoder}.npy"

    def sid_file(self, encoder: str) -> Path:
        return self.out_dir / f"sid_ml_{self.variant}_{encoder}.csv"

    def npz_file(self, encoder: str) -> Path:
        return self.out_dir / f"rkmeans_ml_{self.variant}_{encoder}.npz"


def short_hash(text: str, n: int = 10) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:n]


def load_catalog(paths: SIDPaths) -> tuple[pd.DataFrame, str]:
    """Load and strictly align catalog metadata with `ids_{variant}.csv`.

    Adds three boolean split columns:
      - `in_movielens`: title has a MovieLens movieId (42,055 titles)
      - `is_heldout`: title is in the 100-movie cold-start test set
      - `train_mask`: `in_movielens & ~is_heldout` (41,955 titles used for `.fit()`)
    """
    for p in [paths.ids_file, paths.soup_file, paths.id_map_file, paths.heldout_file]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required input file: {p}")

    ids_df = pd.read_csv(paths.ids_file)
    soup_df = pd.read_csv(
        paths.soup_file,
        usecols=[
            "tconst",
            "primaryTitle",
            "startYear",
            "titleType",
            "genres",
            "plot",
            "tags",
            "feature_soup",
        ],
    )
    id_map = pd.read_csv(paths.id_map_file, usecols=["tconst", "movieId"])
    heldout_df = pd.read_csv(paths.heldout_file)

    assert ids_df["tconst"].is_unique, "Duplicate tconsts in ids file"
    assert soup_df["tconst"].is_unique, "Duplicate tconsts in soup file"
    assert id_map["tconst"].is_unique, "Duplicate tconsts in id_map"

    catalog = ids_df[["tconst"]].merge(soup_df, on="tconst", how="left", validate="one_to_one")
    catalog = catalog.merge(id_map, on="tconst", how="left", validate="one_to_one")

    heldout_tconsts = set(heldout_df["tconst"].astype(str))
    catalog["in_movielens"] = catalog["movieId"].notna()
    catalog["is_heldout"] = catalog["tconst"].astype(str).isin(heldout_tconsts)
    catalog["train_mask"] = catalog["in_movielens"] & (~catalog["is_heldout"])
    catalog["has_plot"] = catalog["plot"].fillna("").str.strip().ne("").astype(np.int8)
    catalog["has_tags_meta"] = catalog["tags"].fillna("").str.strip().ne("").astype(np.int8)

    # Leakage & integrity guards
    n_heldout = int(catalog["is_heldout"].sum())
    assert n_heldout == len(heldout_df), (
        f"Expected {len(heldout_df)} held-out titles, matched {n_heldout}"
    )
    assert bool(catalog.loc[catalog["is_heldout"], "in_movielens"].all()), (
        "All held-out titles must be in MovieLens!"
    )
    assert not bool((catalog["train_mask"] & catalog["is_heldout"]).any()), (
        "Leakage detected: held-out title inside train_mask!"
    )
    if paths.variant.startswith("tags0"):
        n_tag_leak = int(catalog["feature_soup"].fillna("").str.contains(r"\| Tags:", regex=True).sum())
        assert n_tag_leak == 0, f"Tag leakage in {paths.variant}: {n_tag_leak} rows contain '| Tags:'"

    id_fp = short_hash("\n".join(catalog["tconst"].astype(str).tolist()))
    return catalog, id_fp


def run_encoder(
    encoder: str,
    catalog: pd.DataFrame,
    id_fp: str,
    paths: SIDPaths,
    config: RKMeansConfig = RKMeansConfig(),
    force_rebuild: bool = True,
    verbose: bool = True,
) -> dict:
    """Fit Option 2 RK-Means on MovieLens-only train rows and assign all 66k titles."""
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = paths.emb_file(encoder)
    sid_path = paths.sid_file(encoder)
    npz_path = paths.npz_file(encoder)

    if not emb_path.exists():
        raise FileNotFoundError(f"Missing embedding matrix: {emb_path}")

    if verbose:
        print("=" * 72)
        print(f"ENCODER: {encoder} | fit_scope=movielens_only | run_tag={paths.run_tag}")

    X = np.load(emb_path).astype(np.float32, copy=False)
    n_rows, dims = X.shape
    assert n_rows == len(catalog), f"Row mismatch: {n_rows} embeddings vs {len(catalog)} catalog rows"
    min_norm, max_norm = validate_unit_norms(X)

    in_ml = catalog["in_movielens"].to_numpy(dtype=bool)
    is_ho = catalog["is_heldout"].to_numpy(dtype=bool)
    train_mask = catalog["train_mask"].to_numpy(dtype=bool)
    ml_all_mask = in_ml

    if npz_path.exists() and sid_path.exists() and not force_rebuild:
        if verbose:
            print(f"  Loading existing frozen tokenizer from {npz_path.name} (force_rebuild=False)")
        tok = RKMeansTokenizer.load(npz_path)
    else:
        tok = RKMeansTokenizer(config=config).fit(X[train_mask], verbose=verbose)
        tok.save(
            npz_path,
            extra_meta={
                "variant": np.array(paths.variant),
                "encoder": np.array(encoder),
                "fit_scope": np.array("movielens_only"),
                "id_fp": np.array(id_fp),
                "n_train": np.int32(train_mask.sum()),
            },
        )

    codes, residuals, reconstructed = tok.encode(X)
    c3 = assign_dedup_c3(codes, in_ml, is_ho, catalog["tconst"].astype(str).to_numpy())

    # Save SID table (all 66,395 titles, with explicit in_movielens + is_heldout flags)
    out_df = pd.DataFrame(
        {
            "tconst": catalog["tconst"].astype(str),
            "movieId": catalog["movieId"].astype("Int64"),
            "in_movielens": in_ml,
            "is_heldout": is_ho,
            "c0": codes[:, 0],
            "c1": codes[:, 1],
            "c2": codes[:, 2],
            "c3": c3,
        }
    )
    out_df.to_csv(sid_path, index=False)

    # ---- Diagnostics ----
    assert tok.train_mean_ is not None
    r2_ml = [round(centered_r2(X[train_mask], residuals[l][train_mask], tok.train_mean_), 4) for l in range(config.n_levels)]
    r2_ho = [round(centered_r2(X[is_ho], residuals[l][is_ho], tok.train_mean_), 4) for l in range(config.n_levels)]
    re_ml = [round(uncentered_residual_energy(X[train_mask], residuals[l][train_mask]), 4) for l in range(config.n_levels)]

    cos_train_ml = round(reconstruction_cosine(X[train_mask], reconstructed[train_mask]), 4)
    cos_ho_ml = round(reconstruction_cosine(X[is_ho], reconstructed[is_ho]), 4)

    health_ml = [codebook_health(codes[train_mask, l], config.k_clusters) for l in range(config.n_levels)]
    coll_ml = collision_summary(codes[ml_all_mask])
    coll_all = collision_summary(codes)
    cs = cold_start_coverage(codes, in_ml, is_ho)

    has_plot_ml = catalog.loc[ml_all_mask, "has_plot"].to_numpy()
    has_tags_ml = catalog.loc[ml_all_mask, "has_tags_meta"].to_numpy()
    v_plot_ml = cramers_v(codes[ml_all_mask, 0], has_plot_ml)
    v_tags_ml = cramers_v(codes[ml_all_mask, 0], has_tags_ml)
    noplot_top5_ml = noplot_top5_pct(codes[ml_all_mask, 0], has_plot_ml)

    coh = hierarchical_coherence(X, codes, catalog["genres"], ml_all_mask, seed=config.seed)

    # Verify zero unrated-before-ML c3 leakage
    ho_c3_stolen_by_unrated = 0
    if int(is_ho.sum()) > 0:
        unrated_keys = set(
            zip(codes[~in_ml, 0].tolist(), codes[~in_ml, 1].tolist(), codes[~in_ml, 2].tolist())
        )
        for row_idx in np.where(ml_all_mask)[0]:
            k = (int(codes[row_idx, 0]), int(codes[row_idx, 1]), int(codes[row_idx, 2]))
            if k in unrated_keys and int(c3[row_idx]) > 0:
                # Check if any unrated title has a smaller c3 in this bucket
                same = (
                    (codes[:, 0] == k[0]) & (codes[:, 1] == k[1]) & (codes[:, 2] == k[2]) & (~in_ml)
                )
                if np.any(c3[same] < c3[row_idx]):
                    ho_c3_stolen_by_unrated += 1
    assert ho_c3_stolen_by_unrated == 0, "c3 priority bug: unrated title beat MovieLens title!"

    row = {
        "variant": paths.variant,
        "fit_scope": "movielens_only",
        "encoder": encoder,
        "dims": dims,
        "total_rows": n_rows,
        "train_ml_rows": int(train_mask.sum()),
        "ml_rows": int(ml_all_mask.sum()),
        "norm_min": round(min_norm, 5),
        "norm_max": round(max_norm, 5),
        # MovieLens (42,055) uniqueness & collisions
        "ml_unique_sids_3": coll_ml["unique_sids_3"],
        "ml_pct_unique_3": coll_ml["pct_unique_3"],
        "ml_collided_extra": coll_ml["collided_extra_items"],
        "ml_largest_collision_group": coll_ml["largest_collision_group"],
        # Full catalog (66,395) uniqueness
        "all_unique_sids_3": coll_all["unique_sids_3"],
        "all_pct_unique_3": coll_all["pct_unique_3"],
        "all_largest_collision_group": coll_all["largest_collision_group"],
        # Codebook health on seen MovieLens titles (41,955)
        "used_ml_L1": health_ml[0]["used"],
        "used_ml_L2": health_ml[1]["used"],
        "used_ml_L3": health_ml[2]["used"],
        "dead_ml_L1": health_ml[0]["dead"],
        "dead_ml_L2": health_ml[1]["dead"],
        "dead_ml_L3": health_ml[2]["dead"],
        "lt10_ml_L1": health_ml[0]["lt10"],
        "lt10_ml_L2": health_ml[1]["lt10"],
        "lt10_ml_L3": health_ml[2]["lt10"],
        "min_ml_L1": health_ml[0]["min"],
        "min_ml_L2": health_ml[1]["min"],
        "min_ml_L3": health_ml[2]["min"],
        "p25_ml_L1": health_ml[0]["p25"],
        "p25_ml_L2": health_ml[1]["p25"],
        "p25_ml_L3": health_ml[2]["p25"],
        "max_pct_ml_L1": health_ml[0]["max_pct"],
        "max_pct_ml_L2": health_ml[1]["max_pct"],
        "max_pct_ml_L3": health_ml[2]["max_pct"],
        "entropy_ml_L1": health_ml[0]["entropy_bits"],
        "entropy_ml_L2": health_ml[1]["entropy_bits"],
        "entropy_ml_L3": health_ml[2]["entropy_bits"],
        # Centered R^2 (true variance explained) + legacy uncentered residual energy
        "centered_r2_ml_L1": r2_ml[0],
        "centered_r2_ml_L2": r2_ml[1],
        "centered_r2_ml_L3": r2_ml[2],
        "centered_r2_ho_L1": r2_ho[0],
        "centered_r2_ho_L2": r2_ho[1],
        "centered_r2_ho_L3": r2_ho[2],
        "resid_energy_ml_L1": re_ml[0],
        "resid_energy_ml_L2": re_ml[1],
        "resid_energy_ml_L3": re_ml[2],
        "recon_cos_train_ml": cos_train_ml,
        "recon_cos_ho_ml": cos_ho_ml,
        # Cold-start coverage on 100 held-out movies
        "heldout_c0_hit": cs["heldout_c0_hit"],
        "heldout_c0c1_hit": cs["heldout_c0c1_hit"],
        "heldout_exact_3tok_overlap_ml": cs["heldout_exact_3tok_overlap_ml"],
        # Metadata skew (on MovieLens titles)
        "c0_cramers_v_plot_ml": v_plot_ml,
        "c0_cramers_v_tags_ml": v_tags_ml,
        "noplot_top5_ml_pct": noplot_top5_ml,
        # Semantic hierarchy coherence (MovieLens titles)
        **coh,
        # Runtime & convergence
        "iters_L1": tok.n_iters_[0] if len(tok.n_iters_) > 0 else -1,
        "iters_L2": tok.n_iters_[1] if len(tok.n_iters_) > 1 else -1,
        "iters_L3": tok.n_iters_[2] if len(tok.n_iters_) > 2 else -1,
        "fit_seconds": round(tok.fit_seconds_, 1),
        "id_fp": id_fp,
        "date": datetime.date.today().isoformat(),
    }

    if verbose:
        print(
            f"  ML Unique 3-tok: {row['ml_unique_sids_3']:,}/{row['ml_rows']:,} "
            f"({row['ml_pct_unique_3']}%) | max group={row['ml_largest_collision_group']}"
        )
        print(
            f"  Centered R^2 (ML train): L1={r2_ml[0]:.3f} -> L2={r2_ml[1]:.3f} -> L3={r2_ml[2]:.3f} "
            f"| Held-out L3={r2_ho[2]:.3f}"
        )
        print(
            f"  Codebook ML dead={row['dead_ml_L1']}/{row['dead_ml_L2']}/{row['dead_ml_L3']} "
            f"| <10={row['lt10_ml_L1']}/{row['lt10_ml_L2']}/{row['lt10_ml_L3']} "
            f"| entropy={row['entropy_ml_L1']}/{row['entropy_ml_L2']}/{row['entropy_ml_L3']} bits"
        )
        print(
            f"  Held-out hits (of 100): c0={cs['heldout_c0_hit']} | "
            f"(c0,c1)={cs['heldout_c0c1_hit']} | exact 3-tok={cs['heldout_exact_3tok_overlap_ml']}"
        )
        print(f"  Saved -> {sid_path.name} + {npz_path.name} ({row['fit_seconds']}s)")

    del X, residuals, reconstructed
    gc.collect()
    return row


def run_all_encoders(
    root: Path | str = ".",
    encoders: list[str] | None = None,
    variant: str = "tags0_plot1",
    run_tag: str = "ml_fit",
    config: RKMeansConfig = RKMeansConfig(),
    force_rebuild: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run Option 2 SID pipeline across all requested encoders and write log CSV."""
    paths = SIDPaths(root=Path(root).resolve(), variant=variant, run_tag=run_tag)
    catalog, id_fp = load_catalog(paths)
    if verbose:
        print(
            f"Loaded catalog: {len(catalog):,} total | "
            f"{int(catalog['in_movielens'].sum()):,} MovieLens "
            f"({int(catalog['train_mask'].sum()):,} train + {int(catalog['is_heldout'].sum())} held-out) | "
            f"{int((~catalog['in_movielens']).sum()):,} unrated IMDb/TV | fp={id_fp}"
        )

    rows = []
    for enc in encoders or DEFAULT_ENCODERS:
        rows.append(
            run_encoder(
                encoder=enc,
                catalog=catalog,
                id_fp=id_fp,
                paths=paths,
                config=config,
                force_rebuild=force_rebuild,
                verbose=verbose,
            )
        )

    log_df = pd.DataFrame(rows)
    log_df.to_csv(paths.log_file, index=False)
    if verbose:
        print(f"\nWrote Option 2 metrics log -> {paths.log_file}")
    return log_df


if __name__ == "__main__":
    run_all_encoders(root=Path(__file__).resolve().parents[2])
