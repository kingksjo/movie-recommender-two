"""Diagnostic metrics for evaluating Semantic ID quality and codebook health."""

from __future__ import annotations

import numpy as np
import pandas as pd


def centered_r2(X: np.ndarray, residual: np.ndarray, train_mean: np.ndarray) -> float:
    """True variance explained relative to the training-set mean vector.

    Unlike un-centered `||r||^2 / ||x||^2`, this is invariant to embedding-space
    anisotropy (so tightly squeezed spaces like bge-small are not artificially favored).
    """
    centered = X.astype(np.float64) - train_mean.astype(np.float64)[None, :]
    total_ss = float(np.sum(centered * centered))
    if total_ss <= 0.0:
        return 0.0
    resid_ss = float(np.sum(residual.astype(np.float64) ** 2))
    return 1.0 - (resid_ss / total_ss)


def uncentered_residual_energy(X: np.ndarray, residual: np.ndarray) -> float:
    """Legacy un-centered residual energy `||r||^2 / ||x||^2` kept for baseline comparison."""
    x_ss = float(np.sum(X.astype(np.float64) ** 2))
    if x_ss <= 0.0:
        return 0.0
    r_ss = float(np.sum(residual.astype(np.float64) ** 2))
    return r_ss / x_ss


def reconstruction_cosine(X: np.ndarray, reconstructed: np.ndarray) -> float:
    """Mean cosine similarity between original embeddings and summed SID centroids."""
    x_norm = np.linalg.norm(X, axis=1) + 1e-12
    r_norm = np.linalg.norm(reconstructed, axis=1) + 1e-12
    dots = np.sum(X * reconstructed, axis=1)
    return float(np.mean(dots / (x_norm * r_norm)))


def codebook_health(codes_1d: np.ndarray, k_clusters: int = 256) -> dict[str, float | int]:
    """Measure both top-end concentration and bottom-tail collapse for one code level."""
    counts = np.bincount(codes_1d.astype(np.int64), minlength=k_clusters)
    n = int(counts.sum())
    probs = counts[counts > 0] / max(n, 1)
    entropy_bits = float(-np.sum(probs * np.log2(probs))) if len(probs) else 0.0
    return {
        "used": int(np.sum(counts > 0)),
        "dead": int(np.sum(counts == 0)),
        "lt10": int(np.sum(counts < 10)),
        "min": int(counts.min()),
        "p25": float(np.percentile(counts, 25)),
        "median": float(np.median(counts)),
        "max": int(counts.max()),
        "max_pct": round(100.0 * float(counts.max()) / max(n, 1), 2),
        "entropy_bits": round(entropy_bits, 3),
    }


def collision_summary(codes: np.ndarray) -> dict[str, float | int]:
    """Compute 3-token `<c0, c1, c2>` uniqueness and worst-case bucket size."""
    n = len(codes)
    keys = (
        codes[:, 0].astype(np.int64) * 65536
        + codes[:, 1].astype(np.int64) * 256
        + codes[:, 2].astype(np.int64)
    )
    _, counts = np.unique(keys, return_counts=True)
    unique_3 = int(len(counts))
    return {
        "unique_sids_3": unique_3,
        "pct_unique_3": round(100.0 * unique_3 / max(n, 1), 2),
        "collided_extra_items": int(n - unique_3),
        "largest_collision_group": int(counts.max()) if len(counts) else 0,
    }


def cramers_v(codes_1d: np.ndarray, binary_flag: np.ndarray) -> float:
    """Bias-free Cramér's V association (0 = none, 1 = perfect) between c0 and a binary flag."""
    ct = pd.crosstab(codes_1d, binary_flag).to_numpy(dtype=np.float64)
    n = ct.sum()
    if n == 0 or ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    row_sum = ct.sum(axis=1, keepdims=True)
    col_sum = ct.sum(axis=0, keepdims=True)
    expected = (row_sum @ col_sum) / n
    valid = expected > 0
    chi2 = float(np.sum(((ct[valid] - expected[valid]) ** 2) / expected[valid]))
    k = min(ct.shape) - 1
    return round(float(np.sqrt(chi2 / (n * k))), 4) if k > 0 else 0.0


def noplot_top5_pct(c0: np.ndarray, has_plot: np.ndarray) -> float:
    """Percentage of missing-plot titles concentrated into the top-5 L1 clusters."""
    no_plot_c0 = c0[has_plot == 0]
    if len(no_plot_c0) == 0:
        return 0.0
    top5 = pd.Series(no_plot_c0).value_counts().head(5).sum()
    return round(100.0 * float(top5) / len(no_plot_c0), 1)


def cold_start_coverage(
    codes: np.ndarray, in_movielens: np.ndarray, is_heldout: np.ndarray
) -> dict[str, int]:
    """Check how many held-out movies share c0, (c0, c1), or (c0, c1, c2) with seen ML movies."""
    seen_mask = in_movielens & ~is_heldout
    ho_mask = in_movielens & is_heldout

    seen_c0 = set(codes[seen_mask, 0].tolist())
    seen_c01 = set(zip(codes[seen_mask, 0].tolist(), codes[seen_mask, 1].tolist()))
    seen_c012 = set(
        zip(
            codes[seen_mask, 0].tolist(),
            codes[seen_mask, 1].tolist(),
            codes[seen_mask, 2].tolist(),
        )
    )

    ho_codes = codes[ho_mask]
    c0_hit = sum(1 for row in ho_codes if int(row[0]) in seen_c0)
    c01_hit = sum(1 for row in ho_codes if (int(row[0]), int(row[1])) in seen_c01)
    c012_hit = sum(
        1 for row in ho_codes if (int(row[0]), int(row[1]), int(row[2])) in seen_c012
    )
    return {
        "heldout_n": int(ho_mask.sum()),
        "heldout_c0_hit": c0_hit,
        "heldout_c0c1_hit": c01_hit,
        "heldout_exact_3tok_overlap_ml": c012_hit,
    }


def _genre_sets(genres_series: pd.Series) -> list[frozenset[str]]:
    out: list[frozenset[str]] = []
    for val in genres_series.fillna("").astype(str):
        parts = [g.strip() for g in val.split(",") if g.strip() and g.strip() != "\\N"]
        out.append(frozenset(parts))
    return out


def _pair_metrics(
    X: np.ndarray, genre_sets: list[frozenset[str]], idx_a: np.ndarray, idx_b: np.ndarray
) -> tuple[float, float]:
    if len(idx_a) == 0:
        return float("nan"), float("nan")
    cos = float(np.mean(np.sum(X[idx_a] * X[idx_b], axis=1)))
    jacc_vals = []
    for a, b in zip(idx_a.tolist(), idx_b.tolist()):
        ga, gb = genre_sets[a], genre_sets[b]
        union = len(ga | gb)
        if union > 0:
            jacc_vals.append(len(ga & gb) / union)
    jacc = float(np.mean(jacc_vals)) if jacc_vals else float("nan")
    return round(cos, 4), round(jacc, 4)


def hierarchical_coherence(
    X: np.ndarray,
    codes: np.ndarray,
    genres_series: pd.Series,
    mask: np.ndarray,
    seed: int = 42,
    n_pairs: int = 10000,
) -> dict[str, float]:
    """Verify cosine similarity & genre Jaccard climb from random -> c0 -> (c0,c1) -> (c0,c1,c2)."""
    rng = np.random.default_rng(seed)
    idx = np.where(mask)[0]
    X_sub = X[idx]
    c_sub = codes[idx]
    g_sub = _genre_sets(genres_series.iloc[idx])
    n = len(idx)

    # Random baseline pairs
    ra = rng.integers(0, n, size=n_pairs)
    rb = rng.integers(0, n, size=n_pairs)
    keep = ra != rb
    rand_cos, rand_jacc = _pair_metrics(X_sub, g_sub, ra[keep], rb[keep])

    def sample_group_pairs(group_keys: np.ndarray) -> tuple[float, float]:
        df = pd.DataFrame({"g": group_keys, "i": np.arange(n, dtype=np.int32)})
        groups = [grp["i"].to_numpy() for _, grp in df.groupby("g") if len(grp) >= 2]
        if not groups:
            return float("nan"), float("nan")
        weights = np.array([len(g) * (len(g) - 1) for g in groups], dtype=np.float64)
        weights /= weights.sum()
        chosen_groups = rng.choice(len(groups), size=n_pairs, p=weights)
        pa = np.empty(n_pairs, dtype=np.int32)
        pb = np.empty(n_pairs, dtype=np.int32)
        for k, gi in enumerate(chosen_groups):
            members = groups[gi]
            a, b = rng.choice(members, size=2, replace=False)
            pa[k] = a
            pb[k] = b
        return _pair_metrics(X_sub, g_sub, pa, pb)

    c0_key = c_sub[:, 0].astype(np.int64)
    c01_key = c0_key * 256 + c_sub[:, 1].astype(np.int64)
    c012_key = c01_key * 256 + c_sub[:, 2].astype(np.int64)

    c0_cos, c0_jacc = sample_group_pairs(c0_key)
    c01_cos, c01_jacc = sample_group_pairs(c01_key)
    c012_cos, c012_jacc = sample_group_pairs(c012_key)

    return {
        "coh_rand_cos": rand_cos,
        "coh_c0_cos": c0_cos,
        "coh_c01_cos": c01_cos,
        "coh_c012_cos": c012_cos,
        "coh_rand_jacc": rand_jacc,
        "coh_c0_jacc": c0_jacc,
        "coh_c01_jacc": c01_jacc,
        "coh_c012_jacc": c012_jacc,
    }
