"""Residual K-Means (RK-Means) tokenizer for Semantic IDs."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


@dataclass(frozen=True)
class RKMeansConfig:
    """Locked hyperparameters shared across all encoders for fair comparison."""

    n_levels: int = 3
    k_clusters: int = 256
    seed: int = 42
    init: str = "random"  # Avoids k-means++ outlier-chasing collapse on L2/L3 residuals
    max_iter: int = 100
    n_init: int = 1


def validate_unit_norms(X: np.ndarray, tol: float = 1e-2) -> tuple[float, float]:
    """Verify every embedding row (not just a slice) is L2-normalized."""
    norms = np.linalg.norm(X, axis=1)
    min_norm = float(norms.min())
    max_norm = float(norms.max())
    if abs(min_norm - 1.0) > tol or abs(max_norm - 1.0) > tol:
        raise ValueError(
            f"Embeddings must be unit-normalized within {tol}; "
            f"got norms in [{min_norm:.5f}, {max_norm:.5f}]"
        )
    return min_norm, max_norm


def _nearest_centroid(residual: np.ndarray, centroids: np.ndarray, chunk_size: int = 16384) -> np.ndarray:
    """Assign each row of `residual` to its closest Euclidean centroid in chunks."""
    n = residual.shape[0]
    codes = np.empty(n, dtype=np.int32)
    c_sq = np.sum(centroids * centroids, axis=1)  # (K,)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = residual[start:end]
        # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c (||x||^2 doesn't affect argmin)
        dists = c_sq[None, :] - 2.0 * (chunk @ centroids.T)
        codes[start:end] = np.argmin(dists, axis=1).astype(np.int32)
    return codes


class RKMeansTokenizer:
    """Coarse-to-fine Residual K-Means quantizer (L levels x K centroids).

    Determinism note:
      - Inference via `load()` + `encode()` is 100.00% bit-exact across runs.
      - Multi-threaded OpenMP Lloyd K-Means during `.fit()` reduces float32 sums
        in thread-completion order, which can shift ~9% of boundary L3 codes on
        re-fit (macro quality is unchanged). Set `OMP_NUM_THREADS=1` if bit-exact
        re-fitting is needed, and treat the saved `.npz` file as the canonical
        frozen artifact for Phase 4.
    """

    def __init__(self, config: RKMeansConfig = RKMeansConfig()):
        self.config = config
        self.centroids_: np.ndarray | None = None
        self.train_mean_: np.ndarray | None = None
        self.n_iters_: list[int] = []
        self.fit_seconds_: float = 0.0

    def fit(self, X_train: np.ndarray, verbose: bool = True) -> "RKMeansTokenizer":
        """Fit centroids sequentially on training residuals only (never held-out)."""
        X_train = np.ascontiguousarray(X_train, dtype=np.float32)
        n_rows, dims = X_train.shape
        cfg = self.config

        self.train_mean_ = X_train.mean(axis=0, dtype=np.float64).astype(np.float32)
        centroids = np.empty((cfg.n_levels, cfg.k_clusters, dims), dtype=np.float32)
        residual = X_train.copy()
        n_iters: list[int] = []

        t0 = time.perf_counter()
        for level in range(cfg.n_levels):
            km = KMeans(
                n_clusters=cfg.k_clusters,
                init=cfg.init,
                n_init=cfg.n_init,
                max_iter=cfg.max_iter,
                random_state=cfg.seed + level,
            )
            labels = km.fit_predict(residual)
            level_centroids = km.cluster_centers_.astype(np.float32)
            centroids[level] = level_centroids
            residual -= level_centroids[labels]
            n_iters.append(int(km.n_iter_))

            if verbose:
                used = int(len(np.unique(labels)))
                print(
                    f"  L{level + 1}: used {used}/{cfg.k_clusters} clusters "
                    f"| iters={km.n_iter_}/{cfg.max_iter}"
                )

        self.fit_seconds_ = time.perf_counter() - t0
        self.centroids_ = centroids
        self.n_iters_ = n_iters
        return self

    def encode(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
        """Assign `<c0, ..., c_{L-1}>` to any matrix X using frozen centroids.

        Returns:
            codes: (N, L) int32 cluster IDs
            residuals: list of L residual arrays (N, D) float32 after each level
            reconstructed: (N, D) float32 sum of selected centroids
        """
        if self.centroids_ is None:
            raise RuntimeError("Tokenizer must be fit or loaded before calling encode().")

        X = np.ascontiguousarray(X, dtype=np.float32)
        n_rows, dims = X.shape
        n_levels = self.centroids_.shape[0]

        codes = np.empty((n_rows, n_levels), dtype=np.int32)
        residual = X.copy()
        reconstructed = np.zeros((n_rows, dims), dtype=np.float32)
        residuals_per_level: list[np.ndarray] = []

        for level in range(n_levels):
            c_mat = self.centroids_[level]
            level_codes = _nearest_centroid(residual, c_mat)
            codes[:, level] = level_codes
            chosen = c_mat[level_codes]
            residual -= chosen
            reconstructed += chosen
            residuals_per_level.append(residual.copy())

        return codes, residuals_per_level, reconstructed

    def save(self, path: Path | str, extra_meta: dict | None = None) -> None:
        """Persist frozen centroids, train mean, and config to `.npz`."""
        if self.centroids_ is None or self.train_mean_ is None:
            raise RuntimeError("Nothing to save: tokenizer has not been fit.")
        payload = {
            "centroids": self.centroids_,
            "train_mean": self.train_mean_,
            "n_iters": np.array(self.n_iters_, dtype=np.int32),
            "n_levels": np.int32(self.config.n_levels),
            "k_clusters": np.int32(self.config.k_clusters),
            "seed": np.int32(self.config.seed),
            "max_iter": np.int32(self.config.max_iter),
        }
        if extra_meta:
            payload.update(extra_meta)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: Path | str) -> "RKMeansTokenizer":
        """Reload frozen centroids from `.npz` for inference on new titles."""
        data = np.load(path, allow_pickle=False)
        cfg = RKMeansConfig(
            n_levels=int(data["n_levels"]),
            k_clusters=int(data["k_clusters"]),
            seed=int(data["seed"]),
            max_iter=int(data["max_iter"]),
        )
        tok = cls(config=cfg)
        tok.centroids_ = data["centroids"].astype(np.float32)
        tok.train_mean_ = data["train_mean"].astype(np.float32)
        tok.n_iters_ = [int(x) for x in data["n_iters"]]
        return tok


def assign_dedup_c3(
    codes: np.ndarray,
    in_movielens: np.ndarray,
    is_heldout: np.ndarray,
    tconsts: np.ndarray,
) -> np.ndarray:
    """Assign deterministic `c3` tie-breaker inside colliding `<c0, c1, c2>` buckets.

    Priority order inside any colliding bucket:
      0 = seen MovieLens titles (in_movielens & ~is_heldout)
      1 = held-out MovieLens titles (in_movielens & is_heldout)
      2 = unrated IMDb/TV titles (~in_movielens)
    Ties within the same tier break alphabetically by `tconst`.

    This guarantees an unrated title can never steal `c3 = 0` from a MovieLens movie.
    """
    n = len(tconsts)
    tier = np.where(
        in_movielens & ~is_heldout,
        0,
        np.where(in_movielens & is_heldout, 1, 2),
    ).astype(np.int8)

    df = pd.DataFrame(
        {
            "orig_idx": np.arange(n, dtype=np.int32),
            "c0": codes[:, 0],
            "c1": codes[:, 1],
            "c2": codes[:, 2],
            "tier": tier,
            "tconst": tconsts,
        }
    )
    df = df.sort_values(["c0", "c1", "c2", "tier", "tconst"], kind="mergesort")
    c3_sorted = df.groupby(["c0", "c1", "c2"], sort=False).cumcount().to_numpy(dtype=np.int32)

    c3_aligned = np.empty(n, dtype=np.int32)
    c3_aligned[df["orig_idx"].to_numpy()] = c3_sorted
    return c3_aligned
