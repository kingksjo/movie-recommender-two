"""Offset 3-token Semantic ID vocabulary, lookup tables, and beam resolvers.

Design decisions (locked in docs/phase4-grid-plan.md):
  - Predict 3 tokens <c0, c1, c2> only (no c3 in decoder) to avoid the
    cold-start c3 trap. Collisions (~2-4% of MovieLens) are resolved at
    lookup time.
  - Offset vocabulary keeps c0, c1, c2 embedding tables strictly disjoint:
      PAD = 0, BOS = 1, EOS = 2
      c0  in [3 .. 258]
      c1  in [259 .. 514]
      c2  in [515 .. 770]
      vocab_size = 771 (for k_clusters = 256)
  - Supports both Exact 3-token lookup (primary) and Level-2 (c0, c1) prefix
    expansion ablations (unfiltered street expansion & Day-1 cold-start boost).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SIDVocab:
    """Disjoint offset token vocabulary for 3-level Semantic IDs."""

    k_clusters: int = 256
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

    @property
    def offset_c0(self) -> int:
        return 3

    @property
    def offset_c1(self) -> int:
        return 3 + self.k_clusters

    @property
    def offset_c2(self) -> int:
        return 3 + 2 * self.k_clusters

    @property
    def vocab_size(self) -> int:
        return 3 + 3 * self.k_clusters

    def valid_range(self, level: int) -> tuple[int, int]:
        """Return half-open [low, high) valid token ID range for decoder step `level`."""
        if level == 0:
            return (self.offset_c0, self.offset_c1)
        if level == 1:
            return (self.offset_c1, self.offset_c2)
        if level == 2:
            return (self.offset_c2, self.vocab_size)
        raise ValueError(f"Invalid SID level {level}; expected 0, 1, or 2")

    def encode_triplet(self, c0: int, c1: int, c2: int) -> tuple[int, int, int]:
        return (int(c0) + self.offset_c0, int(c1) + self.offset_c1, int(c2) + self.offset_c2)

    def decode_triplet(self, t0: int, t1: int, t2: int) -> tuple[int, int, int]:
        c0 = int(t0) - self.offset_c0
        c1 = int(t1) - self.offset_c1
        c2 = int(t2) - self.offset_c2
        if not (0 <= c0 < self.k_clusters and 0 <= c1 < self.k_clusters and 0 <= c2 < self.k_clusters):
            raise ValueError(f"Decoded out-of-range SID ({c0}, {c1}, {c2}) from tokens ({t0}, {t1}, {t2})")
        return (c0, c1, c2)

    def encode_array(self, codes_nx3: np.ndarray) -> np.ndarray:
        """Vectorized offset encoding of shape (N, 3) raw codes -> (N, 3) int32 token IDs."""
        arr = np.asarray(codes_nx3, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Expected (N, 3) array, got {arr.shape}")
        offsets = np.array([self.offset_c0, self.offset_c1, self.offset_c2], dtype=np.int32)
        return arr + offsets


class SIDTable:
    """Bidirectional movieId <-> <c0, c1, c2> table with deterministic lookup resolvers."""

    def __init__(
        self,
        df: pd.DataFrame,
        vocab: SIDVocab = SIDVocab(),
        popularity: Mapping[int, int] | None = None,
        name: str = "unknown",
    ) -> None:
        required = {"movieId", "c0", "c1", "c2", "is_heldout"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"SID table missing required columns: {sorted(missing)}")

        work = df.copy()
        if "in_movielens" in work.columns:
            work = work[work["in_movielens"].astype(bool)].copy()
        work = work[work["movieId"].notna()].copy()
        work["movieId"] = work["movieId"].astype(np.int64)
        work["c0"] = work["c0"].astype(np.int32)
        work["c1"] = work["c1"].astype(np.int32)
        work["c2"] = work["c2"].astype(np.int32)
        work["is_heldout"] = work["is_heldout"].astype(bool)
        if "c3" not in work.columns:
            work["c3"] = 0
        work["c3"] = work["c3"].astype(np.int32)

        if not work["movieId"].is_unique:
            raise ValueError("Duplicate movieId rows found in SID table")
        if (work["movieId"] <= 0).any():
            raise ValueError("movieId must be strictly positive (0 is reserved for PAD)")

        self.name = name
        self.vocab = vocab
        self.df = work.reset_index(drop=True)
        self.movie_ids: set[int] = set(int(m) for m in self.df["movieId"].tolist())
        self.heldout_ids: set[int] = set(
            int(m) for m in self.df.loc[self.df["is_heldout"], "movieId"].tolist()
        )
        self.seen_ids: set[int] = self.movie_ids - self.heldout_ids

        # Compact integer lookup array indexed by movieId when max_movie_id is small (~300k)
        self.max_movie_id = int(self.df["movieId"].max()) if len(self.df) > 0 else 0
        self._tok_lut = np.full((self.max_movie_id + 1, 3), -1, dtype=np.int32)

        self.movie_to_sid: dict[int, tuple[int, int, int]] = {}
        self.movie_to_tokens: dict[int, tuple[int, int, int]] = {}

        # Bucket sorting key: higher training popularity first (if given), then c3, then movieId.
        # Held-out movies always have 0 training popularity, so seen movies win collisions naturally
        # without ever leaking test counts.
        pop_map = popularity or {}

        raw_sid_buckets: dict[tuple[int, int, int], list[tuple[int, int, int]]] = defaultdict(list)
        raw_p2_buckets: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        raw_p2_cold: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)

        for row in self.df.itertuples(index=False):
            mid = int(row.movieId)
            sid = (int(row.c0), int(row.c1), int(row.c2))
            tok = vocab.encode_triplet(*sid)
            self.movie_to_sid[mid] = sid
            self.movie_to_tokens[mid] = tok
            self._tok_lut[mid] = tok

            # Sort key: (-train_pop, is_heldout, c3, movieId) -> deterministic tie-break
            sort_key = (-int(pop_map.get(mid, 0)), int(row.c3), mid)
            raw_sid_buckets[sid].append((sort_key[0], sort_key[1], mid))
            raw_p2_buckets[(sid[0], sid[1])].append((sort_key[0], sort_key[1], mid))
            if bool(row.is_heldout):
                raw_p2_cold[(sid[0], sid[1])].append((0, sort_key[1], mid))

        self.sid_to_movies: dict[tuple[int, int, int], list[int]] = {
            k: [m for _, _, m in sorted(v)] for k, v in raw_sid_buckets.items()
        }
        self.prefix2_to_movies: dict[tuple[int, int], list[int]] = {
            k: [m for _, _, m in sorted(v)] for k, v in raw_p2_buckets.items()
        }
        self.prefix2_to_coldstart: dict[tuple[int, int], list[int]] = {
            k: [m for _, _, m in sorted(v)] for k, v in raw_p2_cold.items()
        }

    @classmethod
    def from_csv(
        cls,
        path: Path | str,
        vocab: SIDVocab = SIDVocab(),
        popularity: Mapping[int, int] | None = None,
        name: str | None = None,
    ) -> "SIDTable":
        p = Path(path)
        df = pd.read_csv(p)
        return cls(df=df, vocab=vocab, popularity=popularity, name=name or p.stem)

    @classmethod
    def make_random_baseline(
        cls,
        id_map_path: Path | str,
        heldout_path: Path | str,
        vocab: SIDVocab = SIDVocab(),
        popularity: Mapping[int, int] | None = None,
        seed: int = 42,
    ) -> "SIDTable":
        """Create a deterministic Random-ID baseline (<r0, r1, r2>) over the exact MovieLens catalog.

        Guarantees identical movieId set, identical held-out split, and identical 3-token
        offset vocabulary so Random-ID runs through the exact same Phase 4 code path.
        """
        id_map = pd.read_csv(id_map_path, usecols=["tconst", "movieId"]).sort_values("movieId").reset_index(drop=True)
        ho = pd.read_csv(heldout_path)
        ho_mids = set(int(m) for m in ho["movieId"].tolist())

        rng = np.random.default_rng(seed)
        codes = rng.integers(0, vocab.k_clusters, size=(len(id_map), 3), dtype=np.int32)
        id_map["in_movielens"] = True
        id_map["is_heldout"] = id_map["movieId"].isin(ho_mids)
        id_map["c0"] = codes[:, 0]
        id_map["c1"] = codes[:, 1]
        id_map["c2"] = codes[:, 2]
        id_map["c3"] = 0
        return cls(df=id_map, vocab=vocab, popularity=popularity, name=f"random_baseline_seed{seed}")

    def encode_movie_ids(self, movie_ids: np.ndarray) -> np.ndarray:
        """Vectorized conversion of shape (L,) movieIds -> shape (3*L,) int32 offset tokens."""
        mids = np.asarray(movie_ids, dtype=np.int64)
        if mids.size == 0:
            return np.empty(0, dtype=np.int32)
        toks = self._tok_lut[mids]
        if (toks < 0).any():
            bad = mids[toks[:, 0] < 0][:5].tolist()
            raise KeyError(f"Unknown movieIds not in SIDTable: {bad}")
        return toks.reshape(-1)

    def encode_padded_prefixes(self, prefixes_2d: np.ndarray) -> np.ndarray:
        """Vectorized conversion of 0-padded `(N, L)` movieIds -> `(N, 3*L)` offset SID tokens.

        MovieId `0` maps to `[PAD, PAD, PAD]` (`[0, 0, 0]`).
        """
        arr = np.asarray(prefixes_2d, dtype=np.int64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D (N, L) array, got {arr.shape}")
        N, L = arr.shape
        if N == 0:
            return np.zeros((0, 3 * L), dtype=np.int32)
        is_pad = arr == 0
        safe_ids = np.where(is_pad, 0, arr)
        # Temporarily map index 0 -> [pad_id, pad_id, pad_id] using a view-safe copy on pad mask
        lut = self._tok_lut
        toks = np.empty((N, L, 3), dtype=np.int32)
        nz_mask = ~is_pad
        if nz_mask.any():
            nz_toks = lut[safe_ids[nz_mask]]
            if (nz_toks < 0).any():
                bad = safe_ids[nz_mask][nz_toks[:, 0] < 0][:5].tolist()
                raise KeyError(f"Unknown movieIds in prefixes: {bad}")
            toks[nz_mask] = nz_toks
        toks[is_pad] = self.vocab.pad_id
        return toks.reshape(N, 3 * L)

    def encode_targets(self, target_movie_ids: np.ndarray) -> np.ndarray:
        """Vectorized conversion of shape `(N,)` movieIds -> shape `(N, 3)` offset SID tokens."""
        mids = np.asarray(target_movie_ids, dtype=np.int64)
        if mids.size == 0:
            return np.zeros((0, 3), dtype=np.int32)
        toks = self._tok_lut[mids]
        if (toks < 0).any():
            bad = mids[toks[:, 0] < 0][:5].tolist()
            raise KeyError(f"Unknown movieIds in targets: {bad}")
        return toks.copy()

    def resolve_exact(
        self,
        beams: Sequence[tuple[int, int, int]],
        top_k: int = 20,
        exclude: set[int] | None = None,
    ) -> list[int]:
        """Map ranked raw (c0, c1, c2) beam predictions -> Top-K movieIds (exact 3-token match)."""
        out: list[int] = []
        seen_out: set[int] = set(exclude) if exclude else set()
        for sid in beams:
            for mid in self.sid_to_movies.get(sid, ()):
                if mid not in seen_out:
                    seen_out.add(mid)
                    out.append(mid)
                    if len(out) >= top_k:
                        return out
        return out

    def resolve_prefix2(
        self,
        beams: Sequence[tuple[int, int, int]],
        top_k: int = 20,
        exclude: set[int] | None = None,
        coldstart_only: bool = False,
    ) -> list[int]:
        """Map ranked raw (c0, c1, c2) beams -> Top-K movieIds with Level-2 (c0, c1) expansion.

        Args:
            coldstart_only:
              - False (unfiltered street expansion): emit exact (c0, c1, c2) matches, then
                all remaining MovieLens movies on the same (c0, c1) street.
              - True (Day-1 cold-start street boost): emit exact (c0, c1, c2) matches,
                immediately followed by any 0-rating Day-1 cold-start items on (c0, c1).
        """
        out: list[int] = []
        seen_out: set[int] = set(exclude) if exclude else set()
        expanded_streets: set[tuple[int, int]] = set()
        street_map = self.prefix2_to_coldstart if coldstart_only else self.prefix2_to_movies

        for sid in beams:
            # 1. Exact 3-token bucket first
            for mid in self.sid_to_movies.get(sid, ()):
                if mid not in seen_out:
                    seen_out.add(mid)
                    out.append(mid)
                    if len(out) >= top_k:
                        return out

            # 2. Level-2 (c0, c1) street expansion (once per street)
            street = (sid[0], sid[1])
            if street not in expanded_streets:
                expanded_streets.add(street)
                for mid in street_map.get(street, ()):
                    if mid not in seen_out:
                        seen_out.add(mid)
                        out.append(mid)
                        if len(out) >= top_k:
                            return out
        return out

    def summary(self) -> dict[str, float | int | str]:
        """Return compact diagnostic summary for sanity checks before Phase 4 training."""
        p2_sizes = [len(v) for v in self.prefix2_to_movies.values()]
        ho_p2_hits = sum(
            1
            for m in self.heldout_ids
            if len(self.prefix2_to_movies[(self.movie_to_sid[m][0], self.movie_to_sid[m][1])]) > 1
        )
        return {
            "name": self.name,
            "n_movies": len(self.movie_ids),
            "n_seen": len(self.seen_ids),
            "n_heldout": len(self.heldout_ids),
            "unique_3tok": len(self.sid_to_movies),
            "unique_p2_streets": len(self.prefix2_to_movies),
            "p2_mean_movies": round(float(np.mean(p2_sizes)), 2) if p2_sizes else 0.0,
            "p2_median_movies": round(float(np.median(p2_sizes)), 1) if p2_sizes else 0.0,
            "heldout_sharing_p2_street": ho_p2_hits,
        }
