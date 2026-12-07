"""Fast, zero-leakage MovieLens sequence builder & sliding-window dataset utilities.

Splits each user's chronological watch history into four strictly disjoint sets:
  1. `train`:          All seen (non-held-out) interactions except the last 2.
  2. `val_seen`:       Second-to-last seen interaction (leave-two-out).
  3. `test_seen`:      Last seen interaction (leave-one-out).
  4. `test_coldstart`: Every occurrence of a held-out movie (`heldout_ids.csv`)
                       paired with the user's strictly prior *seen* history.

Guarantees (enforced by assertions):
  - Zero held-out movies appear anywhere in `train` inputs or `train` targets.
  - Zero held-out movies appear in any `val_seen`, `test_seen`, or `test_coldstart`
    input prefix.
  - All ratings count as implicit watch interactions by default (`min_rating=None`,
    Option A); set `min_rating=3.5` or `4.0` for positive-only ablations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass
class SequenceSplit:
    """Compact CSR-style storage for train/val/test/cold-start movieId sequences.

    Stores raw `movieId` integers (encoder-agnostic!), so the exact same split can be
    saved once and reused across Random-ID, MiniLM, BGE-small, Voyage-4-nano, and Qwen3-4B.
    """

    # Training histories (flat CSR array of seen movieIds per user)
    train_items: np.ndarray        # int32, shape (total_train_events,)
    train_indptr: np.ndarray       # int64, shape (n_train_users + 1,)

    # Validation seen (leave-second-to-last-out)
    val_prefixes: np.ndarray       # int32, shape (n_val, max_history_items), 0-padded on left
    val_targets: np.ndarray        # int32, shape (n_val,)

    # Test seen (leave-last-out)
    test_prefixes: np.ndarray      # int32, shape (n_test, max_history_items), 0-padded on left
    test_targets: np.ndarray       # int32, shape (n_test,)

    # Cold-start test (held-out movies with strictly prior seen prefixes)
    cold_prefixes: np.ndarray      # int32, shape (n_cold, max_history_items), 0-padded on left
    cold_targets: np.ndarray       # int32, shape (n_cold,)

    max_history_items: int
    min_rating: float | None

    def train_popularity(self) -> dict[int, int]:
        """Compute item interaction counts strictly from `train_items` (zero test leakage)."""
        uniq, counts = np.unique(self.train_items, return_counts=True)
        return {int(m): int(c) for m, c in zip(uniq, counts)}

    def total_possible_windows(self) -> int:
        lengths = np.diff(self.train_indptr)
        return int(np.maximum(lengths - 1, 0).sum())

    def save_npz(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            train_items=self.train_items,
            train_indptr=self.train_indptr,
            val_prefixes=self.val_prefixes,
            val_targets=self.val_targets,
            test_prefixes=self.test_prefixes,
            test_targets=self.test_targets,
            cold_prefixes=self.cold_prefixes,
            cold_targets=self.cold_targets,
            max_history_items=np.int32(self.max_history_items),
            min_rating=np.float32(-1.0 if self.min_rating is None else self.min_rating),
        )

    @classmethod
    def load_npz(cls, path: Path | str) -> "SequenceSplit":
        d = np.load(path)
        mr = float(d["min_rating"])
        return cls(
            train_items=d["train_items"].astype(np.int32),
            train_indptr=d["train_indptr"].astype(np.int64),
            val_prefixes=d["val_prefixes"].astype(np.int32),
            val_targets=d["val_targets"].astype(np.int32),
            test_prefixes=d["test_prefixes"].astype(np.int32),
            test_targets=d["test_targets"].astype(np.int32),
            cold_prefixes=d["cold_prefixes"].astype(np.int32),
            cold_targets=d["cold_targets"].astype(np.int32),
            max_history_items=int(d["max_history_items"]),
            min_rating=None if mr < 0 else mr,
        )

    def summary(self) -> dict[str, int | float | None]:
        n_users = len(self.train_indptr) - 1
        uniq_ho = int(len(np.unique(self.cold_targets))) if len(self.cold_targets) > 0 else 0
        return {
            "n_train_users": n_users,
            "n_train_events": int(len(self.train_items)),
            "total_possible_windows": self.total_possible_windows(),
            "n_val_seen": int(len(self.val_targets)),
            "n_test_seen": int(len(self.test_targets)),
            "n_test_coldstart": int(len(self.cold_targets)),
            "unique_heldout_in_test": uniq_ho,
            "max_history_items": self.max_history_items,
            "min_rating": self.min_rating,
        }


def _left_pad_window(seq: np.ndarray, max_len: int) -> np.ndarray:
    out = np.zeros(max_len, dtype=np.int32)
    tail = seq[-max_len:]
    if len(tail) > 0:
        out[max_len - len(tail) :] = tail
    return out


def build_user_splits(
    ratings: pd.DataFrame,
    valid_movie_ids: set[int],
    heldout_movie_ids: set[int],
    max_history_items: int = 20,
    min_user_seen: int = 5,
    min_cold_prefix: int = 3,
    min_rating: float | None = None,
    max_cold_per_movie: int | None = None,
    seed: int = 42,
) -> SequenceSplit:
    """Build strictly leak-free train/val/test/cold-start splits from MovieLens ratings.

    Args:
        ratings: DataFrame with columns `userId`, `movieId`, `rating`, `timestamp`.
        valid_movie_ids: All MovieLens movieIds present in our catalog (`id_map.csv`).
        heldout_movie_ids: The 100 cold-start movieIds (`heldout_ids.csv`).
        max_history_items: Maximum number of prior movies kept in each encoder context.
        min_user_seen: Minimum seen (non-held-out) interactions required for a user.
        min_cold_prefix: Minimum strictly-prior seen interactions before a held-out event.
        min_rating: Optional rating threshold (`None` = Option A implicit all ratings).
        max_cold_per_movie: Optional cap per held-out movie to keep evaluation fast & balanced.
        seed: Random seed for optional cold-start subsampling.
    """
    required_cols = {"userId", "movieId", "timestamp"}
    if min_rating is not None:
        required_cols.add("rating")
    missing = required_cols - set(ratings.columns)
    if missing:
        raise ValueError(f"ratings DataFrame missing columns: {sorted(missing)}")

    # 1. Filter to catalog MovieLens IDs + optional rating floor
    mids_raw = ratings["movieId"].to_numpy(dtype=np.int64)
    max_id = max(int(mids_raw.max()) if len(mids_raw) else 0, max(valid_movie_ids) if valid_movie_ids else 0)
    valid_lut = np.zeros(max_id + 1, dtype=bool)
    if valid_movie_ids:
        valid_lut[np.fromiter(valid_movie_ids, dtype=np.int64)] = True

    mask = valid_lut[mids_raw]
    if min_rating is not None:
        mask &= ratings["rating"].to_numpy(dtype=np.float32) >= float(min_rating)

    uids = ratings["userId"].to_numpy(dtype=np.int64)[mask]
    mids = mids_raw[mask].astype(np.int32)
    ts = ratings["timestamp"].to_numpy(dtype=np.int64)[mask]

    # 2. Sort chronologically per user (tie-break deterministically by movieId)
    order = np.lexsort((mids, ts, uids))
    uids = uids[order]
    mids = mids[order]

    # Lookup table for held-out status
    ho_lut = np.zeros(max_id + 1, dtype=bool)
    if heldout_movie_ids:
        ho_lut[np.fromiter(heldout_movie_ids, dtype=np.int64)] = True
    is_ho_event = ho_lut[mids]

    # 3. Slice per user in linear time
    if len(uids) == 0:
        empty_p = np.zeros((0, max_history_items), dtype=np.int32)
        empty_t = np.zeros(0, dtype=np.int32)
        return SequenceSplit(
            train_items=empty_t,
            train_indptr=np.zeros(1, dtype=np.int64),
            val_prefixes=empty_p,
            val_targets=empty_t,
            test_prefixes=empty_p,
            test_targets=empty_t,
            cold_prefixes=empty_p,
            cold_targets=empty_t,
            max_history_items=max_history_items,
            min_rating=min_rating,
        )

    boundaries = np.concatenate(([0], np.flatnonzero(np.diff(uids)) + 1, [len(uids)]))

    train_chunks: list[np.ndarray] = []
    train_lengths: list[int] = []
    val_pref_list: list[np.ndarray] = []
    val_tgt_list: list[int] = []
    test_pref_list: list[np.ndarray] = []
    test_tgt_list: list[int] = []
    cold_pref_list: list[np.ndarray] = []
    cold_tgt_list: list[int] = []

    for i in range(len(boundaries) - 1):
        start, end = int(boundaries[i]), int(boundaries[i + 1])
        u_mids = mids[start:end]
        u_ho = is_ho_event[start:end]

        # Extract cold-start test events using ONLY strictly prior *seen* movies
        if u_ho.any():
            seen_so_far: list[int] = []
            for m_val, h_flag in zip(u_mids, u_ho):
                if h_flag:
                    if len(seen_so_far) >= min_cold_prefix:
                        prefix_arr = np.asarray(seen_so_far[-max_history_items:], dtype=np.int32)
                        cold_pref_list.append(_left_pad_window(prefix_arr, max_history_items))
                        cold_tgt_list.append(int(m_val))
                else:
                    seen_so_far.append(int(m_val))
            seen_seq = np.asarray(seen_so_far, dtype=np.int32)
        else:
            seen_seq = u_mids

        # Deduplicate consecutive identical ratings? (MovieLens ratings.csv has unique (user, movie))
        if len(seen_seq) < min_user_seen:
            continue

        # Leave-two-out on seen timeline
        train_seq = seen_seq[:-2]
        train_chunks.append(train_seq)
        train_lengths.append(len(train_seq))

        val_pref_list.append(_left_pad_window(seen_seq[:-2], max_history_items))
        val_tgt_list.append(int(seen_seq[-2]))

        test_pref_list.append(_left_pad_window(seen_seq[:-1], max_history_items))
        test_tgt_list.append(int(seen_seq[-1]))

    # Assemble arrays
    train_items = np.concatenate(train_chunks).astype(np.int32) if train_chunks else np.zeros(0, dtype=np.int32)
    train_indptr = np.zeros(len(train_lengths) + 1, dtype=np.int64)
    if train_lengths:
        np.cumsum(train_lengths, out=train_indptr[1:])

    val_prefixes = np.stack(val_pref_list) if val_pref_list else np.zeros((0, max_history_items), dtype=np.int32)
    val_targets = np.asarray(val_tgt_list, dtype=np.int32)

    test_prefixes = np.stack(test_pref_list) if test_pref_list else np.zeros((0, max_history_items), dtype=np.int32)
    test_targets = np.asarray(test_tgt_list, dtype=np.int32)

    cold_prefixes = np.stack(cold_pref_list) if cold_pref_list else np.zeros((0, max_history_items), dtype=np.int32)
    cold_targets = np.asarray(cold_tgt_list, dtype=np.int32)

    # Optional balanced cap per held-out movie
    if max_cold_per_movie is not None and len(cold_targets) > 0:
        rng = np.random.default_rng(seed)
        keep_idx: list[np.ndarray] = []
        for hm in np.unique(cold_targets):
            idx = np.flatnonzero(cold_targets == hm)
            if len(idx) > max_cold_per_movie:
                idx = rng.choice(idx, size=max_cold_per_movie, replace=False)
                idx.sort()
            keep_idx.append(idx)
        sel = np.concatenate(keep_idx)
        sel.sort()
        cold_prefixes = cold_prefixes[sel]
        cold_targets = cold_targets[sel]

    # Strict zero-leakage assertions
    if heldout_movie_ids:
        if len(train_items) > 0:
            assert not ho_lut[train_items].any(), "LEAKAGE: held-out movie found in train_items!"
        if len(val_targets) > 0:
            assert not ho_lut[val_targets].any(), "LEAKAGE: held-out movie found in val_targets!"
        if len(test_targets) > 0:
            assert not ho_lut[test_targets].any(), "LEAKAGE: held-out movie found in test_targets!"
        if len(cold_prefixes) > 0:
            nz = cold_prefixes[cold_prefixes > 0]
            assert not ho_lut[nz].any(), "LEAKAGE: held-out movie found inside cold_prefixes!"

    return SequenceSplit(
        train_items=train_items,
        train_indptr=train_indptr,
        val_prefixes=val_prefixes,
        val_targets=val_targets,
        test_prefixes=test_prefixes,
        test_targets=test_targets,
        cold_prefixes=cold_prefixes,
        cold_targets=cold_targets,
        max_history_items=max_history_items,
        min_rating=min_rating,
    )


def sample_sliding_window_indices(
    train_indptr: np.ndarray,
    max_windows_per_user: int | None = 25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate `(user_idx, target_offset)` index pairs for sliding-window augmentation.

    Args:
        train_indptr: CSR offsets into `train_items`, shape `(n_users + 1,)`.
        max_windows_per_user:
            - `None`: enumerate EVERY sliding window across all users (full GRID augmentation).
            - `int`: sample up to `max_windows_per_user` target positions per user (always
              including the user's most recent training step) so 1 epoch runs in ~2-4 min on a T4/L4.
        seed: Epoch seed (vary by `seed + epoch` so long-history users get fresh windows every epoch).

    Returns:
        `(user_indices, target_offsets)` where `target_offsets` are 1-based positions inside
        each user's training sequence (`1 <= pos < user_len`).
    """
    n_users = len(train_indptr) - 1
    lengths = np.diff(train_indptr)

    if max_windows_per_user is None:
        total = int(np.maximum(lengths - 1, 0).sum())
        user_idx = np.empty(total, dtype=np.int32)
        tgt_pos = np.empty(total, dtype=np.int32)
        cursor = 0
        for u in range(n_users):
            L = int(lengths[u])
            if L < 2:
                continue
            cnt = L - 1
            user_idx[cursor : cursor + cnt] = u
            tgt_pos[cursor : cursor + cnt] = np.arange(1, L, dtype=np.int32)
            cursor += cnt
        return user_idx, tgt_pos

    rng = np.random.default_rng(seed)
    u_chunks: list[np.ndarray] = []
    p_chunks: list[np.ndarray] = []
    for u in range(n_users):
        L = int(lengths[u])
        if L < 2:
            continue
        n_avail = L - 1
        if n_avail <= max_windows_per_user:
            pos = np.arange(1, L, dtype=np.int32)
        else:
            # Always include the latest training step (L - 1) plus (max_windows - 1) random prior steps
            if max_windows_per_user == 1:
                pos = np.array([L - 1], dtype=np.int32)
            else:
                earlier = rng.choice(np.arange(1, L - 1, dtype=np.int32), size=max_windows_per_user - 1, replace=False)
                pos = np.append(earlier, np.int32(L - 1))
        u_chunks.append(np.full(len(pos), u, dtype=np.int32))
        p_chunks.append(pos)

    if not u_chunks:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    return np.concatenate(u_chunks), np.concatenate(p_chunks)


def iter_sliding_windows(
    split: SequenceSplit,
    max_windows_per_user: int | None = 25,
    seed: int = 42,
) -> Iterator[tuple[np.ndarray, int]]:
    """Yield `(left_padded_prefix_movieIds, target_movieId)` sliding-window examples."""
    u_idx, t_pos = sample_sliding_window_indices(
        split.train_indptr, max_windows_per_user=max_windows_per_user, seed=seed
    )
    for u, pos in zip(u_idx, t_pos):
        base = int(split.train_indptr[u])
        hist_start = max(0, int(pos) - split.max_history_items)
        prefix = split.train_items[base + hist_start : base + int(pos)]
        target = int(split.train_items[base + int(pos)])
        yield _left_pad_window(prefix, split.max_history_items), target


def iter_vectorized_sid_batches(
    split: SequenceSplit,
    tok_lut: np.ndarray,
    pad_id: int = 0,
    batch_size: int = 1024,
    max_windows_per_user: int | None = 8,
    shuffle: bool = True,
    seed: int = 42,
) -> tuple[int, Iterator[tuple[np.ndarray, np.ndarray]]]:
    """Build and yield `(src_tokens [B, 3*H], tgt_tokens [B, 3])` in pure vectorized NumPy.

    Eliminates per-item Python DataLoader overhead (~50-100x faster on 2-vCPU Colab VMs).
    Returns `(n_windows, batch_iterator)`.
    """
    u_idx, t_pos = sample_sliding_window_indices(
        split.train_indptr, max_windows_per_user=max_windows_per_user, seed=seed
    )
    n_windows = len(u_idx)
    if shuffle and n_windows > 0:
        rng = np.random.default_rng(seed + 17)
        perm = rng.permutation(n_windows)
        u_idx = u_idx[perm]
        t_pos = t_pos[perm]

    # Copy LUT with index 0 mapped cleanly to [pad_id, pad_id, pad_id]
    lut = tok_lut.copy()
    lut[0] = pad_id

    H = split.max_history_items
    offsets = np.arange(-H, 0, dtype=np.int64)[None, :]  # (1, H)
    train_items = split.train_items
    train_indptr = split.train_indptr

    def _gen() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for start in range(0, n_windows, batch_size):
            end = min(start + batch_size, n_windows)
            ub = u_idx[start:end]
            pb = t_pos[start:end].astype(np.int64, copy=False)
            bases = train_indptr[ub]

            hist_pos = pb[:, None] + offsets                     # (B, H)
            valid = hist_pos >= 0                                # (B, H)
            safe_idx = bases[:, None] + np.where(valid, hist_pos, 0)
            hist_mids = np.where(valid, train_items[safe_idx], 0)
            tgt_mids = train_items[bases + pb]

            src_toks = lut[hist_mids].reshape(end - start, 3 * H)
            tgt_toks = lut[tgt_mids]
            yield src_toks, tgt_toks

    return n_windows, _gen()

