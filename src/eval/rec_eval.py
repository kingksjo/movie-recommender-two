"""Retrieval & Cold-Start Evaluation Metrics for Phase 4 (GRID) and Phase 5 (Mini-GenRec).

Metrics (for single next-item ground truth per evaluation event):
  - Recall@K (= HitRate@K for 1 ground-truth target)
  - NDCG@K   (= 1 / log2(rank + 2) if target is at 0-based `rank < K`, else 0)
  - MRR@K    (= 1 / (rank + 1) if target is at 0-based `rank < K`, else 0)

Also provides:
  - `evaluate_beam_predictions`: scores raw `(N, beam_width, 3)` beam outputs under:
      1. `exact`             : Primary exact `<c0, c1, c2>` lookup
      2. `prefix2_all`       : Level-2 `(c0, c1)` unfiltered street expansion
      3. `prefix2_coldstart` : Level-2 `(c0, c1)` Day-1 cold-start street boost
    plus token-level hit rates (`c0_hit@10`, `c0c1_hit@10`, `exact_sid_hit@10`)
    and optional Macro-averaged metrics across unique target movies (critical for
    the 100-movie cold-start test set so blockbusters don't drown out rarer titles).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np
import pandas as pd

from src.grid.vocab import SIDTable


def score_ranked_lists(
    ranked_lists: Sequence[Sequence[int]],
    targets: Sequence[int] | np.ndarray,
    ks: Sequence[int] = (5, 10, 20),
    compute_macro: bool = False,
) -> dict[str, float]:
    """Compute micro (and optional macro-by-target) Recall@K, NDCG@K, and MRR@max_k."""
    n = len(targets)
    if len(ranked_lists) != n:
        raise ValueError(f"Length mismatch: {len(ranked_lists)} ranked lists vs {n} targets")
    if n == 0:
        out: dict[str, float] = {"n_events": 0}
        for k in ks:
            out[f"recall@{k}"] = 0.0
            out[f"ndcg@{k}"] = 0.0
        out[f"mrr@{max(ks)}"] = 0.0
        return out

    ks_sorted = sorted(set(int(k) for k in ks))
    max_k = ks_sorted[-1]

    hits = {k: np.zeros(n, dtype=np.float64) for k in ks_sorted}
    ndcgs = {k: np.zeros(n, dtype=np.float64) for k in ks_sorted}
    mrr = np.zeros(n, dtype=np.float64)

    for i, (recs, tgt) in enumerate(zip(ranked_lists, targets)):
        tgt_int = int(tgt)
        # Find first occurrence within top max_k
        rank = -1
        limit = min(len(recs), max_k)
        for r in range(limit):
            if int(recs[r]) == tgt_int:
                rank = r
                break
        if rank >= 0:
            mrr[i] = 1.0 / (rank + 1.0)
            dcg = 1.0 / np.log2(rank + 2.0)
            for k in ks_sorted:
                if rank < k:
                    hits[k][i] = 1.0
                    ndcgs[k][i] = dcg

    metrics: dict[str, float] = {"n_events": float(n)}
    for k in ks_sorted:
        metrics[f"recall@{k}"] = float(hits[k].mean())
        metrics[f"ndcg@{k}"] = float(ndcgs[k].mean())
    metrics[f"mrr@{max_k}"] = float(mrr.mean())

    if compute_macro:
        by_target: dict[int, list[int]] = defaultdict(list)
        for i, t in enumerate(targets):
            by_target[int(t)].append(i)
        metrics["n_unique_targets"] = float(len(by_target))
        for k in ks_sorted:
            metrics[f"macro_recall@{k}"] = float(np.mean([hits[k][idxs].mean() for idxs in by_target.values()]))
            metrics[f"macro_ndcg@{k}"] = float(np.mean([ndcgs[k][idxs].mean() for idxs in by_target.values()]))
        metrics[f"macro_mrr@{max_k}"] = float(np.mean([mrr[idxs].mean() for idxs in by_target.values()]))

    return metrics


def evaluate_beam_predictions(
    beam_codes: np.ndarray,
    targets: np.ndarray,
    sid_table: SIDTable,
    history_prefixes: np.ndarray | None = None,
    ks: Sequence[int] = (5, 10, 20),
    exclude_history: bool = True,
    eval_prefix2: bool = True,
    compute_macro: bool = False,
) -> dict[str, dict[str, float]]:
    """Evaluate raw `(N, beam_width, 3)` beam predictions under exact & Level-2 lookup modes.

    Args:
        beam_codes: `(N, B, 3)` int array of raw `(c0, c1, c2)` predicted codes per event.
        targets: `(N,)` int array of ground-truth target `movieId`s.
        sid_table: `SIDTable` mapping `<c0, c1, c2>` <-> `movieId`.
        history_prefixes: Optional `(N, L)` 0-padded prior `movieId`s to filter out of recommendations.
        ks: Cutoff ranks to score (e.g. `(5, 10, 20)`).
        exclude_history: If True and `history_prefixes` is provided, never recommend already-watched movies.
        eval_prefix2: If True, also compute `prefix2_all` and `prefix2_coldstart` ablations (Option A).
        compute_macro: If True, also compute macro averages over unique target movies.

    Returns:
        Dictionary keyed by mode: `"exact"`, `"prefix2_all"`, `"prefix2_coldstart"`, and `"sid_diagnostics"`.
    """
    beam_arr = np.asarray(beam_codes, dtype=np.int32)
    tgt_arr = np.asarray(targets, dtype=np.int64)
    n = len(tgt_arr)
    if beam_arr.shape[0] != n or beam_arr.ndim != 3 or beam_arr.shape[2] != 3:
        raise ValueError(f"Expected beam_codes shape ({n}, B, 3), got {beam_arr.shape}")

    max_k = max(ks)
    exact_lists: list[list[int]] = []
    p2_all_lists: list[list[int]] = []
    p2_cold_lists: list[list[int]] = []

    # Token-level diagnostics: did the top-10/top-beam predictions even land in the right c0 / (c0, c1) / exact SID?
    c0_hit_top10 = 0
    c0c1_hit_top10 = 0
    c0c1_hit_all = 0
    exact_sid_hit_all = 0
    valid_beam_fracs: list[float] = []

    for i in range(n):
        beams_i = [tuple(int(x) for x in row) for row in beam_arr[i]]
        excl: set[int] | None = None
        if exclude_history and history_prefixes is not None:
            excl = {int(m) for m in history_prefixes[i] if int(m) > 0}

        exact_lists.append(sid_table.resolve_exact(beams_i, top_k=max_k, exclude=excl))
        if eval_prefix2:
            p2_all_lists.append(sid_table.resolve_prefix2(beams_i, top_k=max_k, exclude=excl, coldstart_only=False))
            p2_cold_lists.append(sid_table.resolve_prefix2(beams_i, top_k=max_k, exclude=excl, coldstart_only=True))

        # SID-level diagnostics
        tgt_sid = sid_table.movie_to_sid[int(tgt_arr[i])]
        top10 = beams_i[:10]
        if any(b[0] == tgt_sid[0] for b in top10):
            c0_hit_top10 += 1
        if any(b[0] == tgt_sid[0] and b[1] == tgt_sid[1] for b in top10):
            c0c1_hit_top10 += 1
        if any(b[0] == tgt_sid[0] and b[1] == tgt_sid[1] for b in beams_i):
            c0c1_hit_all += 1
        if tgt_sid in beams_i:
            exact_sid_hit_all += 1

        n_valid = sum(1 for b in beams_i if b in sid_table.sid_to_movies)
        valid_beam_fracs.append(n_valid / max(len(beams_i), 1))

    results: dict[str, dict[str, float]] = {
        "exact": score_ranked_lists(exact_lists, tgt_arr, ks=ks, compute_macro=compute_macro),
        "sid_diagnostics": {
            "c0_hit@10_beam": c0_hit_top10 / max(n, 1),
            "c0c1_hit@10_beam": c0c1_hit_top10 / max(n, 1),
            "c0c1_hit@all_beam": c0c1_hit_all / max(n, 1),
            "exact_sid_hit@all_beam": exact_sid_hit_all / max(n, 1),
            "valid_catalog_beam_rate": float(np.mean(valid_beam_fracs)) if valid_beam_fracs else 0.0,
        },
    }
    if eval_prefix2:
        results["prefix2_all"] = score_ranked_lists(p2_all_lists, tgt_arr, ks=ks, compute_macro=compute_macro)
        results["prefix2_coldstart"] = score_ranked_lists(p2_cold_lists, tgt_arr, ks=ks, compute_macro=compute_macro)
    return results


def per_movie_coldstart_breakdown(
    beam_codes: np.ndarray,
    targets: np.ndarray,
    sid_table: SIDTable,
    history_prefixes: np.ndarray | None = None,
    k: int = 10,
    mode: str = "exact",
    titles: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Return per-movie Recall@K table across the held-out cold-start movies for error analysis."""
    beam_arr = np.asarray(beam_codes, dtype=np.int32)
    tgt_arr = np.asarray(targets, dtype=np.int64)
    hits_by_m: dict[int, list[int]] = defaultdict(list)
    street_hits_by_m: dict[int, list[int]] = defaultdict(list)

    for i in range(len(tgt_arr)):
        mid = int(tgt_arr[i])
        beams_i = [tuple(int(x) for x in row) for row in beam_arr[i]]
        excl = {int(m) for m in history_prefixes[i] if int(m) > 0} if history_prefixes is not None else None
        if mode == "exact":
            recs = sid_table.resolve_exact(beams_i, top_k=k, exclude=excl)
        elif mode == "prefix2_all":
            recs = sid_table.resolve_prefix2(beams_i, top_k=k, exclude=excl, coldstart_only=False)
        elif mode == "prefix2_coldstart":
            recs = sid_table.resolve_prefix2(beams_i, top_k=k, exclude=excl, coldstart_only=True)
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        hits_by_m[mid].append(1 if mid in recs else 0)
        tgt_sid = sid_table.movie_to_sid[mid]
        street_hits_by_m[mid].append(1 if any(b[0] == tgt_sid[0] and b[1] == tgt_sid[1] for b in beams_i[:k]) else 0)

    rows = []
    for mid, hs in hits_by_m.items():
        sid = sid_table.movie_to_sid[mid]
        street_size = len(sid_table.prefix2_to_movies[(sid[0], sid[1])])
        rows.append(
            {
                "movieId": mid,
                "title": titles.get(mid, "") if titles else "",
                "sid": f"<{sid[0]},{sid[1]},{sid[2]}>",
                "p2_street_movies": street_size,
                "n_events": len(hs),
                f"recall@{k}": round(float(np.mean(hs)), 4),
                f"c0c1_beam_hit@{k}": round(float(np.mean(street_hits_by_m[mid])), 4),
            }
        )
    return pd.DataFrame(rows).sort_values(f"recall@{k}", ascending=False).reset_index(drop=True)
