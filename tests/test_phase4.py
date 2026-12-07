"""Comprehensive local CPU test suite for Phase 4 GRID modules & evaluation metrics.

Run from repo root:
    python -m unittest tests/test_phase4.py -v
"""

from __future__ import annotations

import ast
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.rec_eval import (
    evaluate_beam_predictions,
    per_movie_coldstart_breakdown,
    score_ranked_lists,
)
from src.grid.sequences import (
    SequenceSplit,
    build_user_splits,
    iter_sliding_windows,
    iter_vectorized_sid_batches,
    sample_sliding_window_indices,
)
from src.grid.vocab import SIDTable, SIDVocab

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSIDVocabAndLookup(unittest.TestCase):
    def test_vocab_disjoint_offsets_roundtrip(self) -> None:
        v = SIDVocab(k_clusters=256)
        self.assertEqual(v.vocab_size, 771)
        self.assertEqual(v.valid_range(0), (3, 259))
        self.assertEqual(v.valid_range(1), (259, 515))
        self.assertEqual(v.valid_range(2), (515, 771))

        t0, t1, t2 = v.encode_triplet(0, 128, 255)
        self.assertEqual((t0, t1, t2), (3, 259 + 128, 515 + 255))
        self.assertEqual(v.decode_triplet(t0, t1, t2), (0, 128, 255))

        with self.assertRaises(ValueError):
            v.decode_triplet(0, 260, 520)  # PAD in c0 slot

    def test_real_option2_sid_table_and_resolvers(self) -> None:
        csv_path = REPO_ROOT / "artifacts" / "sids" / "ml_fit" / "sid_ml_tags0_plot1_voyage-4-nano.csv"
        if not csv_path.exists():
            self.skipTest(f"Local Option 2 SID file not found: {csv_path}")

        tbl = SIDTable.from_csv(csv_path, name="voyage-4-nano")
        s = tbl.summary()
        self.assertEqual(s["n_movies"], 42055)
        self.assertEqual(s["n_seen"], 41955)
        self.assertEqual(s["n_heldout"], 100)
        self.assertEqual(s["heldout_sharing_p2_street"], 77)

        # Padded prefix encoding: 0 -> [0, 0, 0]
        sample_mids = sorted(tbl.seen_ids)[:3]
        pref = np.array([[0, 0, sample_mids[0], sample_mids[1]]], dtype=np.int32)
        enc = tbl.encode_padded_prefixes(pref)
        self.assertEqual(enc.shape, (1, 12))
        self.assertTrue(np.all(enc[0, :6] == 0))
        self.assertEqual(tuple(enc[0, 6:9].tolist()), tbl.movie_to_tokens[sample_mids[0]])
        self.assertEqual(tuple(enc[0, 9:12].tolist()), tbl.movie_to_tokens[sample_mids[1]])

        # Pick a held-out movie that shares a (c0, c1) street with a seen movie but has a unique 3-token SID
        ho_shared = None
        seen_neighbor = None
        for hm in sorted(tbl.heldout_ids):
            hs = tbl.movie_to_sid[hm]
            p2_list = tbl.prefix2_to_movies[(hs[0], hs[1])]
            if len(tbl.sid_to_movies[hs]) == 1 and len(p2_list) > 1:
                for cand in p2_list:
                    if cand != hm and cand not in tbl.heldout_ids:
                        ho_shared = hm
                        seen_neighbor = cand
                        break
            if ho_shared is not None:
                break

        self.assertIsNotNone(ho_shared)
        assert ho_shared is not None and seen_neighbor is not None
        seen_sid = tbl.movie_to_sid[seen_neighbor]

        # Beam predicts the seen neighbor's exact address (not the held-out movie's unseen c2 block)
        beams = [seen_sid]
        recs_exact = tbl.resolve_exact(beams, top_k=10, exclude={seen_neighbor})
        recs_p2_all = tbl.resolve_prefix2(beams, top_k=10, exclude={seen_neighbor}, coldstart_only=False)
        recs_p2_day1 = tbl.resolve_prefix2(beams, top_k=10, exclude={seen_neighbor}, coldstart_only=True)

        self.assertNotIn(ho_shared, recs_exact)
        self.assertIn(ho_shared, recs_p2_all)
        self.assertIn(ho_shared, recs_p2_day1)
        self.assertNotIn(seen_neighbor, recs_p2_all)

    def test_random_baseline_matches_manifests(self) -> None:
        id_map = REPO_ROOT / "data" / "manifests" / "id_map.csv"
        ho = REPO_ROOT / "data" / "manifests" / "heldout_ids.csv"
        t1 = SIDTable.make_random_baseline(id_map, ho, seed=42)
        t2 = SIDTable.make_random_baseline(id_map, ho, seed=42)
        self.assertEqual(len(t1.movie_ids), 42055)
        self.assertEqual(len(t1.heldout_ids), 100)
        self.assertEqual(t1.movie_to_sid, t2.movie_to_sid)


class TestSequenceSplitsAndLeakage(unittest.TestCase):
    def test_zero_leakage_and_chronology(self) -> None:
        # User 1 watches seen [10, 20, 30], then held-out 999, then seen [40, 50, 60]
        # User 2 watches held-out 998 first (too short prefix -> skipped for cold-start), then seen [10, 20, 30, 40, 50]
        rows = [
            # User 1 (shuffled timestamps to verify sorting!)
            (1, 50, 4.0, 600),
            (1, 10, 2.0, 100),  # low rating -> kept under Option A (min_rating=None)
            (1, 999, 5.0, 400),
            (1, 30, 4.5, 300),
            (1, 20, 3.0, 200),
            (1, 60, 5.0, 700),
            (1, 40, 4.0, 500),
            # User 2
            (2, 998, 5.0, 50),
            (2, 10, 4.0, 100),
            (2, 20, 4.0, 200),
            (2, 30, 4.0, 300),
            (2, 40, 4.0, 400),
            (2, 50, 4.0, 500),
            # Out-of-catalog movie 777777 -> must be ignored
            (2, 777777, 5.0, 600),
        ]
        ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
        valid = {10, 20, 30, 40, 50, 60, 998, 999}
        heldout = {998, 999}

        split = build_user_splits(
            ratings=ratings,
            valid_movie_ids=valid,
            heldout_movie_ids=heldout,
            max_history_items=4,
            min_user_seen=5,
            min_cold_prefix=3,
            min_rating=None,
        )

        # User 1 seen = [10, 20, 30, 40, 50, 60] -> train=[10,20,30,40], val=50, test=60
        # User 2 seen = [10, 20, 30, 40, 50]     -> train=[10,20,30], val=40, test=50
        self.assertEqual(split.val_targets.tolist(), [50, 40])
        self.assertEqual(split.test_targets.tolist(), [60, 50])
        self.assertEqual(split.val_prefixes[0].tolist(), [10, 20, 30, 40])
        self.assertEqual(split.test_prefixes[0].tolist(), [20, 30, 40, 50])
        self.assertEqual(split.val_prefixes[1].tolist(), [0, 10, 20, 30])

        # Cold-start: only User 1's 999 had >=3 prior seen items ([0, 10, 20, 30])
        self.assertEqual(split.cold_targets.tolist(), [999])
        self.assertEqual(split.cold_prefixes[0].tolist(), [0, 10, 20, 30])

        # Save/load round-trip
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "split.npz"
            split.save_npz(p)
            loaded = SequenceSplit.load_npz(p)
            self.assertTrue(np.array_equal(split.train_items, loaded.train_items))
            self.assertTrue(np.array_equal(split.cold_prefixes, loaded.cold_prefixes))
            self.assertIsNone(loaded.min_rating)

        # Sliding window sampling always includes latest step
        u_idx, t_pos = sample_sliding_window_indices(split.train_indptr, max_windows_per_user=2, seed=42)
        u0_positions = t_pos[u_idx == 0].tolist()
        self.assertIn(3, u0_positions)  # latest position of len-4 user 0
        self.assertEqual(len(u0_positions), 2)

        # Positive-only filter drops low rating (10 for user 1)
        split_pos = build_user_splits(
            ratings=ratings,
            valid_movie_ids=valid,
            heldout_movie_ids=heldout,
            max_history_items=4,
            min_user_seen=5,
            min_cold_prefix=2,
            min_rating=3.5,
        )
        # User 1 loses movie 10 (2.0) and movie 20 (3.0) -> only 4 seen items left (< min_user_seen=5)
        self.assertEqual(len(split_pos.val_targets), 1)
        self.assertEqual(split_pos.val_targets[0], 40)

    def test_vectorized_sid_batches_match_reference(self) -> None:
        df = pd.DataFrame(
            [
                {"movieId": m, "in_movielens": True, "is_heldout": False, "c0": m % 256, "c1": (m * 3) % 256, "c2": (m * 7) % 256, "c3": 0}
                for m in [10, 20, 30, 40, 50, 60]
            ]
        )
        tbl = SIDTable(df, name="toy")
        ratings = pd.DataFrame(
            [(1, m, 4.0, idx * 100) for idx, m in enumerate([10, 20, 30, 40, 50, 60])],
            columns=["userId", "movieId", "rating", "timestamp"],
        )
        split = build_user_splits(ratings, {10, 20, 30, 40, 50, 60}, set(), max_history_items=3, min_user_seen=5)

        ref_pairs = list(iter_sliding_windows(split, max_windows_per_user=None, seed=42))
        ref_src = tbl.encode_padded_prefixes(np.stack([p for p, _ in ref_pairs]))
        ref_tgt = tbl.encode_targets(np.array([t for _, t in ref_pairs], dtype=np.int32))

        n_win, it = iter_vectorized_sid_batches(
            split, tbl._tok_lut, pad_id=tbl.vocab.pad_id, batch_size=2, max_windows_per_user=None, shuffle=False, seed=42
        )
        batches = list(it)
        vec_src = np.concatenate([s for s, _ in batches], axis=0)
        vec_tgt = np.concatenate([t for _, t in batches], axis=0)

        self.assertEqual(n_win, len(ref_pairs))
        self.assertTrue(np.array_equal(vec_src, ref_src))
        self.assertTrue(np.array_equal(vec_tgt, ref_tgt))


class TestRetrievalMetrics(unittest.TestCase):
    def test_exact_metric_formulas_micro_and_macro(self) -> None:
        # 3 events for movie 100 (hit at rank 0, hit at rank 3, miss)
        # 1 event for movie 200 (hit at rank 1)
        ranked = [
            [100, 1, 2, 3, 4],     # hit@1 (rank 0)
            [1, 2, 3, 100, 4],     # hit@5 (rank 3)
            [1, 2, 3, 4, 5],       # miss
            [9, 200, 8, 7, 6],     # hit@5 (rank 1)
        ]
        targets = [100, 100, 100, 200]
        m = score_ranked_lists(ranked, targets, ks=(1, 5, 10), compute_macro=True)

        self.assertAlmostEqual(m["recall@1"], 1 / 4)
        self.assertAlmostEqual(m["recall@5"], 3 / 4)
        expected_ndcg5 = (1.0 + 1.0 / math.log2(5.0) + 0.0 + 1.0 / math.log2(3.0)) / 4.0
        self.assertAlmostEqual(m["ndcg@5"], expected_ndcg5, places=6)
        expected_mrr = (1.0 + 1 / 4.0 + 0.0 + 1 / 2.0) / 4.0
        self.assertAlmostEqual(m["mrr@10"], expected_mrr, places=6)

        # Macro recall@5: movie 100 = 2/3, movie 200 = 1/1 -> mean = 5/6
        self.assertAlmostEqual(m["macro_recall@5"], (2 / 3 + 1.0) / 2.0, places=6)

    def test_beam_evaluation_and_per_movie_breakdown(self) -> None:
        df = pd.DataFrame(
            [
                {"movieId": 1, "in_movielens": True, "is_heldout": False, "c0": 10, "c1": 20, "c2": 30, "c3": 0},
                {"movieId": 2, "in_movielens": True, "is_heldout": True, "c0": 10, "c1": 20, "c2": 99, "c3": 0},
                {"movieId": 3, "in_movielens": True, "is_heldout": False, "c0": 50, "c1": 60, "c2": 70, "c3": 0},
            ]
        )
        tbl = SIDTable(df, name="toy")
        # Model predicts (10, 20, 30) first, (50, 60, 70) second. Target is cold-start movie 2 on street (10, 20).
        beams = np.array([[[10, 20, 30], [50, 60, 70]]], dtype=np.int32)
        targets = np.array([2], dtype=np.int64)
        hist = np.array([[1]], dtype=np.int32)

        res = evaluate_beam_predictions(
            beam_codes=beams,
            targets=targets,
            sid_table=tbl,
            history_prefixes=hist,
            ks=(5, 10),
            eval_prefix2=True,
            compute_macro=True,
        )
        self.assertEqual(res["exact"]["recall@10"], 0.0)
        self.assertEqual(res["prefix2_all"]["recall@10"], 1.0)
        self.assertEqual(res["prefix2_coldstart"]["recall@10"], 1.0)
        self.assertEqual(res["sid_diagnostics"]["c0c1_hit@10_beam"], 1.0)

        bd = per_movie_coldstart_breakdown(beams, targets, tbl, hist, k=10, mode="prefix2_all")
        self.assertEqual(len(bd), 1)
        self.assertEqual(float(bd.iloc[0]["recall@10"]), 1.0)


class TestSyntaxAndNotebookValidity(unittest.TestCase):
    def test_pytorch_modules_parse_cleanly(self) -> None:
        for rel in ["src/grid/model.py", "src/grid/trainer.py"]:
            src_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            ast.parse(src_text, filename=rel)

    def test_phase4_notebook_json_and_python_syntax(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "04_grid_recommender.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        for idx, cell in enumerate(code_cells):
            lines = [ln for ln in cell["source"] if not ln.lstrip().startswith("!")]
            ast.parse("".join(lines), filename=f"04_grid_recommender_cell_{idx}")


if __name__ == "__main__":
    unittest.main()
