import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import margin_policy as mp


GRID = [(0.0, 0.0), (0.02, 0.01)]
H = "a" * 64


def frame(pay, sign):
    return pd.DataFrame({"pay_time": pd.to_datetime(pay), "sign_time": pd.to_datetime(sign)})


class TestMarginPolicy(unittest.TestCase):
    def test_future_incomplete_unregistered_or_overlapping_batches_never_scored(self):
        cases = {
            "available": (["09-01"], ["09-02"], 2),
            "missing": (["09-01", "09-01"], ["09-02", None], 1),
            "same-instant": (["09-01"], ["09-03"], 1),
            "future-sign": (["09-01"], ["09-06"], 1),
            "overlaps": (["09-01"], ["09-02"], 4),
            "empty": ([], [], 1),
            "not-predeclared": (["09-01"], ["09-02"], 1),
        }
        ts = lambda x: [f"2026-{d}" if d else None for d in x]
        vis = {k: mp.batch_visibility(frame(ts(p), ts(s)), "2026-09-01", n)
               for k, (p, s, n) in cases.items()}
        called = []
        def costs(name):
            called.append(name)
            return {"A": {GRID[0]: 0, GRID[1]: 1}}
        pick, used = mp.choose_forward("2026-09-03", list(cases)[:-1], vis, ["A", "B"], GRID, costs)
        self.assertEqual(called, ["available"])
        self.assertEqual(used, ["available"])
        self.assertEqual(pick, {"A": GRID[0], "B": (0.02, 0.01)})

    def test_cost_is_sum_across_eligible_batches_and_grid_order_breaks_ties(self):
        vis = mp.batch_visibility(frame(["2026-09-01", "2026-09-03"], ["2026-09-02", None]), "2026-09-01", 1)
        alt = mp.batch_visibility(frame(["2026-08-29"], ["2026-08-30"]), "2026-08-29", 1)
        costs = {"a": {"A": dict(zip(GRID, [11, 3])), "B": dict(zip(GRID, [1, 2]))},
                 "b": {"A": dict(zip(GRID, [0, 2])), "B": dict(zip(GRID, [2, 1]))}}
        pick, _ = mp.choose_forward("2026-09-03", ["a", "b"], {"a": vis, "b": alt}, ["A", "B"], GRID, costs.__getitem__)
        self.assertEqual(pick, {"A": GRID[1], "B": GRID[0]})

    def test_unknown_nonempty_grid_entries_cannot_be_used_to_win(self):
        with self.assertRaises(ValueError):
            mp.choose_offline(["x"], ["A"], GRID, lambda n: {"A": {GRID[0]: 5}})
        with self.assertRaises(ValueError):
            mp.choose_offline(["x"], ["A"], GRID, lambda n: {"A": dict(zip(GRID, [float("nan"), 0]))})

    def test_cache_cannot_cross_cutoffs_model_hash_or_offline_mode(self):
        pick, used = mp.choose_forward("2026-09-21", [], {}, ["A"], GRID, None)
        offline, _ = mp.choose_offline(["x"], ["A"], GRID, lambda n: {"A": dict(zip(GRID, [0, 1]))})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "margins.json"
            mp.save_forward(path, pick, used, "2026-09-21", H)
            self.assertEqual(mp.load_forward(path, "2026-09-21 00:00:00", H), (pick, used))
            for day, fp in [("2026-09-20", H), ("2026-09-21", "b"*64)]:
                with self.assertRaises(ValueError):
                    mp.load_forward(path, day, fp)
            with self.assertRaises(ValueError):
                mp.save_forward(path, offline, ["x"], "2026-09-21", H)
            with self.assertRaises(ValueError):
                mp.save_forward(path, pick, used, "2026-09-22", H)
            path.write_text(json.dumps({"A": [0.02, 0.01]}), encoding="utf8")
            with self.assertRaises(ValueError):
                mp.load_forward(path, "2026-09-21", H)
