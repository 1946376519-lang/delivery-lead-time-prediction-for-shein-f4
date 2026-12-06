import importlib.util
from pathlib import Path
import sys
import unittest
import tempfile
import numpy as np
import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import f4lib as L


def load_script(name):
    spec = importlib.util.spec_from_file_location("test_" + name, SCRIPTS / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class ElapsedTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "pkg_no": ["001", "002"], "pay_time": pd.to_datetime(["2026-08-01"] * 2),
            "issue_time": pd.to_datetime(["2026-08-02 00:00:01", "2026-08-01 06:00:00"]),
            "issue_minus_pay_h": [24 + 1/3600, 6],
        })

    def test_elapsed_is_an_input_and_the_unrounded_floor(self):
        f = L.register_elapsed(self.frame.copy())
        self.assertIn("issue_minus_pay_h", L.BASE_NUM)
        self.assertEqual(f.issue_minus_pay_h.dtype, np.float32)
        self.assertAlmostEqual(f.elapsed_hours[0], 24 + 1/3600, places=12)
        self.assertEqual(L.promise_with_floor([24., 7.12345], f.elapsed_hours, 3).tolist(), [24.001, 7.123])
        self.assertTrue((L.promise_with_floor([24., 0], f.elapsed_hours) >= f.elapsed_hours).all())

    def test_reject_invalid_ledger(self):
        for col, val in [("pkg_no","002"), ("pay_time",pd.NaT), ("issue_time",pd.Timestamp("2026-07-31")),
                         ("issue_minus_pay_h",22.5)]:
            with self.subTest(col=col), self.assertRaises(ValueError):
                f = self.frame.copy()
                f.loc[0,col] = val
                L.register_elapsed(f)
        for pred, elapsed in [([np.nan], [2]), ([2], [np.nan]), ([1,2], [1]), ([0], [-1])]:
            with self.assertRaises(ValueError):
                L.promise_with_floor(pred, elapsed)

    def test_exported_rows_checked_by_id(self):
        from unittest.mock import patch
        with patch.object(sys, "argv", ["13_final_submit.py"]):
            m = load_script("13_final_submit")
        f = L.register_elapsed(self.frame.copy())
        v = pd.DataFrame({"pkg_no": ["002","001"], "pred_hours": [6.,24.]})
        self.assertTrue(m.check(v, f, 2))
        v["pred_hours"] = L.promise_with_floor(v.pred_hours, [6., f.elapsed_hours.iloc[0]], 3)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "submission.csv"
            v.to_csv(p, index=False, float_format="%.3f")
            self.assertFalse(m.check(pd.read_csv(p, dtype={"pkg_no": str}), f, 2))

    def test_calibration_stops_at_arrival_cutoff(self):
        f = pd.DataFrame(dict(pay_time=pd.to_datetime(["2026-08-10"]*3),
            issue_time=pd.to_datetime(["2026-08-11","2026-09-03","2026-09-04"]),
            sign_time=pd.to_datetime(["2026-09-01","2026-09-10","2026-09-14"]), y=[24,48,72]))
        self.assertEqual(L.fold_split(f, "2026-09-03")[1].tolist(), [True, False, False])

    def test_cache_detects_content_order_and_parameters(self):
        m = load_script("14_v2_windows")
        f = self.frame.copy()
        sig = m.cache_signature(f)
        f.loc[0,"issue_minus_pay_h"] += 1
        self.assertNotEqual(sig, m.cache_signature(f))
        self.assertNotEqual(m.cache_signature(f), m.cache_signature(f.iloc[::-1]))
        m.M.ROUNDS += 1
        self.assertNotEqual(sig, m.cache_signature(self.frame))
