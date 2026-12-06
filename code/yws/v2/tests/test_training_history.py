"""Verify V2 training features against physically removing the parcel from history."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "12_lgb_cqr.py"
spec = importlib.util.spec_from_file_location("v2_model", SCRIPT)
model = importlib.util.module_from_spec(spec)
# The synthetic feature tests do not read the external competition scorer or raw data.
with patch.dict(sys.modules, {"f4lib": SimpleNamespace(CAT=[], BASE_NUM=[])}):
    spec.loader.exec_module(model)


def examples():
    idx = np.arange(604)
    rng = np.random.default_rng(75)
    pool = pd.DataFrame({
        "lgs_company_nm": np.where(idx < 520, "first", "second"),
        "shpp_chnl": "regular",
        "shpp_prvn_nm": np.select([idx < 200, idx < 401], ["a", "b"], default="c"),
        "shpp_city_nm": np.select([idx < 50, idx < 101], ["small", "border"], default="large"),
        "zip3": "ZIP",
        "issue_dow": np.where(idx % 9 == 0, np.nan, idx % 3),
        "y": rng.integers(0, 40, len(idx)).astype(float),
        "st_a": np.where(idx < 401, np.nan, rng.standard_normal(len(idx))),
        "st_b": rng.integers(-5, 20, len(idx)).astype(float),
    }, index=idx*11+7)
    pool.loc[pool.index[248], "st_b"] = np.nan
    # Only one observed duration in the eligible fine group. Its own removal must trigger fallback.
    pool.loc[pool.index[222], "st_a"] = 400.
    return pool


class TrainingHistoryTest(unittest.TestCase):
    def test_matches_dropping_one_parcel_before_building_all_eighteen_features(self):
        pool = examples()
        ids = pool.index[[0, 49, 50, 100, 199, 200, 222, 248, 401, 603]][::-1]
        actual = model.training_hist_stats(pool, ids)
        expected = pd.concat([model.hist_stats(pool.drop(index=i), pool.loc[[i]]) for i in ids])
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=True)
        self.assertEqual(actual.shape, (len(ids), 18))
        self.assertTrue(pd.isna(actual.loc[pool.index[199], "h_n_fine"]))  # 200 -> 199
        self.assertEqual(actual.loc[pool.index[200], "h_n_fine"], 200)    # 201 -> 200
        self.assertTrue(pd.isna(actual.loc[pool.index[49], "s_shpp_city_nm_n"]))  # 50 -> 49
        self.assertEqual(actual.loc[pool.index[50], "s_shpp_city_nm_n"], 50)    # 51 -> 50

    def test_changing_own_targets_cannot_change_own_inputs(self):
        pool = examples()
        idx = pool.index[[248]]
        before = model.training_hist_stats(pool, idx)
        pool.loc[idx, ["y", "st_a", "st_b"]] = [1e6, -12345., 1e6]
        after = model.training_hist_stats(pool, idx)
        pd.testing.assert_frame_equal(before, after, check_exact=True)
        # An unseen parcel sees the full signed pool including this eligible history.
        self.assertEqual(model.hist_stats(pool, pool.loc[idx]).h_n_fine.iat[0], 201)


class CalibrationTest(unittest.TestCase):
    def calibration(self, delivery):
        g = np.repeat('carrier_x', 10)
        qa = np.zeros(10)
        qb = np.full(10, 600.)
        y = np.full(10, delivery)
        cal = model.calibrate(g, qa, qb, y, np.full(10, np.inf), {'carrier_x': y}, 0., 0.)
        return model.apply_cal(g, qa, qb, cal)

    def test_rejects_cheaper_infeasible_candidate_when_feasible_choices_exist(self):
        # Some offsets cannot reach 690 even at the 600-hour upper search boundary.
        np.testing.assert_array_equal(self.calibration(690.), np.full(10, 694.))

    def test_no_feasible_offsets_identifies_carrier(self):
        with self.assertRaisesRegex(ValueError, 'carrier_x'):
            self.calibration(1000.)

    def test_only_feasible_upper_endpoint_is_not_discarded(self):
        g, a, y = np.array(['carrier_x']), np.array([0.]), np.array([600.])
        cal = model.calibrate(g, a, a, y, np.array([np.inf]), {'carrier_x': y}, 0., 0., grid=[0.])
        self.assertEqual(cal['carrier_x'], (600., 0.))


if __name__ == "__main__":
    unittest.main()
