"""Train on synthetic Parquet, score three batches, then exercise the V2 CSV exporter.

Uses the installed LightGBM and the local official score.py (F4_OFFICIAL_SCORE).
Only the training budget and number of margin alternatives are reduced.
"""
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import duckdb
import lightgbm
import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import f4lib as L


def load_script(name):
    spec = importlib.util.spec_from_file_location("pipeline_" + name, SCRIPTS / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parcels(test=False):
    n = 13 if test else 51 * 52
    i = np.arange(n)
    day = i // 52
    pay = (pd.Timestamp("2026-09-21" if test else "2026-08-01")
           + pd.to_timedelta(day, unit="d") + pd.to_timedelta(i % 52, unit="m"))
    gap = (i % 5 + 1) * 3600 + 1
    # At each validation start, one arrived parcel has already waited much longer
    # than any normal promise. Include the same pattern in the exported test rows.
    late = i == 3 if test else (np.isin(day, [33, 39, 45]) & (i % 52 == 3))
    gap[late] = 120 * 3600 + 1
    issue = pay + pd.to_timedelta(gap, unit="s")
    f = pd.DataFrame({k: "value" for k in L.CAT if k != "zip3"}, index=i)
    f["pkg_no"] = [f"{x + (10000 if test else 0):08d}" for x in i]
    f["lgs_company_nm"] = np.where(i % 2 == 0, "LSP_X", "LSP_Y")
    f["shpp_city_nm"] = np.where(i % 3 == 0, "test_only" if test else "city_1", "city_2")
    f["shpp_post_no"] = np.where(i % 3 == 0, "00412", "01523")
    f["weight"], f["pkg_goods_cnt"] = i % 5 + 0.5, i % 4 + 1
    f["pay_time"], f["issue_time"] = pay, issue
    if not test:
        out = issue + pd.to_timedelta(20 + i % 18, unit="h")
        sign = out + pd.to_timedelta(12 + i % 21, unit="h")
        f["outsend_time"], f["sign_time"] = out, sign
        f["y_total_hours"] = (sign - pay).total_seconds() / 3600.
    return f.sample(frac=1, random_state=821).reset_index(drop=True)


def parquet(frame, path):
    con = duckdb.connect()
    try:
        con.register("fixture", frame)
        con.execute("COPY fixture TO ? (FORMAT PARQUET)", [str(path)])
    finally:
        con.close()


class PipelineTest(unittest.TestCase):
    def test_three_forward_batches_then_final_csv(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            inputs, targets = parcels(), parcels(test=True)
            for attr, filename, frame in [("TRAIN", "train", inputs), ("TEST", "test", targets)]:
                path = root / (filename + ".parquet")
                parquet(frame, path)
                stack.enter_context(patch.object(L, attr, path))
            stack.enter_context(patch.object(L, "ROOT", root))
            stack.enter_context(patch.object(sys, "argv", ["run_v2_backtest.py"]))
            stack.enter_context(redirect_stdout(io.StringIO()))
            back = load_script("run_v2_backtest")
            stack.enter_context(patch.object(back.W14, "GRID_ON", [0., 0.02]))
            stack.enter_context(patch.object(back.W14, "GRID_SV", [0.01]))
            fitted = []
            real_fit = lightgbm.train

            def small_fit(params, dataset, rounds):
                fitted.append((params["alpha"], rounds))
                return real_fit(dict(params, num_threads=1, min_data_in_leaf=10), dataset, 3)

            stack.enter_context(patch.object(lightgbm, "train", side_effect=small_fit))
            back.main()
            scores = pd.read_csv(root / "experiments/v2_backtest_results.csv", keep_default_na=False)
            self.assertEqual(list(scores.window.unique()), back.W14.SELECT + [back.W14.HOLDOUT])
            self.assertEqual(scores.shape[0], 6)
            self.assertTrue(np.isfinite(scores[["A", "B"]].to_numpy()).all())
            self.assertTrue((scores.n == 312).all())
            self.assertTrue((scores.below_elapsed == 0).all())
            self.assertTrue((scores.raised_to_elapsed >= 1).all())
            forward = scores[scores.scheme == "按当时可见历史选余量"]
            self.assertEqual(forward.margin_batches.tolist(), ["", "", back.W14.SELECT[0]])
            artifact = json.loads((root / "experiments/v2_forward_margins.json").read_text(encoding="utf8"))
            self.assertEqual(artifact["used"], back.W14.SELECT)
            # Check the order in model/cache arrays against the actual source row IDs and labels.
            df = L.load_train()
            for name, cutoff, days in back.W14.WINDOWS[:3]:
                w = back.W14.get_window(df, name, cutoff, days, artifact["fingerprint"])
                expected = inputs.loc[(inputs.pay_time >= pd.Timestamp(cutoff))
                                      & (inputs.pay_time < pd.Timestamp(cutoff) + pd.Timedelta(days=days))]
                self.assertEqual(w["pkg_val"].tolist(), expected.pkg_no.tolist())
                np.testing.assert_array_equal(w["y_val"], expected.y_total_hours)
                np.testing.assert_array_equal(w["elapsed_val"],
                                             (expected.issue_time - expected.pay_time).dt.total_seconds() / 3600.)
            self.assertEqual(len(fitted), 6)  # reading the matching caches did not refit
            stack.enter_context(patch.object(sys, "argv", ["13_final_submit.py", "v2"]))
            submit = load_script("13_final_submit")
            full_check = submit.check
            with patch.object(submit, "check", side_effect=lambda s, t: full_check(s, t, len(targets))) as checker:
                submit.main()
            self.assertEqual(checker.call_count, 2)  # checks before writing and after re-reading CSV
            self.assertEqual(submit.M.N_FIT, back.M.N_FIT)
            self.assertEqual(fitted, [(back.M.QA, back.M.ROUNDS), (back.M.QB, back.M.ROUNDS)] * 4)
            exported = pd.read_csv(submit.OUT, dtype={"pkg_no": str}, float_precision="round_trip")
            self.assertEqual(exported.pkg_no.tolist(), targets.pkg_no.tolist())
            self.assertFalse(full_check(exported, L.load_test(), len(targets)))
            self.assertEqual(exported.loc[exported.pkg_no == "00010003", "pred_hours"].item(), 120.001)


if __name__ == "__main__":
    unittest.main()
