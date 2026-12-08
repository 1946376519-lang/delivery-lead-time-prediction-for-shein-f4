"""Generate the accepted fixed-target V2 baseline, before per-carrier extra time."""
import gc
import hashlib
import importlib.util
import json
import os
import sys
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _upstream_modules(upstream, score_py):
    os.environ["F4_OFFICIAL_SCORE"] = str(score_py.resolve(strict=True))
    upstream = upstream.resolve(strict=True)
    sys.path.insert(0, str(upstream))
    import f4lib as lib
    if Path(lib.__file__).resolve() != upstream / "f4lib.py":
        raise RuntimeError("A different f4lib is loaded; run this entry point in a fresh process")
    spec = importlib.util.spec_from_file_location("mainline_lgb", upstream / "12_lgb_cqr.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    model.N_FIT, model.ROUNDS = 1_000_000, 400
    return lib, model


def generate_base(train_parquet: Path, test_csv: Path, out: Path, cutoff: str,
                  upstream: Path, score_py: Path):
    """Write baseline.csv and the intake ledger. Neither file is the final submission."""
    if not __debug__:
        raise ValueError("Use standard Python without -O for upstream validation checks")
    lib, model = _upstream_modules(upstream, score_py)
    out.mkdir(parents=True, exist_ok=True)
    day = date.fromisoformat(cutoff).isoformat()
    c = f"timestamp '{day}'"
    source = test_csv.as_posix().replace("'", "''")
    ledger_path, base_path = out/"local_intake_ledger.parquet", out/"baseline.csv"
    if ledger_path.exists() or base_path.exists():
        raise FileExistsError("The baseline or its ledger already exists; use a fresh output directory")
    categories = ", ".join(k for k in lib.CAT if k != "zip3")
    columns = categories + """, substr(cast(shpp_post_no as varchar),1,3) zip3,
        pkg_goods_cnt,weight,hour(pay_time) pay_hour,dayofweek(pay_time) pay_dow,
        hour(issue_time) issue_hour,dayofweek(issue_time) issue_dow,
        date_diff('second',pay_time,issue_time)/3600.0 issue_minus_pay_h"""
    with duckdb.connect() as db:
        db.execute("set threads=4")
        # Project only fields observable at intake. Preserve text identifiers and postal codes.
        db.sql(f"""create view te_raw as select pkg_no,{categories}, shpp_post_no,
            pay_time::timestamp pay_time,issue_time::timestamp issue_time,
            pkg_goods_cnt::double pkg_goods_cnt,weight::double weight
            from read_csv('{source}',all_varchar=true,header=true)""")
        ledger = db.sql("""select pkg_no,pay_time,issue_time,
            epoch_us(issue_time)-epoch_us(pay_time) gap_us from te_raw""").df()
        if (ledger.empty or ledger.isna().any().any() or not ledger.pkg_no.is_unique
                or (ledger.gap_us < 0).any() or (ledger.issue_time < pd.Timestamp(day)).any()):
            raise ValueError("Invalid intake ledger: dates, parcel IDs or elapsed time")
        gap = (ledger.issue_time.to_numpy("datetime64[us]").astype("int64")
               - ledger.pay_time.to_numpy("datetime64[us]").astype("int64"))
        if not np.array_equal(gap, ledger.gap_us):
            raise ValueError("Elapsed time disagrees with the raw timestamps")
        ledger["elapsed_hours"] = gap / 3_600_000_000.0
        ledger.to_parquet(ledger_path, index=False)
        print("Intake timestamps verified. Loading as-of training history.", flush=True)

        db.read_parquet(str(train_parquet), file_row_number=True).create_view("tr")
        history = db.sql(f"""select {columns}, pay_time, issue_time,
            (pay_time < {c} - interval 25 day) as fit,
            case when sign_time < {c} then y_total_hours end as y,
            case when sign_time < {c} and outsend_time < {c}
                then date_diff('second',issue_time,outsend_time)/3600.0 end st_a,
            case when sign_time < {c} and outsend_time < {c}
                then date_diff('second',outsend_time,sign_time)/3600.0 end st_b,
            date_diff('microseconds',pay_time,{c}) / 3600000000.0 followup
            from tr where issue_time < {c} and ((pay_time < {c} - interval 25 day and sign_time < {c})
            or (pay_time >= {c} - interval 25 day and pay_time < {c} - interval 18 day))
            order by file_row_number""").df()

        history = lib._cats(history)
        fit = history.fit.to_numpy()
        pool, cal = history.loc[fit], history.loc[~fit]
        if pool.empty or cal.empty or pool.y.isna().any():
            raise ValueError("Historical fit or calibration pool is missing required observations")
        fit_sample = min(len(pool), model.N_FIT)
        surv = model.surv_tables(pool)
        idx = np.random.default_rng(model.SEED).choice(pool.index, fit_sample, replace=False)
        sample = history.loc[idx]
        X = model.build_X(sample, idx, model.hist_stats(pool, sample))
        y = sample.y.to_numpy()
        del sample
        gc.collect()
        models = []
        for q in (model.QA, model.QB):
            print(f"Training Q{q} on {fit_sample:,} parcels.", flush=True)
            models.append(model.train_q(X, y, q))
        del X, y
        gc.collect()

        def predict(frame):
            return [m.predict(frame, num_threads=6) for m in models]

        Xc = model.build_X(cal, cal.index, model.hist_stats(pool, cal))
        qa, qb = predict(Xc)
        del Xc
        gc.collect()
        offsets = model.calibrate(cal.lgs_company_nm.astype(str).to_numpy(), qa, qb,
                                  cal.y.fillna(np.inf).to_numpy(), cal.followup.to_numpy(),
                                  surv, .02, .01)
        test = lib._cats(db.sql(f"select pkg_no,{columns} from te_raw").df())

    test = test.set_index("pkg_no").reindex(ledger.pkg_no).reset_index()
    unseen = {}
    for k in lib.CAT:
        unseen[k] = int((~test[k].isin(history[k].cat.categories)).sum())
        test[k] = test[k].cat.set_categories(history[k].cat.categories)
    if unseen["lgs_company_nm"]:
        raise ValueError("Test carrier absent from historical categories")
    results, total_lifted = [], 0
    for i in range(0, len(test), 150_000):
        rows = test.iloc[i:i+150_000]
        qa, qb = predict(model.build_X(rows, rows.index, model.hist_stats(pool, rows)))
        quotes = model.apply_cal(rows.lgs_company_nm.astype(str).to_numpy(), qa, qb, offsets)
        if not np.isfinite(quotes).all():
            raise ValueError("Nonfinite V2 prediction")
        t, lifted, missing, negative = lib.promise_floor(np.clip(quotes, 1., None),
                                                         gap[i:i+len(rows)])
        if missing or negative:
            raise ValueError("Invalid intake gap while applying the prediction floor")
        total_lifted += lifted
        results.append(t)
    pred = np.concatenate(results)
    part = base_path.with_suffix(".part")
    pd.DataFrame({"pkg_no": ledger.pkg_no, "pred_hours": pred}).to_csv(part, float_format="%.3f", index=False)
    checks = lib.check_floor_csv(part, ledger.pkg_no, gap)
    saved = pd.read_csv(part, dtype={"pkg_no": str}, float_precision="round_trip")
    if (checks["rows"] != len(ledger)
            or any(checks[k] for k in ["below_floor", "gap_missing", "gap_negative", "pkg_unmatched"])
            or list(saved) != ["pkg_no", "pred_hours"] or not saved.pkg_no.is_unique
            or not np.array_equal(saved.pkg_no, ledger.pkg_no)
            or not (np.isfinite(saved.pred_hours) & (saved.pred_hours > 0)).all()):
        raise ValueError("Written baseline failed the parcel, forecast or floor checks")
    part.replace(base_path)
    audit = dict(cutoff=day, file=base_path.name, sha256=_sha(base_path), fit_rows=len(pool),
                 fit_sample=fit_sample, rounds=model.ROUNDS, seed=model.SEED, cal_rows=len(cal),
                 cal_pending=int(cal.y.isna().sum()), elapsed_lifted=int(total_lifted),
                 mean_hours=float(saved.pred_hours.mean()), csv_check=checks, unknown_categories=unseen,
                 model_files={n: _sha(upstream/n) for n in ["12_lgb_cqr.py","f4lib.py"]},
                 formal_test_A=None)
    (out/"base_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return base_path, ledger_path
