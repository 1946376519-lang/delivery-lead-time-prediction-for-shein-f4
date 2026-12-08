"""Seal reconstructed predictions first, then score locally with the competition's score.py."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DAYS = ("2026-09-03", "2026-09-09", "2026-09-15")
ALL_DAYS = DAYS + ("2026-09-21",)
METHODS = ("base", "all_alarm", "groups_only", "target")
PRICE = {"pkg_no", "carrier", "pay_time", "issue_time", "elapsed_hours",
         "eligible", "provider_alarm", *METHODS}
PROVIDER = {"day", "carrier", "provider_alarm", "status", "rate"}

def check(ok, message):
    if not ok:
        raise ValueError(message)

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def validate(x, rates, d):
    check(set(x.columns) == PRICE and x.notna().all().all(), "quote table columns/nulls")
    check(x.pkg_no.is_unique, "duplicate package ID")
    for col in ("pay_time", "issue_time"):
        check(pd.api.types.is_datetime64_any_dtype(x[col]), "timestamps must be datetime")
    check(x.pay_time.between(pd.Timestamp(d), pd.Timestamp(d) + pd.Timedelta(days=6), inclusive="left").all(),
          "payment outside evaluation dates")
    us = x.issue_time.to_numpy("datetime64[us]").astype("int64") - x.pay_time.to_numpy("datetime64[us]").astype("int64")
    gap = us / 3_600_000_000.
    check((gap >= 0).all() and np.array_equal(x.elapsed_hours, gap), "intake time difference")
    vals = x[list(METHODS)].to_numpy()
    check(np.isfinite(vals).all() and (vals > 0).all() and (vals >= gap[:, None]).all(), "invalid promise/floor")
    check(x[["eligible", "provider_alarm"]].isin([True, False, 0, 1]).all().all(), "invalid flags")
    a = x.provider_alarm.astype(bool); b = x.eligible.astype(bool)
    s = rates[rates.day.eq(d)].set_index("carrier").provider_alarm
    check(set(x.carrier) == set(s.index) and np.array_equal(x.carrier.map(s).astype(bool), a), "provider gate mismatch")
    for name, flag in (("all_alarm", a), ("groups_only", b), ("target", a & b)):
        check(np.array_equal(x[name].to_numpy(), x.base.to_numpy() + flag.to_numpy() * 12), "unexpected " + name)

def files(folder):
    return [folder / name for name in ("protocol.md", "provider.csv", *(f"{d}_prices.parquet" for d in DAYS))]

def read_provider(folder):
    p = pd.read_csv(folder / "provider.csv", float_precision="round_trip")
    check(set(p.columns) == PROVIDER and p.day.notna().all() and p.carrier.notna().all(), "provider columns")
    check(set(p.day) == set(ALL_DAYS) and not p.duplicated(["day", "carrier"]).any(), "incomplete cutoff list")
    roster = set(p.loc[p.day.eq(DAYS[0]), "carrier"])
    check(len(roster) == 8 and all(set(p.loc[p.day.eq(d), "carrier"]) == roster for d in ALL_DAYS), "eight carriers required")
    check(p.status.isin(["high","insufficient","watch_none"]).all(), "unrecognized status")
    check(p.provider_alarm.isin([True,False,0,1]).all() and np.array_equal(p.provider_alarm.astype(bool), p.status.eq("high")), "wrong risk gate")
    usable = p.status.ne("insufficient")
    check(p.rate.dropna().between(0, 1).all() and p.loc[usable, "rate"].notna().all(), "invalid estimated rate")
    check(np.array_equal(p.loc[usable,"rate"] > .03, p.loc[usable,"status"].eq("high")), "estimated rate disagrees with gate")
    return p

def seal(folder):
    out = folder / "seal.json"
    check(not out.exists(), "use a fresh output directory for each experiment")
    paths = files(folder); before = {p.name: sha(p) for p in paths}
    p = read_provider(folder)
    for d in DAYS:
        validate(pd.read_parquet(folder / f"{d}_prices.parquet"), p, d)
    check(before == {p.name: sha(p) for p in paths}, "input changed during checks")
    with out.open("x", encoding="utf-8") as f:
        json.dump(before, f, sort_keys=True, indent=2)
    print(sha(out))

def score(folder, expected, truth, official):
    lock = folder / "seal.json"
    check(sha(lock) == expected.lower(), "wrong seal fingerprint")
    check(json.loads(lock.read_text(encoding="utf-8")) == {p.name: sha(p) for p in files(folder)}, "sealed files changed")
    spec = importlib.util.spec_from_file_location("official_score", official)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    rows = []; batches = []
    for day in DAYS:
        end = pd.Timestamp(day) + pd.Timedelta(days=6)
        t = pq.read_table(truth, columns=["pkg_no", "pay_time", "issue_time", "lgs_company_nm", "y_total_hours"],
                          filters=[("pay_time", ">=", pd.Timestamp(day).to_pydatetime()), ("pay_time", "<", end.to_pydatetime())]).to_pandas()
        x = pd.read_parquet(folder / f"{day}_prices.parquet")
        check(len(x) == len(t), "batch length does not match truth")
        w = x.merge(t, on=["pkg_no","pay_time","issue_time"], validate="1:1")
        check(len(w) == len(x) and (w.carrier == w.lgs_company_nm).all(), "truth IDs/timestamps/carriers mismatch")
        check(np.isfinite(w.y_total_hours).all() and (w.y_total_hours >= 0).all(), "missing or invalid duration")
        batches.append(w[["carrier", "y_total_hours", *METHODS]])
    for scope, w in zip((*DAYS,"pooled"), [*batches,pd.concat(batches,ignore_index=True)]):
        for m in METHODS:
            s = mod.score(w.carrier, w.y_total_hours, w[m])
            rows.append(dict(scope=scope, method=m, parcels=len(w), changed=int((w[m]!=w.base).sum()),
                             severe_removed=int(((w.y_total_hours-w.base>24) & (w.y_total_hours-w[m]<=24)).sum()), **s))
    print(pd.DataFrame(rows).to_csv(index=False), end="")

def self_test():
    d = DAYS[0]; t = pd.Timestamp(d)
    rates = pd.DataFrame({"day":[d,d],"carrier":["SYN-A","SYN-B"],"provider_alarm":[1,0]})
    g = (3_600_000_001 / 3_600_000_000.)
    x = pd.DataFrame({"pkg_no":["synthetic-a","synthetic-b"],"carrier":["SYN-A","SYN-B"],
                      "pay_time":[t,t],"issue_time":[t+pd.Timedelta(microseconds=3_600_000_001)]*2,
                      "elapsed_hours":[g,g],"eligible":[0,1],"provider_alarm":[1,0],
                      "base":[200.,200.],"all_alarm":[212.,200.],"groups_only":[200.,212.],"target":[200.,200.]})
    validate(x,rates,d)
    for bad in (x.assign(elapsed_hours=1.), x.assign(target=212.), x.assign(base=1.)):
        try:
            validate(bad,rates,d)
        except ValueError:
            continue
        raise RuntimeError("self-test expected a rejection")
    residual=np.array([24.,24.01,36.,36.01])
    check(np.array_equal((residual>24)&(residual<=36),[False,True,True,False]),"rescue boundaries")
    print("synthetic checks passed")

if __name__ == "__main__":
    p=argparse.ArgumentParser(); cmd=p.add_subparsers(dest="action",required=True)
    cmd.add_parser("self-test")
    cmd.add_parser("seal").add_argument("folder", type=Path)
    s=cmd.add_parser("score"); s.add_argument("folder",type=Path); s.add_argument("--sha",required=True)
    s.add_argument("--truth",type=Path,required=True); s.add_argument("--official",type=Path,required=True)
    a=p.parse_args()
    if a.action=="self-test": self_test()
    elif a.action=="seal": seal(a.folder)
    else: score(a.folder,a.sha,a.truth,a.official)
