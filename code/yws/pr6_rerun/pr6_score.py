"""PR #6 复验 评分：先核对封存清单的 SHA256，再读最终签收，用官方 score.py 给每批和三批合并评分。

运行：.venv/bin/python -I release/pr6/pr6_score.py [--improve]
输出：experiments/pr6/scores{_imp}.csv（汇总，可贴 PR）、audit/pr6_score{_imp}.txt（含逐商预警对错，本机）。
"""
import os, sys, json, hashlib, tempfile; from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "release/v2/scripts"
os.environ.setdefault("F4_TRAIN", str(ROOT / "data/parquet/train_202608_0920.parquet"))
os.environ.setdefault("F4_OFFICIAL_SCORE", str(ROOT / "data/F4_raw/extracted/F4_包裹何时到_资料包/tools/score.py"))
sys.path.insert(0, str(REL))
import duckdb, numpy as np, pandas as pd
import f4lib as L

SUF = "_imp" if "--improve" in sys.argv else ""
OUT = ROOT / "experiments/pr6"
BATCHES = [("B1", "2026-09-03"), ("B2", "2026-09-09"), ("B3", "2026-09-15")]
ARMS = {"A1": "① 原 V2", "A2": "② 报警物流商全部 +12", "A3": "③ 入选组 +12", "A4": "④ 报警且入选 +12"}


def main():
    man = json.loads((OUT / f"manifest{SUF}.json").read_text())
    for fn, h in man["files"].items():
        if hashlib.sha256((OUT / fn).read_bytes()).hexdigest() != h: raise SystemExit(f"{fn} 与封存指纹不符")
    print("封存文件指纹核对通过：", man["sealed_at"])
    warnings = json.loads((OUT / f"warnings{SUF}.json").read_text())
    lab = duckdb.connect().execute(f"SELECT CAST(pkg_no AS VARCHAR) pkg_no, y_total_hours y FROM '{L.TRAIN}' "
                                   "WHERE pay_time >= '2026-09-03' AND pay_time < '2026-09-21'").df().set_index("pkg_no").y
    rows, wrows, pool = [], [], {a: [] for a in ARMS}
    for bname, c in BATCHES:
        z = np.load(OUT / f"sealed_{bname}{SUF}.npz", allow_pickle=True)
        pk = z["pkg_no"]; g = z["g"]; y = lab.reindex(pk).values
        assert not np.isnan(y).any(), "有封存包裹找不到签收"
        sev0 = (y - z["A1"]) > 24
        for a, label in ARMS.items():
            T = z[a]
            with tempfile.TemporaryDirectory() as td:   # 按提交格式写出再读回，逐票核对承诺下限
                p = Path(td) / "s.csv"
                pd.DataFrame({"pkg_no": pk, "pred_hours": T}).to_csv(p, index=False, float_format="%.3f")
                chk = L.check_floor_csv(p, pk, z["gap_us"])
            r = L.score(g, y, T)
            rows.append(dict(batch=bname, arm=label, n=len(T), A=round(r["A"], 3), ME=round(r["ME"], 3),
                             pen_ontime=round(r["pen_ontime"], 3), pen_severe=round(r["pen_severe"], 3),
                             meanT=round(float(T.mean()), 3), changed=int((T != z["A1"]).sum()),
                             severe_parcels=int(((y - T) > 24).sum()), severe_reduced=int(sev0.sum() - ((y - T) > 24).sum()),
                             floor_violations=chk["below_floor"]))
            pool[a].append((g, y, T, z["A1"]))
        # 预警对错：该批原 V2 承诺下，实际严重超时比例 > 3% 即“真的会受罚”
        act = pd.Series(sev0).groupby(g).mean()
        for k, st in warnings[c].items():
            truth = bool(act.get(k, 0) > 0.03)
            res = {"报警": "命中" if truth else "误报", "未报高风险": "漏报" if truth else "正确未报",
                   "资料不足": "资料不足(实际受罚)" if truth else "资料不足(实际未受罚)"}[st]
            wrows.append(dict(batch=bname, carrier=k, status=st, actual_severe=round(float(act.get(k, 0)), 4), outcome=res))
    for a, label in ARMS.items():
        g = np.concatenate([x[0] for x in pool[a]]); y = np.concatenate([x[1] for x in pool[a]])
        T = np.concatenate([x[2] for x in pool[a]]); T1 = np.concatenate([x[3] for x in pool[a]])
        r = L.score(g, y, T)
        rows.append(dict(batch="三批合并", arm=label, n=len(T), A=round(r["A"], 3), ME=round(r["ME"], 3),
                         pen_ontime=round(r["pen_ontime"], 3), pen_severe=round(r["pen_severe"], 3), meanT=round(float(T.mean()), 3),
                         changed=int((T != T1).sum()), severe_parcels=int(((y - T) > 24).sum()),
                         severe_reduced=int(((y - T1) > 24).sum() - ((y - T) > 24).sum()),
                         floor_violations=sum(rr["floor_violations"] for rr in rows if rr["arm"] == label)))
    res = pd.DataFrame(rows); base = res[res.arm == ARMS["A1"]].set_index("batch")
    res["dA_vs_V2"] = [round(r.A - base.A[r.batch], 3) for r in res.itertuples()]
    res["dME"] = [round(r.ME - base.ME[r.batch], 3) for r in res.itertuples()]
    res["pen_saved"] = [round(base.pen_ontime[r.batch] + base.pen_severe[r.batch] - r.pen_ontime - r.pen_severe, 3) for r in res.itertuples()]
    res.to_csv(OUT / f"scores{SUF}.csv", index=False)
    wr = pd.DataFrame(wrows)
    summ = wr.groupby(["batch", "outcome"]).size().unstack(fill_value=0)
    pd.set_option("display.width", 250)
    txt = res.to_string() + "\n\n== 预警结果计数（匿名）==\n" + summ.to_string() + "\n\n== 逐商预警（本机）==\n" + wr.to_string()
    (ROOT / f"audit/pr6_score{SUF}.txt").write_text(txt); print(txt)
    # 采用门槛（说明既定），对 ②③④ 分别判断
    for a in ["A2", "A3", "A4"]:
        x = res[res.arm == ARMS[a]].set_index("batch")
        per = x.loc[["B1", "B2", "B3"]]
        ok = dict(two_batches_lower=int((per.dA_vs_V2 < 0).sum()) >= 2,
                  last_changed_and_lower=bool(per.changed["B3"] > 0 and per.dA_vs_V2["B3"] < 0),
                  none_worse=bool((per.dA_vs_V2 <= 0).all()), pooled_lower=bool(x.dA_vs_V2["三批合并"] < 0),
                  floor_zero=bool(x.floor_violations.sum() == 0))
        print(ARMS[a], "采用门槛：", ok, "→", "通过" if all(ok.values()) else "不通过")


if __name__ == "__main__":
    main()
