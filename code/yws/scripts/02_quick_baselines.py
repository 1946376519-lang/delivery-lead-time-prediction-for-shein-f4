"""审计用快速基线：时间切分 + 官方公式（复刻自 tools/score.py）。
训练侧：付款 8.01–8.31 且 sign_time < 切分时刻 9.15（按赛题第六节过滤“当时已知”的标签）
验证侧：付款 9.15–9.20，用完整标签。
"""
import duckdb, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/parquet/train_202608_0920.parquet"
con = duckdb.connect(); con.execute("PRAGMA threads=8")
cols = "pkg_no, lgs_company_nm g, shpp_chnl ch, shpp_prvn_nm pv, y_total_hours y"
tr = con.execute(f"SELECT {cols} FROM '{P}' WHERE pay_time < '2026-09-01' AND sign_time < '2026-09-15'").df()
va = con.execute(f"SELECT {cols} FROM '{P}' WHERE pay_time >= '2026-09-15'").df()
print("train", len(tr), "valid", len(va), "valid mean y", round(va.y.mean(), 2))

def score(g, y, T):  # 与官方 tools/score.py 的 score() 同一公式
    d = pd.DataFrame({"g": g, "y": np.asarray(y, float), "T": np.asarray(T, float)})
    me = abs(d["T"].mean() - d["y"].mean())
    r = (d["y"] <= d["T"]).groupby(d["g"]).mean()
    s = ((d["y"] - d["T"]) > 24).groupby(d["g"]).mean()
    pen_on = 5 * np.maximum(0, (0.90 - r) * 100).sum()
    pen_sev = 5 * np.maximum(0, (s - 0.03) * 100).sum()
    return dict(ME=round(me, 2), pen_on=round(pen_on, 2), pen_sev=round(pen_sev, 2), B=round(me + pen_on, 2), A=round(me + pen_on + pen_sev, 2),
                meanT=round(d["T"].mean(), 1), min_r=round(r.min(), 4), max_s=round(s.max(), 4))

rows = []
def report(name, T):
    rows.append(dict(model=name, **score(va.g.values, va.y.values, T)))

report("B0 global P90", np.full(len(va), tr.y.quantile(0.9)))
report("B0' global mean (no buffer)", np.full(len(va), tr.y.mean()))
p90g = tr.groupby("g").y.quantile(0.9)
report("B1 carrier P90", va.g.map(p90g).values)

def group_q(keys, q, min_n=300):
    """分层回退：keys 由细到粗，样本 < min_n 的组回退到上一级。"""
    T = np.full(len(va), np.nan)
    for k in keys:
        st = tr.groupby(k).y.agg(n="size", v=lambda s: s.quantile(q)).reset_index()
        st = st[st.n >= min_n]
        m = va[k].merge(st, on=k, how="left")["v"].values
        T = np.where(np.isnan(T), m, T)
    return np.where(np.isnan(T), tr.y.quantile(q), T)
report("B2 carrier×chnl×prov P90 (fallback)", group_q([["g","ch","pv"],["g","ch"],["g"]], 0.9))

# B3：组级“边际成本均衡”分配 —— 每家服务商内部，各组取不同分位数，使 Σ T 最小且训练侧准时率 ≥ 目标
qs = np.round(np.arange(0.50, 0.995, 0.01), 2)
def lagrange_alloc(keys, target=0.92, min_n=300):
    fine = tr.groupby(keys).y
    Q = fine.quantile(qs).unstack()            # 每组的分位数曲线
    n = fine.size(); Q = Q[n >= min_n]; n = n[n >= min_n]
    gk = Q.index.get_level_values(0)
    choice = {}
    for g in gk.unique():
        Qg, ng = Q[gk == g], n[gk == g]
        lo, hi = 0.0, 1.0
        for _ in range(50):                    # 二分 λ：每组选 q 使 q − λ·Q(q) 最大
            lam = (lo + hi) / 2
            j = (qs[None, :] - lam * Qg.values).argmax(1)
            cov = (qs[j] * ng.values).sum() / ng.sum()
            lo, hi = (lam, hi) if cov >= target else (lo, lam)
        j = (qs[None, :] - lo * Qg.values).argmax(1)
        for idx, jj in zip(Qg.index, j): choice[idx] = Qg.loc[[idx]].values[0][jj]
    st = pd.Series(choice); st.index = pd.MultiIndex.from_tuples(st.index, names=keys)
    m = va[keys].merge(st.rename("v").reset_index(), on=keys, how="left")["v"].values
    fb = va.g.map(p90g).values
    return np.where(np.isnan(m), fb, m)
for tgt in (0.90, 0.92, 0.94):
    report(f"B3 alloc carrier×chnl×prov, train-cov {tgt}", lagrange_alloc(["g","ch","pv"], tgt))

pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False))
va_r = va.assign(T=group_q([["g","ch","pv"],["g","ch"],["g"]], 0.9))
print("\nB2 per-carrier on-time / severe on valid:")
print(va_r.groupby("g").apply(lambda d: pd.Series(dict(n=len(d), ontime=(d.y<=d["T"]).mean(), severe=((d.y-d["T"])>24).mean(), meanT=d["T"].mean(), meany=d.y.mean()))).round(4).to_string())
