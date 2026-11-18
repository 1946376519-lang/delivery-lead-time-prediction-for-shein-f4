"""合规的截尾修正：Kaplan–Meier 估计各物流商时效分位数。
在截止时刻 c：付款且入仓早于 c 的包裹都"已知存在"；已签收(s<c)记为事件 y，
未签收的只知道 y > c − pay（右删失）。不使用 c 之后的任何签收信息，符合官方第六节。
对比两种截止：c=校准开始日（队友训练池口径）和 c=评分开始日（官方允许的最新口径）。
输出 audit/05_km_censoring.txt
"""
import duckdb, numpy as np, pandas as pd, importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("w", ROOT / "scripts/04_teammate_windows.py")
P = ROOT / "data/parquet/train_202608_0920.parquet"
con = duckdb.connect(); con.execute("PRAGMA threads=8")
df = con.execute(f"SELECT lgs_company_nm g, pay_time p, issue_time i, sign_time s, y_total_hours y FROM '{P}'").df()
WIN = [("原窗口1","2026-08-25","2026-09-03","2026-08-11"),("原窗口2","2026-09-03","2026-09-12","2026-08-20"),
       ("平移窗口1","2026-08-31","2026-09-09","2026-08-17"),("平移窗口2","2026-09-09","2026-09-18","2026-08-26"),
       ("原窗口3","2026-09-12","2026-09-21","2026-08-29")]

def score(g, y, T):
    d = pd.DataFrame({"g": g, "y": y, "T": T}); me = abs(d["T"].mean() - d.y.mean())
    r = (d.y <= d["T"]).groupby(d.g).mean(); s = ((d.y - d["T"]) > 24).groupby(d.g).mean()
    on = 5*np.maximum(0,(0.90-r)*100).sum(); sv = 5*np.maximum(0,(s-0.03)*100).sum()
    return dict(ME=me, pen_on=on, pen_sev=sv, A=me+on+sv)

def km_quantiles(t, e, ps):
    o = np.argsort(t, kind="stable"); t, e = t[o], e[o]
    n = len(t); at_risk = n - np.arange(n)
    S = np.cumprod(1 - e / at_risk)            # 逐条乘积（同时刻多事件等价）
    F = 1 - S
    out = []
    for p in ps:
        k = np.searchsorted(F, p, side="left")
        out.append(t[k] if k < n and e[k] or (k < n and F[k] >= p) else np.nan)
    return out, F[-1]

rows = []
for wid, vs, ve, cs in WIN:
    va = df[(df.p >= vs) & (df.p < ve)]
    for cname, c in [("截止=校准开始日", cs), ("截止=评分开始日", vs)]:
        c = pd.Timestamp(c)
        pool = df[(df.p < c) & (df.i < c)]
        ev = (pool.s < c).values
        t = np.where(ev, pool.y.values, (c - pool.p).dt.total_seconds().values / 3600)
        for a, b in [(0.90, 0.97), (0.94, 0.985)]:
            th, maxF = {}, {}
            for g, idx in pool.groupby("g").indices.items():
                (qa, qb), mf = km_quantiles(t[idx], ev[idx].astype(float), [a, b])
                th[g] = max(qa, qb - 24) if not (np.isnan(qa) or np.isnan(qb)) else np.nan; maxF[g] = mf
            Tm = va.g.map(th).values
            ok = not np.isnan(Tm).any()
            r = score(va.g.values, va.y.values, Tm) if ok else dict(ME=np.nan, pen_on=np.nan, pen_sev=np.nan, A=np.nan)
            rows.append(dict(窗口=wid, 口径=cname, 分位=f"KM max(Q{a},Q{b}-24)", 池=len(pool), 已签收比例=ev.mean(),
                             最低可估F=min(maxF.values()), **r))
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
txt = R.round(3).to_string(index=False)
txt += "\n\n注：A 为 NaN 表示某物流商随访时间不够长，KM 曲线到不了所需分位（最低可估F < 分位）。\n"
(ROOT / "audit/05_km_censoring.txt").write_text(txt); print(txt)
