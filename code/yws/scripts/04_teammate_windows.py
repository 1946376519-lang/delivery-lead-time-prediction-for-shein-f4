"""在队友（1946376519-lang/shein-f4）的 5 个窗口上，复算"按物流商 max(P90,P97−24)"并测试更高分位数。

队友窗口与切分规则（evidence/2026-11-17/windows.csv + experiment-evidence.md）：
  训练池：付款 ≥ 08-01，付款/入仓/签收 均 < 校准开始日
  校准池：付款 ∈ [校准开始, 校准结束)，入仓/签收 < 评分开始日
  评分池：付款 ∈ [评分开始, 评分结束)，完整标签
分位数用经验次序 ceil(n·p)（numpy method="inverted_cdf"），与队友 old_history 口径一致。
输出：audit/04_teammate_windows.txt
"""
import duckdb, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/parquet/train_202608_0920.parquet"
con = duckdb.connect(); con.execute("PRAGMA threads=8")

WIN = [  # id, val_start, val_end_excl, cal_start, cal_end_excl
    ("原窗口1",   "2026-08-25", "2026-09-03", "2026-08-11", "2026-08-16"),
    ("原窗口2",   "2026-09-03", "2026-09-12", "2026-08-20", "2026-08-25"),
    ("平移窗口1", "2026-08-31", "2026-09-09", "2026-08-17", "2026-08-22"),
    ("平移窗口2", "2026-09-09", "2026-09-18", "2026-08-26", "2026-08-31"),
    ("原窗口3",   "2026-09-12", "2026-09-21", "2026-08-29", "2026-09-03"),
]
TEAMMATE_OLD_HISTORY = {"原窗口1": 1679.2988, "原窗口2": 295.9304, "平移窗口1": 609.8112,
                        "平移窗口2": 200.7116, "原窗口3": 201.3783}
TEAMMATE_BEST_LGB = {"原窗口1": 474.6417, "原窗口2": 577.4400, "平移窗口1": 763.7985,
                     "平移窗口2": 585.5429, "原窗口3": 376.2303}  # 第二轮各窗口 LightGBM 两种配置三种子中的最低 A

df = con.execute(f"SELECT lgs_company_nm g, pay_time p, issue_time i, sign_time s, y_total_hours y FROM '{P}'").df()


def score(g, y, T):
    d = pd.DataFrame({"g": g, "y": y, "T": T})
    me = abs(d["T"].mean() - d["y"].mean())
    r = (d.y <= d["T"]).groupby(d.g).mean()
    s = ((d.y - d["T"]) > 24).groupby(d.g).mean()
    on = 5 * np.maximum(0, (0.90 - r) * 100).sum()
    sv = 5 * np.maximum(0, (s - 0.03) * 100).sum()
    return dict(ME=me, pen_on=on, pen_sev=sv, A=me + on + sv, meanT=d["T"].mean())


def q(s, p):
    return np.quantile(s.values, p, method="inverted_cdf")


def dual(pool, va, a, b):
    t = pool.groupby("g").y.apply(lambda s: max(q(s, a), q(s, b) - 24))
    return va.g.map(t).values


rows, stats = [], []
GRID = [(0.90, 0.97), (0.92, 0.975), (0.94, 0.98), (0.94, 0.985), (0.95, 0.99)]
for wid, vs, ve, cs, ce in WIN:
    tr = df[(df.p < cs) & (df.i < cs) & (df.s < cs)]
    ca = df[(df.p >= cs) & (df.p < ce) & (df.i < vs) & (df.s < vs)]
    va = df[(df.p >= vs) & (df.p < ve)]
    tr_cohort = df[df.p < cs]                      # 同付款队列的完整标签（仅诊断，不合规）
    stats.append(dict(窗口=wid, 训练池=len(tr), 训练队列总数=len(tr_cohort), 训练池留存=len(tr) / len(tr_cohort),
                      训练池均值y=tr.y.mean(), 完整队列均值y=tr_cohort.y.mean(),
                      训练池P97=q(tr.y, .97), 完整队列P97=q(tr_cohort.y, .97),
                      校准池=len(ca), 评分包裹=len(va), 评分均值y=va.y.mean()))
    pools = {"训练池": tr, "校准池": ca, "训练池+校准池": pd.concat([tr, ca])}
    for pname, pool in pools.items():
        for a, b in GRID:
            r = score(va.g.values, va.y.values, dual(pool, va, a, b))
            rows.append(dict(窗口=wid, 数据=pname, 分位=f"max(Q{a},Q{b}-24)", **r))
    for a, b in [(0.90, 0.97), (0.94, 0.985)]:
        r = score(va.g.values, va.y.values, dual(tr_cohort, va, a, b))
        rows.append(dict(窗口=wid, 数据="训练队列完整标签[诊断,不合规]", 分位=f"max(Q{a},Q{b}-24)", **r))

R = pd.DataFrame(rows)
S = pd.DataFrame(stats)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
out = []
out.append("### 每个窗口训练池的签收截尾程度\n" + S.round(3).to_string(index=False))
chk = R[(R.数据 == "训练池") & (R.分位 == "max(Q0.9,Q0.97-24)")][["窗口", "A"]].copy()
chk["队友old_history"] = chk.窗口.map(TEAMMATE_OLD_HISTORY)
chk["差"] = chk.A - chk.队友old_history
out.append("### 复现检查：训练池 max(P90,P97-24) vs 队友 old_history\n" + chk.round(4).to_string(index=False))
out.append("### 全部结果（A 越低越好）\n" + R.round(2).to_string(index=False))
piv = R.pivot_table(index=["数据", "分位"], columns="窗口", values="A").round(1)
piv = piv[[w[0] for w in WIN]]
ref = pd.DataFrame([TEAMMATE_OLD_HISTORY, TEAMMATE_BEST_LGB], index=[("队友", "old_history"), ("队友", "LightGBM 最好一次")]).round(1)
out.append("### A 透视表（行=方案，列=窗口）\n" + pd.concat([piv, ref]).to_string())
txt = "\n\n".join(out)
(ROOT / "audit/04_teammate_windows.txt").write_text(txt)
print(txt)
