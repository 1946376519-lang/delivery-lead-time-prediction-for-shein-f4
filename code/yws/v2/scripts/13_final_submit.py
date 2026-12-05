"""全量重训并生成 submissions/submission_v1.csv。

与回测完全相同的时间结构（c = 2026-09-21 = 测试集首个付款日）：
  fit 池：付款 < c−FIT_GAP 天；calib 池：付款 ∈ [c−MATURE−CALIB, c−MATURE)；校准缓冲 = 回测选定的 MARGIN。
测试预测可以使用全部训练数据（赛题第六节），这里 sign<c 的过滤对 9.21 前付款的包裹几乎无影响，仍按删失感知处理。
用法：python -I scripts/13_final_submit.py v2   （v2 需先跑 run_v2_backtest.py 生成 experiments/14_margins.json）
2026-12 起：最终承诺另加下限 max(承诺, 付款到入仓已过小时数)。
"""
import sys, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util, numpy as np, pandas as pd
import f4lib as L

spec = importlib.util.spec_from_file_location("m12", Path(__file__).with_name("12_lgb_cqr.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

C = "2026-09-21"
FIT_GAP, MATURE, CALIB = 25, 18, 7      # 回测选定：calib[c-25,c-18)
import json
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1"
if VERSION == "v1":
    MARGIN = (0.02, 0.01)               # v1：统一缓冲 准时率 +2pp、严重 −1pp
else:                                   # v2：按服务商缓冲，由 14_v2_windows.py 只用折1/折2 选出
    _m = json.load(open(L.ROOT / "experiments/14_margins.json"))
    MARGIN = ({k: v[0] for k, v in _m.items()}, {k: v[1] for k, v in _m.items()})
OUT = L.ROOT / f"submissions/submission_{VERSION}.csv"


def check(sub, test):
    """官方 tools/score.py 的格式检查逻辑。"""
    errs = []
    if list(sub.columns) != ["pkg_no", "pred_hours"]: errs.append("列名须为 pkg_no,pred_hours")
    if sub.pkg_no.duplicated().any(): errs.append("pkg_no 有重复")
    if set(sub.pkg_no) != set(test.pkg_no): errs.append("pkg_no 集合与测试集不一致")
    v = pd.to_numeric(sub.pred_hours, errors="coerce")
    if not (np.isfinite(v) & (v > 0)).all(): errs.append("pred_hours 须为有限正数")
    if len(sub) != 911_415: errs.append(f"行数 {len(sub)} ≠ 911,415")
    return errs


def main():
    t0 = time.time()
    df = L.load_train(); te = L.load_test()
    for c in L.CAT:  # 测试集类别对齐到训练集（新编码 → NaN，LightGBM 当缺失处理；历史统计按层级回退）
        cats = df[c].cat.categories.union(te[c].cat.categories)
        df[c] = df[c].cat.set_categories(cats); te[c] = te[c].cat.set_categories(cats)
    fit, cal, _, yc, fc = L.fold_split(df, C, MATURE, CALIB, fit_gap=FIT_GAP)
    pool = df[fit]; surv = M.surv_tables(pool)
    print(f"fit {fit.sum():,} calib {cal.sum():,} test {len(te):,}", flush=True)
    te.index = te.index + len(df)
    allx = pd.concat([df.loc[fit | cal, L.CAT + L.BASE_NUM], te[L.CAT + L.BASE_NUM]])
    stats = M.hist_stats(pool, allx)
    both = pd.concat([df[L.BASE_NUM + L.CAT], te[L.BASE_NUM + L.CAT]])
    fit_idx = df.index[fit]
    sub = np.random.default_rng(M.SEED).choice(fit_idx, min(M.N_FIT, len(fit_idx)), replace=False)
    Xf = M.build_X(both, sub, stats); yf = df.y.loc[sub].values
    Xc = M.build_X(both, df.index[cal], stats); Xt = M.build_X(both, te.index, stats)
    P = {}
    for a in (M.QA, M.QB):
        m = M.train_q(Xf, yf, a); P[a] = (m.predict(Xc), m.predict(Xt)); print(f"q{a} done", flush=True)
    g_cal = df.lgs_company_nm[cal].astype(str).values; g_te = te.lgs_company_nm.astype(str).values
    calm = M.calibrate(g_cal, P[M.QA][0], P[M.QB][0], yc, fc, surv, *MARGIN)
    print("per-carrier (da, db):", {k: (round(v[0], 1), int(v[1])) for k, v in calm.items()})
    T = M.apply_cal(g_te, P[M.QA][1], P[M.QB][1], calm)
    # 测试集新服务商（若有）回退到 calib 池全体分位
    T = np.where(np.isfinite(T), T, np.nanpercentile(T, 95))
    T = np.clip(T, 1.0, None)
    # 承诺下限：不短于付款到入仓已经过去的小时数（入仓时就已知；短于它的承诺必然迟到）
    gap = te.issue_minus_pay_h.astype(float).fillna(0).values
    print(f"承诺短于已过时间、被上调到下限的票数：{int((T < gap).sum())}", flush=True)
    T = np.maximum(T, gap)
    out = pd.DataFrame({"pkg_no": te.pkg_no.values, "pred_hours": np.round(T, 3)})
    errs = check(out, te)
    if errs: raise SystemExit("格式检查失败：" + "；".join(errs))
    OUT.parent.mkdir(exist_ok=True); out.to_csv(OUT, index=False)
    print("格式检查通过 →", OUT)
    print(pd.DataFrame({"g": g_te, "T": T}).groupby("g").T.describe().round(1).to_string())
    print(f"mean T {T.mean():.2f}; total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
