"""全量重训并生成 submissions/submission_v1.csv。

与回测完全相同的时间结构（c = 2026-09-21 = 测试集首个付款日）：
  fit 池：付款 < c−FIT_GAP 天；calib 池：付款 ∈ [c−MATURE−CALIB, c−MATURE)；校准缓冲 = 回测选定的 MARGIN。
在 c 前已经入仓的校准包裹中，保留尚未签收的包裹并按删失感知处理。
用法：python -I scripts/13_final_submit.py v2 （先运行 run_v2_backtest.py 生成带截止日期的前向余量）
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
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1"
OUT = L.ROOT / f"submissions/submission_{VERSION}.csv"


def submission_margin(df, version):
    if version == "v1":
        return (0.02, 0.01)
    if version != "v2":
        raise ValueError("版本须为 v1 或 v2")
    import margin_policy
    spec = importlib.util.spec_from_file_location("margin_training", Path(__file__).with_name("14_v2_windows.py"))
    selection = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selection)
    pick, used = margin_policy.load_forward(L.ROOT / "experiments/v2_forward_margins.json", C,
                                            selection.cache_signature(df))
    # 使用与挑选余量时相同的训练规模。两次拟合仍分别只使用各自日期允许的样本。
    M.N_FIT, M.ROUNDS = selection.M.N_FIT, selection.M.ROUNDS
    print("截至提交日期可用于选余量的完整历史批次：", used or "无，使用预先固定的 92% / 2%")
    return ({k: v[0] for k, v in pick.items()}, {k: v[1] for k, v in pick.items()})


def check(sub, test, expected_count=911_415):
    """官方 tools/score.py 的格式检查逻辑。"""
    errs = []
    if list(sub.columns) != ["pkg_no", "pred_hours"]: return ["列名须为 pkg_no,pred_hours"]
    if sub.pkg_no.duplicated().any(): errs.append("pkg_no 有重复")
    if set(sub.pkg_no) != set(test.pkg_no): errs.append("pkg_no 集合与测试集不一致")
    v = pd.to_numeric(sub.pred_hours, errors="coerce")
    if not (np.isfinite(v) & (v > 0)).all(): errs.append("pred_hours 须为有限正数")
    if len(sub) != expected_count: errs.append(f"行数 {len(sub)} ≠ {expected_count:,}")
    if not errs:
        elapsed = sub.pkg_no.map(test.set_index("pkg_no").elapsed_hours)
        count = int((v < elapsed).sum())
        if count: errs.append(f"{count} 票承诺短于付款到入仓已过时长")
    return errs


def main():
    t0 = time.time()
    df = L.load_train(); te = L.load_test()
    margin = submission_margin(df, VERSION)
    for c in L.CAT:  # 测试集类别对齐到训练集（新编码 → NaN，LightGBM 当缺失处理；历史统计按层级回退）
        cats = df[c].cat.categories.union(te[c].cat.categories)
        df[c] = df[c].cat.set_categories(cats); te[c] = te[c].cat.set_categories(cats)
    fit, cal, _, yc, fc = L.fold_split(df, C, MATURE, CALIB, fit_gap=FIT_GAP)
    pool = df[fit]; surv = M.surv_tables(pool)
    print(f"fit {fit.sum():,} calib {cal.sum():,} test {len(te):,}", flush=True)
    te.index = te.index + len(df)
    allx = pd.concat([df.loc[cal, L.CAT + L.BASE_NUM], te[L.CAT + L.BASE_NUM]])
    stats = M.hist_stats(pool, allx)
    both = pd.concat([df[L.BASE_NUM + L.CAT], te[L.BASE_NUM + L.CAT]])
    fit_idx = df.index[fit]
    sub = np.random.default_rng(M.SEED).choice(fit_idx, min(M.N_FIT, len(fit_idx)), replace=False)
    Xf = M.build_X(both, sub, M.training_hist_stats(pool, sub)); yf = df.y.loc[sub].values
    Xc = M.build_X(both, df.index[cal], stats); Xt = M.build_X(both, te.index, stats)
    P = {}
    for a in (M.QA, M.QB):
        m = M.train_q(Xf, yf, a); P[a] = (m.predict(Xc), m.predict(Xt)); print(f"q{a} done", flush=True)
    g_cal = df.lgs_company_nm[cal].astype(str).values; g_te = te.lgs_company_nm.astype(str).values
    calm = M.calibrate(g_cal, P[M.QA][0], P[M.QB][0], yc, fc, surv, *margin)
    print("per-carrier (da, db):", {k: (round(v[0], 1), int(v[1])) for k, v in calm.items()})
    T = M.apply_cal(g_te, P[M.QA][1], P[M.QB][1], calm)
    # 测试集新服务商（若有）回退到 calib 池全体分位
    T = np.where(np.isfinite(T), T, np.nanpercentile(T, 95))
    T = np.clip(T, 1.0, None)
    # 承诺下限：不短于付款到入仓已经过去的小时数（入仓时就已知；短于它的承诺必然迟到）
    gap = te.elapsed_hours.to_numpy()
    print(f"承诺短于已过时间、被上调到下限的票数：{int((T < gap).sum())}", flush=True)
    T = L.promise_with_floor(T, gap, decimals=3)
    out = pd.DataFrame({"pkg_no": te.pkg_no.values, "pred_hours": T})
    errs = check(out, te)
    if errs: raise SystemExit("格式检查失败：" + "；".join(errs))
    OUT.parent.mkdir(exist_ok=True)
    temp = OUT.with_suffix(".tmp.csv")
    out.to_csv(temp, index=False, float_format="%.3f")
    reopened = pd.read_csv(temp, dtype={"pkg_no": te.pkg_no.dtype}, float_precision="round_trip")
    errs = check(reopened, te)
    if errs: raise SystemExit("导出后检查失败：" + "；".join(errs))
    temp.replace(OUT)
    print("导出后逐票复核通过，短于已过时长的票数为 0 →", OUT)
    print(pd.DataFrame({"g": g_te, "T": T}).groupby("g").T.describe().round(1).to_string())
    print(f"mean T {T.mean():.2f}; total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
