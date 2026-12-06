"""v2：(1) 在我们 3 折 + 队友窗口上对比；(2) 按服务商选缓冲——只用选择折(9.03/9.09)挑，9.15 留出只评一次。

结构同 12（最好配置）：fit 付款 < c−25 且 sign<c；calib 付款 ∈ [c−25, c−18)（删失感知）；val 完整标签。
队友方法对照：按服务商 max(P90, P97−24)，用 c 前已签收标签（即他们的截尾口径）。
预测缓存到 experiments/cache/（本机，派生数据，不外传）。
2026-12 起：缓存文件名带“数据 + 配置 + 代码”的指纹，换了训练数据或参数会自动重算，不会误用旧结果。
"""
import sys, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util, itertools, numpy as np, pandas as pd
import f4lib as L
spec = importlib.util.spec_from_file_location("m12", Path(__file__).with_name("12_lgb_cqr.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.N_FIT, M.ROUNDS = 1_000_000, 400
CACHE = L.ROOT / "experiments/cache"; CACHE.mkdir(parents=True, exist_ok=True)

WINDOWS = [  # 名称, c(=验证开始), 验证天数
    ("本组折1", "2026-09-03", 6), ("本组折2", "2026-09-09", 6), ("本组折3[留出]", "2026-09-15", 6),
    ("队友窗口8.31-9.08", "2026-08-31", 9), ("队友窗口9.03-9.11", "2026-09-03", 9),
    ("队友窗口9.09-9.17", "2026-09-09", 9), ("队友窗口9.12-9.20", "2026-09-12", 9),
]
SELECT, HOLDOUT = ["本组折1", "本组折2"], "本组折3[留出]"
GRID_ON, GRID_SV = [0.0, 0.01, 0.02, 0.03], [0.0, 0.005, 0.01, 0.015, 0.02]


CODE_FILES = ["f4lib.py", "12_lgb_cqr.py", "14_v2_windows.py"]


def cache_key(df, c, vd):
    """本窗口缓存的指纹 = 会用到的全部数据行（付款早于评分段结束，含训练池、校准池、评分段，全部列）
    + 训练配置（抽样票数、轮数、LightGBM 参数、种子、分位点、版本）+ 相关代码文件内容。
    任何一项变了，指纹就变，程序自动重算；指纹相同才复用旧结果。"""
    import lightgbm
    rows = (df.pay_time < L.day(c) + pd.Timedelta(days=vd)).values
    here = Path(__file__).resolve().parent
    code = [(n, (here / n).read_bytes()) for n in CODE_FILES]
    cfg = dict(N_FIT=M.N_FIT, ROUNDS=M.ROUNDS, PARAMS=M.PARAMS, SEED=M.SEED, QA=M.QA, QB=M.QB,
               lgb=lightgbm.__version__, c=c, vd=vd)
    return L.fingerprint(df, rows, (cfg, code))


def get_window(df, name, c, vd):
    key = cache_key(df, c, vd)
    f = CACHE / f"{c}_{vd}_{key}.npz"
    if f.exists():
        print(f"  {name}: 数据和配置都没变（指纹 {key}），复用缓存", flush=True)
        return dict(np.load(f, allow_pickle=True))
    print(f"  {name}: 没有匹配的缓存（指纹 {key}），重新训练", flush=True)
    fit, cal, val, yc, fc = L.fold_split(df, c, 18, 7, vd, fit_gap=25)
    pool = df[fit]
    stats = M.hist_stats(pool, df[fit | cal | val])
    fi = df.index[fit]; sub = np.random.default_rng(M.SEED).choice(fi, min(M.N_FIT, len(fi)), replace=False)
    Xf = M.build_X(df, sub, stats); yf = df.y.loc[sub].values
    Xc = M.build_X(df, df.index[cal], stats); Xv = M.build_X(df, df.index[val], stats)
    out = dict(g_cal=df.lgs_company_nm[cal].astype(str).values, yc=yc, fc=fc,
               g_val=df.lgs_company_nm[val].astype(str).values, y_val=df.y[val].values)
    for a, tag in ((M.QA, "a"), (M.QB, "b")):
        m = M.train_q(Xf, yf, a); out[f"p{tag}_c"] = m.predict(Xc); out[f"p{tag}_v"] = m.predict(Xv)
    # 队友方法：按服务商 max(P90, P97−24)，c 前已签收（截尾）
    known = df[(df.sign_time < L.day(c)) & (df.pay_time < L.day(c))]
    q = known.groupby(known.lgs_company_nm.astype(str)).y.quantile([0.9, 0.97]).unstack()
    tm = np.maximum(q[0.9], q[0.97] - 24)
    out["T_tm"] = pd.Series(out["g_val"]).map(tm).values
    out["surv_k"] = np.array(list(M.surv_tables(pool).items()), dtype=object)
    np.savez(f, **out)
    return out


def carrier_cost(g, y, T, k, N, cnt):
    """服务商 k 对 A 的贡献：份额×(meanT−meany) + 该家罚分（ME 在 meanT>meany 时可加和分解）。"""
    i = g == k; yy, TT = y[i], T[i]
    r = (yy <= TT).mean(); s = ((yy - TT) > 24).mean()
    return (TT.sum() - yy.sum()) / N + 5 * max(0, (0.9 - r) * 100) + 5 * max(0, (s - 0.03) * 100)


def main():
    t0 = time.time(); df = L.load_train(); print(f"loaded {time.time()-t0:.0f}s", flush=True)
    W = {}
    for name, c, vd in WINDOWS:
        t1 = time.time(); W[name] = get_window(df, name, c, vd); print(f"{name} ready {time.time()-t1:.0f}s", flush=True)
    del df
    rows = []
    # 每窗口、每服务商、每组缓冲 → 校准量（缓存计算）
    calcache = {}
    for name, w in W.items():
        surv = dict(w["surv_k"].tolist())
        for mo, ms in itertools.product(GRID_ON, GRID_SV):
            calcache[(name, mo, ms)] = M.calibrate(w["g_cal"], w["pa_c"], w["pb_c"], w["yc"], w["fc"], surv, mo, ms)
        print(f"calibrated {name} {time.time()-t0:.0f}s", flush=True)
    carriers = sorted(set(W[SELECT[0]]["g_val"]))
    # 按服务商选缓冲：选择折上该家贡献之和最小
    pick = {}
    for k in carriers:
        best = None
        for mo, ms in itertools.product(GRID_ON, GRID_SV):
            cost = 0
            for name in SELECT:
                w = W[name]; T = M.apply_cal(w["g_val"], w["pa_v"], w["pb_v"], calcache[(name, mo, ms)])
                cost += carrier_cost(w["g_val"], w["y_val"], T, k, len(T), None)
            if best is None or cost < best[0]: best = (cost, mo, ms)
        pick[k] = best[1:]
    print("按服务商选定缓冲 (准时+, 严重−):", pick)

    def T_for(name, mode):
        w = W[name]
        if mode == "tm": return w["T_tm"]
        if mode == "raw": return np.maximum(w["pa_v"], w["pb_v"] - 24)
        if mode == "m2": return M.apply_cal(w["g_val"], w["pa_v"], w["pb_v"], calcache[(name, 0.02, 0.01)])
        cal = {k: calcache[(name, *pick[k])][k] for k in carriers}
        return M.apply_cal(w["g_val"], w["pa_v"], w["pb_v"], cal)
    MODES = {"tm": "队友方法 按服务商max(P90,P97-24) [c前已签收]", "raw": "LGB 未校准",
             "m2": "v1: LGB+CQR 统一缓冲2pp/1pp", "pc": "v2: LGB+CQR 按服务商缓冲(选自折1/2)"}
    for name, w in W.items():
        for mode, label in MODES.items():
            T = T_for(name, mode); r = L.score(w["g_val"], w["y_val"], T)
            L.log(label, "23列+历史统计", "v2 windows", r, name)
            pc = L.per_carrier(w["g_val"], w["y_val"], T)
            rows.append(dict(window=name, scheme=label, **{k: round(float(v), 2) for k, v in r.items()},
                             min_ontime=round(pc.ontime.min(), 4), max_severe=round(pc.severe.max(), 4)))
            if name == HOLDOUT and mode == "pc":
                print("\n留出折 9.15 v2 各服务商：\n", pc.round(4).to_string())
    out = pd.DataFrame(rows); out.to_csv(L.ROOT / "experiments/14_results.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n严格版 A：\n", out.pivot_table(index="window", columns="scheme", values="A", sort=False).round(2).to_string())
    pd.Series({k: v for k, v in pick.items()}).to_json(L.ROOT / "experiments/14_margins.json")
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
