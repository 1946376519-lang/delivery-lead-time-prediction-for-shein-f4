"""v2：(1) 在我们 3 折 + 队友窗口上对比；(2) 按服务商选缓冲——只用选择折(9.03/9.09)挑，9.15 为已重复评估的离线日期段。

结构同 12（最好配置）：fit 付款 < c−25 且 sign<c；calib 付款 ∈ [c−25, c−18)（删失感知）；val 完整标签。
队友方法对照：按服务商 max(P90, P97−24)，用 c 前已签收标签（即他们的截尾口径）。
预测缓存到 experiments/cache/（本机，派生数据，不外传）。
"""
import sys, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util, itertools, numpy as np, pandas as pd
import hashlib, json, os, tempfile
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


def cache_signature(df):
    """覆盖输入值、行顺序、代码、运行库和模型参数，旧缓存不能充当重训结果。"""
    h = hashlib.sha256()
    for script in ("12_lgb_cqr.py", "14_v2_windows.py", "f4lib.py", "margin_policy.py", "run_v2_backtest.py"):
        h.update(Path(__file__).with_name(script).read_bytes())
    settings = [M.N_FIT, M.ROUNDS, M.SEED, M.QA, M.QB, M.PARAMS,
                np.__version__, pd.__version__, M.lgb.__version__]
    h.update(json.dumps(settings, sort_keys=True).encode())
    h.update(pd.util.hash_pandas_object(df.index).values.tobytes())
    for col in df:
        v = df[col]
        h.update(json.dumps([col, str(v.dtype)]).encode())
        if isinstance(v.dtype, pd.CategoricalDtype):
            h.update(pd.util.hash_pandas_object(v.cat.categories).values.tobytes())
        h.update(pd.util.hash_pandas_object(v, index=False).values.tobytes())
    return h.hexdigest()


def get_window(df, name, c, vd, signature=None):
    signature = signature if signature is not None else cache_signature(df)
    f = CACHE / f"{c}_{vd}_{signature}.npz"
    fit, cal, val, yc, fc = L.fold_split(df, c, 18, 7, vd, fit_gap=25)
    ids = df.pkg_no[val].astype(str).to_numpy(dtype=str)
    if f.exists():
        with np.load(f, allow_pickle=True) as data:
            out = dict(data)
        if not np.array_equal(out["pkg_val"], ids):
            raise ValueError("预测缓存与当前包裹编号不符")
        return out
    pool = df[fit]
    stats = M.hist_stats(pool, df[cal | val])
    fi = df.index[fit]; sub = np.random.default_rng(M.SEED).choice(fi, min(M.N_FIT, len(fi)), replace=False)
    Xf = M.build_X(df, sub, M.training_hist_stats(pool, sub)); yf = df.y.loc[sub].values
    Xc = M.build_X(df, df.index[cal], stats); Xv = M.build_X(df, df.index[val], stats)
    out = dict(g_cal=df.lgs_company_nm[cal].astype(str).values, yc=yc, fc=fc,
               g_val=df.lgs_company_nm[val].astype(str).values, y_val=df.y[val].values,
               pkg_val=ids, elapsed_val=df.elapsed_hours[val].to_numpy())
    for a, tag in ((M.QA, "a"), (M.QB, "b")):
        m = M.train_q(Xf, yf, a); out[f"p{tag}_c"] = m.predict(Xc); out[f"p{tag}_v"] = m.predict(Xv)
    # 队友方法：按服务商 max(P90, P97−24)，c 前已签收（截尾）
    known = df[(df.sign_time < L.day(c)) & (df.pay_time < L.day(c))]
    q = known.groupby(known.lgs_company_nm.astype(str)).y.quantile([0.9, 0.97]).unstack()
    tm = np.maximum(q[0.9], q[0.97] - 24)
    out["T_tm"] = pd.Series(out["g_val"]).map(tm).values
    out["surv_k"] = np.array(list(M.surv_tables(pool).items()), dtype=object)
    with tempfile.NamedTemporaryFile(dir=CACHE, suffix=".npz", delete=False) as tmp:
        np.savez(tmp, **out)
    os.replace(tmp.name, f)
    return out


def carrier_cost(g, y, T, k, N, cnt):
    """服务商 k 对 A 的贡献：份额×(meanT−meany) + 该家罚分（ME 在 meanT>meany 时可加和分解）。"""
    i = g == k; yy, TT = y[i], T[i]
    r = (yy <= TT).mean(); s = ((yy - TT) > 24).mean()
    return (TT.sum() - yy.sum()) / N + 5 * max(0, (0.9 - r) * 100) + 5 * max(0, (s - 0.03) * 100)


def main():
    t0 = time.time(); df = L.load_train(); print(f"loaded {time.time()-t0:.0f}s", flush=True)
    W = {}
    signature = cache_signature(df)
    for name, c, vd in WINDOWS:
        t1 = time.time(); W[name] = get_window(df, name, c, vd, signature); print(f"{name} ready {time.time()-t1:.0f}s", flush=True)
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
                T = L.promise_with_floor(T, w["elapsed_val"])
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
            raw = T_for(name, mode)
            adjusted = int(np.count_nonzero(raw < w["elapsed_val"]))
            T = L.promise_with_floor(raw, w["elapsed_val"])
            violations = int(np.count_nonzero(T < w["elapsed_val"]))
            r = L.score(w["g_val"], w["y_val"], T)
            L.log(label, "24项入仓输入+18项历史统计", "v2 windows", r, name, f"floor_adjusted={adjusted} floor_violations={violations}")
            pc = L.per_carrier(w["g_val"], w["y_val"], T)
            rows.append(dict(window=name, scheme=label, **{k: round(float(v), 2) for k, v in r.items()},
                             min_ontime=round(pc.ontime.min(), 4), max_severe=round(pc.severe.max(), 4),
                             floor_adjusted=adjusted, floor_violations=violations))
            if name == HOLDOUT and mode == "pc":
                print("\n留出折 9.15 v2 各服务商：\n", pc.round(4).to_string())
    out = pd.DataFrame(rows); out.to_csv(L.ROOT / "experiments/14_results.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n严格版 A：\n", out.pivot_table(index="window", columns="scheme", values="A", sort=False).round(2).to_string())
    pd.Series({k: v for k, v in pick.items()}).to_json(L.ROOT / "experiments/14_margins.json")
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
