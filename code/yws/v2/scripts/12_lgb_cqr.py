"""多折回测：分组分位数基线 vs LightGBM 双分位数 + 按服务商 CQR 校准。

用法：python -I scripts/12_lgb_cqr.py [--smoke]
每折 c：fit 池（付款 < c−25d，sign<c）训练 + 算历史统计；calib 池（付款 ∈ [c−25d, c−18d)，未签收→inf）校准；
val（付款 ∈ [c, c+6d)，完整标签）评分。结果写入 experiments/log.csv 与 experiments/12_results.csv。
"""
import sys, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, lightgbm as lgb
import f4lib as L

SMOKE = "--smoke" in sys.argv
SEED = 20261118
N_FIT = 200_000 if SMOKE else 1_500_000
ROUNDS = 60 if SMOKE else 600
QA, QB = 0.94, 0.985
PARAMS = dict(learning_rate=0.05, num_leaves=127, min_data_in_leaf=300, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, cat_smooth=20, max_cat_threshold=64,
              max_bin=255, num_threads=10, seed=SEED, deterministic=True, force_col_wise=True, verbose=-1)
LEVELS = [["lgs_company_nm", "shpp_chnl", "shpp_prvn_nm"], ["lgs_company_nm", "shpp_chnl"], ["lgs_company_nm"]]
SIDE = [["lgs_company_nm", "shpp_city_nm"], ["lgs_company_nm", "zip3"], ["lgs_company_nm", "shpp_chnl", "issue_dow"]]
HISTORY_QUANTILES = {"y": [0.5, 0.9, 0.97], "st_a": [0.5, 0.9], "st_b": [0.5, 0.9, 0.97]}


def hist_stats(pool, target):
    """服务商×渠道×州 的 y / 环节 分位数（分层回退）+ 城市、邮编前三位、流入星期辅助统计。只用 pool（切分前已签收）。"""
    out = pd.DataFrame(index=target.index)
    vals = {}
    for keys in LEVELS:
        gb = pool.groupby(keys, observed=True)
        st = pd.DataFrame({"n": gb.size()})
        for col, qs in HISTORY_QUANTILES.items():
            q = gb[col].quantile(qs).unstack()
            for qq in qs:
                st[f"h_{col}_q{int(qq*100)}"] = q[qq]
        st = st[st.n >= 200].reset_index()
        m = target[keys].merge(st, on=keys, how="left")
        m.index = target.index
        for c in st.columns:
            if c in keys: continue
            vals[c] = m[c] if c not in vals else vals[c].fillna(m[c])
        if keys is LEVELS[0]:
            out["h_n_fine"] = m["n"]
    for c, v in vals.items():
        if c != "n": out[c] = v.astype("float32")
    for keys in SIDE:
        tag = keys[-1]
        gb = pool.groupby(keys, observed=True).y
        st = pd.DataFrame({"n": gb.size(), "q50": gb.quantile(0.5), "q90": gb.quantile(0.9)})
        st = st[st.n >= 50].reset_index()
        m = target[keys].merge(st, on=keys, how="left"); m.index = target.index
        out[f"s_{tag}_q50"] = m.q50.astype("float32"); out[f"s_{tag}_q90"] = m.q90.astype("float32")
        out[f"s_{tag}_n"] = m.n.astype("float32")
    return out


def _groups_without_self(pool, keys, positions):
    # Reserve code zero for rows with a missing group key (as in groupby/dropna).
    codes = pool.groupby(keys, observed=True, sort=False).ngroup().fillna(-1).to_numpy(dtype=np.intp) + 1
    sizes = np.bincount(codes)
    starts = np.cumsum(sizes) - sizes
    counts = sizes[codes[positions]] - 1
    counts[codes[positions] == 0] = 0
    return codes, starts, counts


def _quantiles_without_self(values, codes, starts, positions, eligible, quantiles):
    """Linear quantiles after deleting each target's own observation from its group."""
    observed = ~np.isnan(values)
    own_codes = codes[positions]
    remaining = np.bincount(codes[observed], minlength=len(starts))[own_codes] - observed[positions]
    active = np.flatnonzero(eligible & (remaining > 0))
    rows = positions[active]
    # Sort once per measurement and grouping. NaNs sort after every observed value.
    order = np.lexsort((values, codes))
    ordered = values[order]
    rank = np.empty(len(order), dtype=np.intp)
    rank[order] = np.arange(len(order))
    own_rank = rank[rows]
    start = starts[codes[rows]]
    for q in quantiles:
        location = (remaining[active] - 1) * q
        lower = np.floor(location).astype(np.intp)
        fraction = location - lower
        lo = start + lower
        hi = start + np.ceil(location).astype(np.intp)
        # Translate ranks in the shortened group back into the original sorted array.
        lo += lo >= own_rank
        hi += hi >= own_rank
        result = np.full(len(positions), np.nan, dtype=np.float32)
        result[active] = ordered[lo] + fraction * (ordered[hi] - ordered[lo])
        yield q, result


def training_hist_stats(pool, training_index):
    """Calculate the existing 18 features from all other signed historical parcels."""
    index = pd.Index(training_index)
    positions = pool.index.get_indexer(index)
    if (positions < 0).any() or not index.is_unique:
        raise ValueError("Training parcels must identify distinct rows in the history pool")
    columns = {}
    for level, keys in enumerate(LEVELS):
        codes, starts, counts = _groups_without_self(pool, keys, positions)
        eligible = counts >= 200
        if level == 0:
            columns["h_n_fine"] = np.where(eligible, counts, np.nan)
        for col, quantiles in HISTORY_QUANTILES.items():
            for q, values in _quantiles_without_self(pool[col].to_numpy(dtype=float), codes, starts,
                                                     positions, eligible, quantiles):
                name = f"h_{col}_q{int(q*100)}"
                if level == 0:
                    columns[name] = values
                else:
                    np.copyto(columns[name], values, where=np.isnan(columns[name]))
    for keys in SIDE:
        tag = keys[-1]
        codes, starts, counts = _groups_without_self(pool, keys, positions)
        eligible = counts >= 50
        for q, values in _quantiles_without_self(pool.y.to_numpy(dtype=float), codes, starts,
                                                 positions, eligible, (0.5, 0.9)):
            columns[f"s_{tag}_q{int(q*100)}"] = values
        columns[f"s_{tag}_n"] = np.where(eligible, counts, np.nan).astype("float32")
    return pd.DataFrame(columns, index=index)


FEATS = L.BASE_NUM + L.CAT


def build_X(df, idx, stats):
    X = df.loc[idx, FEATS].copy()
    for c in stats.columns: X[c] = stats.loc[idx, c].values
    return X


def train_q(X, y, alpha):
    ds = lgb.Dataset(X, y, categorical_feature=L.CAT, free_raw_data=True)
    return lgb.train({**PARAMS, "objective": "quantile", "alpha": alpha}, ds, ROUNDS)


def surv_tables(pool):
    return {k: np.sort(v.values) for k, v in pool.groupby(pool.lgs_company_nm.astype(str)).y}


def _S(sy, t):
    return 1.0 - np.searchsorted(sy, t, side="right") / len(sy)


def calibrate(g, qa, qb, y, f, surv, m_on, m_sv, grid=np.arange(-80, 161, 6), cap=80_000):
    """每家服务商：在 T = max(qa+da, qb−24+db) 上搜 (da, db)，使校准池（删失感知）准时率 ≥ 0.90+m_on、
    严重 ≤ 0.03−m_sv，且 mean T 最小。未签收包裹（y=inf，随访 f）：T ≤ f 时必然迟到，否则迟到概率 = S(T)/S(f)。"""
    res = {}
    for k in pd.unique(g):
        i = np.flatnonzero(g == k)
        if len(i) > cap: i = np.random.default_rng(SEED).choice(i, cap, replace=False)
        a, b, yy, ff = qa[i], qb[i], y[i], f[i]
        cen = np.isinf(yy); sy = surv[k]; Sf = np.maximum(_S(sy, ff[cen]), 1e-4)
        mo = m_on[k] if isinstance(m_on, dict) else m_on; ms = m_sv[k] if isinstance(m_sv, dict) else m_sv
        def rates(T):
            late = (yy > T).astype(float); sev = ((yy - T) > 24).astype(float)
            if cen.any():
                Tc = T[cen]; fc = ff[cen]
                late[cen] = np.where(Tc <= fc, 1.0, np.minimum(1, _S(sy, Tc) / Sf))
                sev[cen] = np.where(Tc + 24 <= fc, 1.0, np.minimum(1, _S(sy, Tc + 24) / Sf))
            return 1 - late.mean(), sev.mean()
        best = None
        for db in grid:
            bb = b - 24 + db
            lo, hi = -200.0, 600.0
            for _ in range(17):
                da = (lo + hi) / 2; r, sv = rates(np.maximum(a + da, bb))
                lo, hi = (lo, da) if (r >= 0.90 + mo and sv <= 0.03 - ms) else (da, hi)
            T = np.maximum(a + hi, bb)
            # If no bisection trial passed, hi is still the original upper bound.
            # It can be infeasible, or be the only feasible endpoint in the interval.
            if hi == 600.0:
                r, sv = rates(T)
                if not (r >= 0.90 + mo and sv <= 0.03 - ms):
                    continue
            if best is None or T.mean() < best[0]:
                best = (T.mean(), hi, db)
        if best is None:
            raise ValueError(f"物流商 {k} 在本轮校准网格内无可行解，要求准时率 ≥ {0.90 + mo:.4%}，严重超时率 ≤ {0.03 - ms:.4%}")
        res[k] = best[1:]
    return res


def apply_cal(g, qa, qb, cal):
    da = pd.Series(g).map({k: v[0] for k, v in cal.items()}).values
    db = pd.Series(g).map({k: v[1] for k, v in cal.items()}).values
    return np.maximum(qa + da, qb - 24 + db)


def group_quant(pool, target, q, min_n=300):
    T = pd.Series(np.nan, index=target.index)
    for keys in LEVELS:
        st = pool.groupby(keys, observed=True).y.agg(n="size", v=lambda s: s.quantile(q))
        st = st[st.n >= min_n].reset_index()
        m = target[keys].merge(st, on=keys, how="left")["v"]; m.index = target.index
        T = T.fillna(m)
    return T.fillna(pool.y.quantile(q)).values


MARGINS = {"m0 (0/0)": (0.0, 0.0), "m1 (1pp/0.5pp)": (0.01, 0.005), "m2 (2pp/1pp)": (0.02, 0.01)}


def size_margin(g_cal, base_on, base_sv):
    """小服务商多留缓冲：+1.645×抽样标准误（按校准池规模）。"""
    n = pd.Series(g_cal).value_counts()
    return ({k: base_on + 1.645 * np.sqrt(0.09 / v) for k, v in n.items()},
            {k: base_sv + 1.645 * np.sqrt(0.0291 / v) for k, v in n.items()})


CAL_WINDOWS = {"calib[c-25,c-18)": (18, 7), "calib[c-14,c-7)": (7, 7), "calib[c-10,c-3)": (3, 7)}


def main():
    t0 = time.time()
    df = L.load_train(); print(f"loaded {len(df):,} in {time.time()-t0:.0f}s", flush=True)
    rows = []
    folds = L.FOLDS[-1:] if SMOKE else L.FOLDS
    for c in folds:
        fit, _, val, _, _ = L.fold_split(df, c, fit_gap=25)
        pool = df[fit]; surv = surv_tables(pool)
        print(f"\n== fold {c}: fit {fit.sum():,} val {val.sum():,}", flush=True)
        g_val = df.lgs_company_nm[val].astype(str).values; y_val = df.y[val].values
        elapsed_val = df.elapsed_hours[val].to_numpy()
        def rep(name, T, feats="", params="", note="", show=False):
            adjusted = int(np.count_nonzero(T < elapsed_val))
            T = L.promise_with_floor(T, elapsed_val)
            violations = int(np.count_nonzero(T < elapsed_val))
            r = L.score(g_val, y_val, T)
            L.log(name, feats, params, r, c, f"{note} floor_adjusted={adjusted} floor_violations={violations}".strip())
            pc = L.per_carrier(g_val, y_val, T)
            rows.append(dict(fold=c, scheme=name, **{k: round(float(v), 3) for k, v in r.items()},
                             meanT=round(float(np.mean(T)), 2), min_ontime=round(pc.ontime.min(), 4), max_severe=round(pc.severe.max(), 4),
                             floor_adjusted=adjusted, floor_violations=violations))
            print(f"  {name:62s} ME {r['ME']:7.2f} on {r['pen_ontime']:6.2f} sev {r['pen_severe']:6.2f} A {r['A']:7.2f}", flush=True)
            if show: print(pc.round(4).to_string())
            return pc
        known = df[(df.sign_time < L.day(c)) & (df.pay_time < L.day(c))]
        tv = df[val]
        rep("BL max(Q.94,Q.985-24) 分组 [sign<c 全部]", np.maximum(group_quant(known, tv, .94), group_quant(known, tv, .985) - 24), "carrier×chnl×prov")
        need = val.copy()
        cal_masks = {}
        for wn, (md, cd) in CAL_WINDOWS.items():
            _, cm, _, yc, fc = L.fold_split(df, c, md, cd)
            cal_masks[wn] = (cm, yc, fc); need |= cm
        stats = hist_stats(pool, df[need])
        fit_idx = df.index[fit]
        sub = np.random.default_rng(SEED).choice(fit_idx, min(N_FIT, len(fit_idx)), replace=False)
        Xf = build_X(df, sub, training_hist_stats(pool, sub)); yf = df.y.loc[sub].values
        Xv = build_X(df, df.index[val], stats)
        models = {}
        for alpha in (QA, QB):
            t1 = time.time(); models[alpha] = train_q(Xf, yf, alpha)
            print(f"  LGB q{alpha} trained {time.time()-t1:.0f}s", flush=True)
        imp = pd.Series(models[QB].feature_importance("gain"), Xf.columns).sort_values(ascending=False)
        print("  top features:", ", ".join(imp.index[:12]))
        pa_v, pb_v = models[QA].predict(Xv), models[QB].predict(Xv)
        ga_v, gb_v = group_quant(pool, tv, QA), group_quant(pool, tv, QB)
        rep("LGB raw max(Q.94,Q.985-24)", np.maximum(pa_v, pb_v - 24), "24项入仓输入+18项历史统计", f"r{ROUNDS}")
        # oracle：直接在验证集上校准（仅诊断，不可用于选择）
        f_inf = np.full(len(y_val), np.inf)
        rep("[诊断] BL分组 + 验证集oracle校准", apply_cal(g_val, ga_v, gb_v, calibrate(g_val, ga_v, gb_v, y_val, f_inf, surv, 0, 0)), note="oracle")
        rep("[诊断] LGB + 验证集oracle校准", apply_cal(g_val, pa_v, pb_v, calibrate(g_val, pa_v, pb_v, y_val, f_inf, surv, 0, 0)), note="oracle")
        for wn, (cm, yc, fc) in cal_masks.items():
            g_cal = df.lgs_company_nm[cm].astype(str).values
            Xc = build_X(df, df.index[cm], stats); pa_c, pb_c = models[QA].predict(Xc), models[QB].predict(Xc)
            tc = df[cm]; ga_c, gb_c = group_quant(pool, tc, QA), group_quant(pool, tc, QB)
            print(f"  -- {wn}: n {cm.sum():,} unsigned {np.isinf(yc).mean():.3f}")
            for mname, (mo, ms) in MARGINS.items():
                rep(f"BL分组 + 服务商校准 {wn} {mname}", apply_cal(g_val, ga_v, gb_v, calibrate(g_cal, ga_c, gb_c, yc, fc, surv, mo, ms)), "carrier×chnl×prov", mname)
                rep(f"LGB + 服务商CQR {wn} {mname}", apply_cal(g_val, pa_v, pb_v, calibrate(g_cal, pa_c, pb_c, yc, fc, surv, mo, ms)), "24项入仓输入+18项历史统计", mname,
                    show=(mname.startswith("m1") and wn.startswith("calib[c-14")))
    out = pd.DataFrame(rows)
    out.to_csv(L.ROOT / f"experiments/12_results{'_smoke' if SMOKE else ''}.csv", index=False)
    piv = out.pivot_table(index="scheme", columns="fold", values="A", sort=False)
    piv["mean"] = piv.mean(1)
    pd.set_option("display.width", 250)
    print("\n严格版 A：\n", piv.round(2).to_string())
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
