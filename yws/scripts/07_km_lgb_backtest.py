"""KM 基线 + KM 校准的 LightGBM 回测（队友 5 个窗口，评分包裹与队友完全相同）。

时间规则（截止 c = 评分开始日；官方第六节：训练侧只用 c 之前已签收的标签）
  拟合池：付款 < 校准开始日 cs，入仓 < c；已签收(s<c)为事件，未签收为右删失（删失时长 = c − pay）
  校准池：付款 ∈ [cs, cs+5天)（与队友同一批付款），入仓 < c；未签收的残差同样作右删失
  评分池：付款 ∈ [c, 评分结束)，完整标签
方案
  KM基线      ：按物流商 KM 估计 max(Q90, Q97−24)，数据 = 付款且入仓 < c 的全部包裹
  校准方式（每个模型都试）：5天校准池 截尾经验(队友口径) / KM / IPCW；宽校准池 KM；拟合池留出(未抽中训练、校准开始日前10天付款) IPCW
  模型：LGB-P90（只用已签收）、LGB-P90(IPCW训练)、LGB-P50(IPCW训练)；最终承诺 = 预测 + 按物流商 max(残差Q90, 残差Q97−24)
用法：python -I scripts/07_km_lgb_backtest.py [--smoke]
输出：audit/07_km_lgb.txt、audit/07_km_lgb_scores.csv
"""
import sys, time, json, hashlib
import duckdb, numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/parquet/train_202608_0920.parquet"
SMOKE = "--smoke" in sys.argv
SEED = 20261118
N_FIT = 100_000 if SMOKE else 800_000
ROUNDS = 30 if SMOKE else 300
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.9,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, cat_smooth=20, max_cat_threshold=64,
              num_threads=8, seed=SEED, deterministic=True, force_col_wise=True, verbose=-1)
WIN = [  # id, val_start(=c), val_end_excl, cal_start, cal_end_excl
    ("原窗口1", "2026-08-25", "2026-09-03", "2026-08-11", "2026-08-16"),
    ("原窗口2", "2026-09-03", "2026-09-12", "2026-08-20", "2026-08-25"),
    ("平移窗口1", "2026-08-31", "2026-09-09", "2026-08-17", "2026-08-22"),
    ("平移窗口2", "2026-09-09", "2026-09-18", "2026-08-26", "2026-08-31"),
    ("原窗口3", "2026-09-12", "2026-09-21", "2026-08-29", "2026-09-03"),
]
if SMOKE:
    WIN = WIN[-1:]
TM_OLD = {"原窗口1": 1679.2988, "原窗口2": 295.9304, "平移窗口1": 609.8112, "平移窗口2": 200.7116, "原窗口3": 201.3783}
TM_LGB = {"原窗口1": 474.6417, "原窗口2": 577.4400, "平移窗口1": 763.7985, "平移窗口2": 585.5429, "原窗口3": 376.2303}

CAT = ["stk_cate_tp_nm", "shpp_chnl", "lgs_company_nm", "start_airport_cd", "end_airport_cd", "mode_category",
       "operation_type", "route_cat", "shpp_prvn_nm", "shpp_city_nm", "sale_area", "combine_flag", "combine_type",
       "business_tp"]
NUM = ["pay_hour", "pay_dow", "issue_hour", "issue_dow", "issue_minus_pay_h", "send_country_present",
       "pkg_goods_cnt", "weight"]
FEATS = NUM + CAT  # 22 个，与队友主模型同一组信息

con = duckdb.connect(); con.execute("PRAGMA threads=8")
t0 = time.time()
df = con.execute(f"""
SELECT lgs_company_nm AS g, pay_time p, issue_time i, sign_time s, y_total_hours y,
       hour(pay_time) pay_hour, dayofweek(pay_time) pay_dow, hour(issue_time) issue_hour, dayofweek(issue_time) issue_dow,
       date_diff('second', pay_time, issue_time)/3600.0 issue_minus_pay_h,
       CAST(send_country_nm IS NOT NULL AS INT) send_country_present, pkg_goods_cnt, weight,
       {", ".join(CAT)}
FROM '{P}'""").df()
for c in CAT:
    df[c] = df[c].astype("category")
print(f"loaded {len(df):,} rows in {time.time()-t0:.0f}s", flush=True)


def score(g, y, T):
    if not np.isfinite(T).all():   # 某物流商分位数不可估计 → 整个方案记为无法评分，不静默回退
        return dict(ME=np.nan, pen_on=np.nan, pen_sev=np.nan, A=np.nan, meanT=np.nan, min_ontime=np.nan, max_severe=np.nan)
    d = pd.DataFrame({"g": g, "y": y, "T": T}); me = abs(d["T"].mean() - d.y.mean())
    r = (d.y <= d["T"]).groupby(d.g).mean(); s = ((d.y - d["T"]) > 24).groupby(d.g).mean()
    on = 5 * np.maximum(0, (0.90 - r) * 100).sum(); sv = 5 * np.maximum(0, (s - 0.03) * 100).sum()
    return dict(ME=me, pen_on=on, pen_sev=sv, A=me + on + sv, meanT=d["T"].mean(),
                min_ontime=r.min(), max_severe=s.max())


def km_q(t, e, ps):
    """右删失 KM 分位数；曲线到不了 p 时返回 NaN。e=1 事件，0 删失。"""
    o = np.argsort(t, kind="stable"); t, e = t[o], e[o]
    F = 1 - np.cumprod(1 - e / (len(t) - np.arange(len(t))))
    k = np.searchsorted(F, ps, side="left")
    return np.where(k < len(t), t[np.minimum(k, len(t) - 1)], np.nan)


def dual_by_group(g, t, e, glob_fallback=True, min_n=50):
    """按物流商 KM 求 max(Q90, Q97−24)；样本少或不可估计时回退全体。"""
    out = {}
    gq = km_q(t, e, [0.90, 0.97]); gv = np.maximum(gq[0], gq[1] - 24)  # np.maximum 传递 NaN；内置 max(x, nan) 会静默返回 x
    for k, idx in pd.Series(np.arange(len(g))).groupby(g, observed=True).indices.items():
        q = km_q(t[idx], e[idx], [0.90, 0.97]) if len(idx) >= min_n else [np.nan, np.nan]
        v = np.maximum(q[0], q[1] - 24)
        out[k] = v if np.isfinite(v) else (gv if glob_fallback else np.nan)
    return out, gv


def wq(x, w, p):
    o = np.argsort(x, kind="stable"); x, w = x[o], w[o]
    cw = np.cumsum(w) / w.sum()
    return x[min(np.searchsorted(cw, p, side="left"), len(x) - 1)]


def ipcw_dual(g, ev, y, cens, pred, min_n=50):
    """IPCW 加权残差分位数。随访 C = c − pay（所有包裹已知）；已签收包裹权重 1/P(C > y)。
    S_C 按物流商估计；随访覆盖不到的尾部无法识别（权重为 inf 的包裹剔除并计数）。"""
    out = {}
    def one(idx):
        C = np.sort(cens[idx]); e = idx[ev[idx]]
        sc = 1 - np.searchsorted(C, y[e], side="right") / len(C)
        ok = sc > 0
        r, w = y[e][ok] - pred[e][ok], 1 / sc[ok]
        return max(wq(r, w, 0.90), wq(r, w, 0.97) - 24)
    allidx = np.arange(len(g)); gv = one(allidx)
    for k, idx in pd.Series(allidx).groupby(g, observed=True).indices.items():
        out[k] = one(idx) if ev[idx].sum() >= min_n else gv
    return out


def emp_dual_by_group(g, r, min_n=50):
    out = {}
    gv = max(np.quantile(r, .9, method="inverted_cdf"), np.quantile(r, .97, method="inverted_cdf") - 24)
    for k, idx in pd.Series(np.arange(len(g))).groupby(g, observed=True).indices.items():
        out[k] = max(np.quantile(r[idx], .9, method="inverted_cdf"), np.quantile(r[idx], .97, method="inverted_cdf") - 24) \
            if len(idx) >= min_n else gv
    return out, gv



rows, checks = [], []
for wid, vs, ve, cs, ce in WIN:
    c, cs_, ce_, ve_ = map(pd.Timestamp, (vs, cs, ce, ve))
    tw = time.time()
    va = df[(df.p >= c) & (df.p < ve_)]
    known = df[(df.p < c) & (df.i < c)]                       # 截止时已知存在的包裹
    ev_k = (known.s < c).values
    t_k = np.where(ev_k, known.y.values, (c - known.p).dt.total_seconds().values / 3600)

    # ---- KM 基线 ----
    th, _ = dual_by_group(known.g.values, t_k, ev_k.astype(float), glob_fallback=False)
    T = va.g.map(th).astype(float).values
    rows.append(dict(窗口=wid, 方案="KM基线 max(P90,P97-24)", **score(va.g.values, va.y.values, T)))

    # ---- 拟合池 / 校准池 ----
    fit_all = df[(df.p < cs_) & (df.i < c)]
    fit_ev = fit_all[fit_all.s < c]
    cal = df[(df.p >= cs_) & (df.p < ce_) & (df.i < c)]
    # 时间边界核查
    assert (fit_ev.s < c).all() and (fit_all.p < cs_).all() and (cal.i < c).all() and (cal.p >= cs_).all()
    assert len(set(fit_all.index) & set(cal.index)) == 0 and (va.p >= c).all()

    # IPCW：事件包裹被观察到的概率 = 拟合池中随访时长 (c − pay) > y 的比例
    follow = np.sort((c - fit_all.p).dt.total_seconds().values / 3600)
    surv_f = 1 - np.searchsorted(follow, fit_ev.y.values, side="right") / len(follow)
    w = np.minimum(1 / np.maximum(surv_f, 1e-9), 10.0)

    rng = np.random.default_rng(SEED)
    take = rng.choice(len(fit_ev), size=min(N_FIT, len(fit_ev)), replace=False)
    Xf, yf, wf = fit_ev[FEATS].iloc[take], fit_ev.y.values[take], w[take]
    take_hash = hashlib.sha256(np.sort(fit_ev.index.values[take]).tobytes()).hexdigest()[:12]

    cal_ev = (cal.s < c).values
    cal_cens = (c - cal.p).dt.total_seconds().values / 3600       # 未签收：真实 y > cal_cens
    checks.append(dict(窗口=wid, 拟合池已知=len(fit_all), 拟合池已签收=len(fit_ev), 拟合抽样=len(take),
                       IPCW权重均值=wf.mean(), 权重触顶比例=(wf >= 10).mean(), 校准池=len(cal),
                       校准已签收比例=cal_ev.mean(), 评分包裹=len(va), 抽样哈希=take_hash))

    # 拟合池留出：拟合池中未被抽去训练的包裹，取校准开始日前 10 天付款；随访 ≥ 14 天，标签接近完整
    used = np.zeros(len(df), bool); used[df.index.get_indexer(fit_ev.index[take])] = True
    hold = df[(df.p >= cs_ - pd.Timedelta(days=10)) & (df.p < cs_) & (df.i < c) & ~used]
    assert not used[df.index.get_indexer(hold.index)].any()
    hold_ev = (hold.s < c).values
    hold_cens = (c - hold.p).dt.total_seconds().values / 3600
    checks[-1].update(留出池=len(hold), 留出已签收比例=hold_ev.mean())

    calW = df[(df.p >= cs_) & (df.p < c) & (df.i < c)]             # 宽校准池：校准开始日到评分开始日的全部付款
    assert len(set(fit_all.index) & set(calW.index)) == 0
    calW_ev = (calW.s < c).values
    calW_cens = (c - calW.p).dt.total_seconds().values / 3600

    def calibrate(model, name):
        pc = model.predict(cal[FEATS]); pv = model.predict(va[FEATS])
        # 残差：事件 r = y − pred；删失 r > cens − pred
        r = np.where(cal_ev, cal.y.values - pc, cal_cens - pc)
        sh, _ = dual_by_group(cal.g.values, r, cal_ev.astype(float))
        T = np.maximum(pv + va.g.map(sh).astype(float).values, 1e-6)
        rows.append(dict(窗口=wid, 方案=name + " | 5天校准池 KM", **score(va.g.values, va.y.values, T)))
        # 宽校准池
        pw = model.predict(calW[FEATS])
        rw = np.where(calW_ev, calW.y.values - pw, calW_cens - pw)
        shw, _ = dual_by_group(calW.g.values, rw, calW_ev.astype(float))
        T = np.maximum(pv + va.g.map(shw).astype(float).values, 1e-6)
        rows.append(dict(窗口=wid, 方案=name + " | 宽校准池 KM", **score(va.g.values, va.y.values, T)))
        # IPCW 残差校准：删失时间只取决于付款日（与包裹无关），用 1/P(随访>y) 给已签收包裹加权
        T = np.maximum(pv + va.g.map(ipcw_dual(cal.g.values, cal_ev, cal.y.values, cal_cens, pc)).astype(float).values, 1e-6)
        rows.append(dict(窗口=wid, 方案=name + " | 5天校准池 IPCW", **score(va.g.values, va.y.values, T)))
        ph = model.predict(hold[FEATS])
        T = np.maximum(pv + va.g.map(ipcw_dual(hold.g.values, hold_ev, hold.y.values, hold_cens, ph)).astype(float).values, 1e-6)
        rows.append(dict(窗口=wid, 方案=name + " | 拟合池留出 IPCW", **score(va.g.values, va.y.values, T)))
        # 诊断（不合规）：同一 5 天校准池用完整标签，区分"KM 估计不准"与"时间漂移"
        sho, _ = emp_dual_by_group(cal.g.values, cal.y.values - pc)
        T = np.maximum(pv + va.g.map(sho).astype(float).values, 1e-6)
        rows.append(dict(窗口=wid, 方案=name + " | [诊断] 5天校准池完整标签", **score(va.g.values, va.y.values, T)))
        return pc, pv

    m90 = lgb.train(dict(PARAMS, objective="quantile", alpha=0.90), lgb.Dataset(Xf, yf, categorical_feature=CAT), ROUNDS)
    pc, pv = calibrate(m90, "LGB-P90")
    # 队友口径近似：只用已签收校准包裹的经验残差
    rr = cal.y.values[cal_ev] - pc[cal_ev]
    sh, _ = emp_dual_by_group(cal.g.values[cal_ev], rr)
    T = np.maximum(pv + va.g.map(sh).astype(float).values, 1e-6)
    rows.append(dict(窗口=wid, 方案="LGB-P90 | 5天校准池 截尾经验(队友口径近似)", **score(va.g.values, va.y.values, T)))

    m90w = lgb.train(dict(PARAMS, objective="quantile", alpha=0.90), lgb.Dataset(Xf, yf, weight=wf, categorical_feature=CAT), ROUNDS)
    calibrate(m90w, "LGB-P90(IPCW训练)")
    m50w = lgb.train(dict(PARAMS, objective="quantile", alpha=0.50), lgb.Dataset(Xf, yf, weight=wf, categorical_feature=CAT), ROUNDS)
    calibrate(m50w, "LGB-P50(IPCW训练)")
    print(f"{wid} done in {time.time()-tw:.0f}s", flush=True)

R = pd.DataFrame(rows); C = pd.DataFrame(checks)
pd.set_option("display.width", 250)
order = [w[0] for w in WIN]
piv = R.pivot_table(index="方案", columns="窗口", values="A")[order]
ref = pd.DataFrame([{k: TM_OLD[k] for k in order}, {k: TM_LGB[k] for k in order}],
                   index=["[队友] 截尾经验 max(P90,P97-24)", "[队友] LightGBM 最好一次"])
txt = (f"smoke={SMOKE} seed={SEED} N_FIT={N_FIT} rounds={ROUNDS} lightgbm={lgb.__version__}\nparams={json.dumps(PARAMS)}\n\n"
       "### 样本与时间核查\n" + C.round(4).to_string(index=False) +
       "\n\n### A 透视（越低越好）\n" + pd.concat([piv, ref]).round(1).to_string() +
       "\n\n### 全部分解\n" + R.round(3).to_string(index=False) + f"\n\n总耗时 {time.time()-t0:.0f}s\n")
suffix = "_smoke" if SMOKE else ""
(ROOT / f"audit/07_km_lgb{suffix}.txt").write_text(txt)
R.to_csv(ROOT / f"audit/07_km_lgb_scores{suffix}.csv", index=False)
print(txt)
