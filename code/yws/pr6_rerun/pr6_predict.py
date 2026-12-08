"""PR #6 复验 第一步（预测与封存）：只用各截止时刻可见的信息，生成物流商预警和三批四套报价。

口径见同目录 README.md 第一节（开跑前写死）。本程序：
  * 复用 release/v2 的 100 万票 / 400 轮模型缓存（9.03、9.09、9.15 必须命中 12-06 的指纹）；8.31 模型用同一份代码新建。
  * 每个截止时刻 t，训练表标签一律先遮成“签收 < t 才可见”（visible_y），评分段的签收结果不读：
    缓存里的 y_val 一载入就丢弃，评分段包裹只用编号、物流商、渠道、时间戳和模型预测。
  * 一次写出四个截止时刻的预警、三批的四套报价（含承诺下限）和 SHA256 清单；评分由 pr6_score.py 另做。
运行：F4_CACHE=<缓存目录> .venv/bin/python -I release/pr6/pr6_predict.py [--improve]
  --improve：第二步改进（只改小样本时的选票分组，见 README 第三节），输出带 _imp 后缀，预警沿用并核对一致。
输出（本机，不外传）：experiments/pr6/sealed_*.npz、warnings*.json、selection*.json、manifest*.json、
  audit/pr6_predict*.txt（逐商明细）。
"""
import os, sys, json, time, hashlib; from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "release/v2/scripts"
os.environ.setdefault("F4_TRAIN", str(ROOT / "data/parquet/train_202608_0920.parquet"))
os.environ.setdefault("F4_OFFICIAL_SCORE", str(ROOT / "data/F4_raw/extracted/F4_包裹何时到_资料包/tools/score.py"))
sys.path.insert(0, str(REL))
import importlib.util, numpy as np, pandas as pd
import f4lib as L
spec = importlib.util.spec_from_file_location("w14", REL / "14_v2_windows.py")
W14 = importlib.util.module_from_spec(spec); spec.loader.exec_module(W14); M = W14.M
W14.CACHE = Path(os.environ["F4_CACHE"])

IMPROVE = "--improve" in sys.argv
SUF = "_imp" if IMPROVE else ""
OUT = ROOT / "experiments/pr6"; OUT.mkdir(parents=True, exist_ok=True)
AUD = ROOT / "audit"; AUD.mkdir(exist_ok=True)
HUS = 3_600_000_000  # 1 小时 = 3.6e9 微秒
D = pd.Timedelta
MODELS = [("m0831", "2026-08-31", 3), ("m0903", "2026-09-03", 6), ("m0909", "2026-09-09", 6), ("m0915", "2026-09-15", 6)]
EXPECT = {"m0903": "e8fd84cecbd3bb6b", "m0909": "f4915215fc639cb3", "m0915": "a906615246d1849f"}
BATCHES = [("B1", "2026-09-03", "m0903"), ("B2", "2026-09-09", "m0909"), ("B3", "2026-09-15", "m0915")]
WARN_CUTS = ["2026-09-03", "2026-09-09", "2026-09-15", "2026-09-21"]
HIST_START = pd.Timestamp("2026-08-31")
M_ON, M_SV = 0.02, 0.01
Z = 1.645
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------- 分组字段 ----------------
def wait_seg(gap_us):
    g = np.asarray(gap_us, dtype=np.int64)
    return np.where(g < 6 * HUS, "<6", np.where(g <= 24 * HUS, "6-24", ">24"))


def route(d):
    s = d.start_airport_cd.astype(str).values; e = d.end_airport_cd.astype(str).values
    miss = (s == "NA") | (e == "NA")
    return np.where(miss, "缺机场|" + d.shpp_prvn_nm.astype(str).values, s + "-" + e)


# ---------------- Kaplan–Meier ----------------
def km(dur, ev):
    """返回 (事件时刻 t 升序, S(t)=P(D>t))；同一时刻事件先于删失（标准做法）。"""
    o = np.argsort(dur, kind="stable"); d = dur[o]; e = ev[o].astype(np.int64)
    t, idx = np.unique(d, return_index=True)
    n_at = len(d) - idx
    dth = np.add.reduceat(e, idx)
    k = dth > 0
    return t[k], np.cumprod(1 - dth[k] / n_at[k])


def S_right(t, S, x):   # P(D > x)
    i = np.searchsorted(t, x, side="right"); return np.where(i == 0, 1.0, S[np.maximum(i - 1, 0)])


def S_left(t, S, x):    # P(D >= x)，即 S 在 x 处的左极限
    i = np.searchsorted(t, x, side="left"); return np.where(i == 0, 1.0, S[np.maximum(i - 1, 0)])


def wilson(k, n, upper=False):
    n = np.asarray(n, float); p = np.where(n > 0, k / np.maximum(n, 1), 0)
    c = p + Z * Z / (2 * n); r = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return (c + r if upper else c - r) / (1 + Z * Z / n)


def main():
    t0 = time.time()
    df = L.load_train(); say(f"训练表 {len(df):,} 行，载入 {time.time()-t0:.0f}s")
    W, KEYS = {}, {}
    for name, c, vd in MODELS:
        key = W14.cache_key(df, c, vd); KEYS[name] = key
        if name in EXPECT and key != EXPECT[name]:
            raise SystemExit(f"{name} 指纹 {key} 与 12-06 验证的 {EXPECT[name]} 不同，停止")
        w = W14.get_window(df, name, c, vd)
        w.pop("y_val")                     # 评分段签收结果：一载入就丢弃，本程序不使用
        fit, cal, val, yc, fc = L.fold_split(df, c, 18, 7, vd, fit_gap=25)
        assert np.array_equal(w["g_val"], df.lgs_company_nm[val].astype(str).values)
        assert np.array_equal(w["g_cal"], df.lgs_company_nm[cal].astype(str).values)
        w["val_idx"] = df.index[val].values; w["cal_idx"] = df.index[cal].values
        w["cal"] = M.calibrate(w["g_cal"], w["pa_c"], w["pb_c"], w["yc"], w["fc"], dict(w["surv_k"].tolist()), M_ON, M_SV)
        W[name] = w; say(f"{name} 切分 {c} 评分段 {val.sum():,} 校准池 {cal.sum():,} 指纹 {key}  {time.time()-t0:.0f}s")

    # ---------- 每票登记 + 原 V2 承诺 T0（每票用不晚于付款日的最近模型；均为逐票留出） ----------
    base_idx = np.concatenate([W[n]["val_idx"] for n, _, _ in MODELS])
    T0raw = np.concatenate([M.apply_cal(W[n]["g_val"], W[n]["pa_v"], W[n]["pb_v"], W[n]["cal"]) for n, _, _ in MODELS])
    B = df.loc[base_idx, ["pkg_no", "lgs_company_nm", "shpp_chnl", "shpp_prvn_nm", "start_airport_cd", "end_airport_cd",
                          "pay_time", "issue_time", "sign_time", "gap_us", "issue_minus_pay_h"]].copy()
    B["g"] = B.lgs_company_nm.astype(str); B["chnl"] = B.shpp_chnl.astype(str)
    B["seg"] = wait_seg(B.gap_us.values); B["route"] = route(B)
    T0, lifted, miss, neg = L.promise_floor(T0raw, B.gap_us.values); B["T0"] = T0
    reg = dict(rows=len(B), pkg_dup=int(B.pkg_no.duplicated().sum()), pay_missing=int(B.pay_time.isna().sum()),
               issue_missing=int(B.issue_time.isna().sum()), gap_missing=miss, gap_negative=neg, floor_lifted_T0=lifted,
               gap_vs_float_hours_maxdiff=float(np.abs(B.gap_us.values / HUS - B.issue_minus_pay_h.values.astype(float)).max()),
               pay_min=str(B.pay_time.min()), pay_max=str(B.pay_time.max()))
    say("登记 8.31–9.20 付款：", json.dumps(reg, ensure_ascii=False))
    y_full = df.y; sign_full = df.sign_time

    def visible_y(idx, cut):
        """截止 cut 时可见的耗时：签收 < cut 才给 y，否则 NaN。"""
        s = sign_full.loc[idx].values; return np.where(s < cut, y_full.loc[idx].values, np.nan), s < cut

    # ---------- 第一步：未决票估计的固定参照（9.03 模型校准池，状态按 9.03 零点） ----------
    w = W["m0903"]; c903 = pd.Timestamp("2026-09-03")
    R = df.loc[w["cal_idx"], ["lgs_company_nm", "shpp_chnl", "shpp_prvn_nm", "start_airport_cd", "end_airport_cd", "gap_us"]].copy()
    R["g"] = R.lgs_company_nm.astype(str); R["chnl"] = R.shpp_chnl.astype(str)
    R["seg"] = wait_seg(R.gap_us.values); R["route"] = route(R)
    Tref = L.promise_floor(M.apply_cal(w["g_cal"], w["pa_c"], w["pb_c"], w["cal"]), R.gap_us.values)[0]
    ev = np.isfinite(w["yc"]); R["dur"] = np.where(ev, w["yc"], w["fc"]) - Tref; R["ev"] = ev
    LEVELS = [(["g", "chnl", "seg", "route"], 500), (["g", "seg"], 500), (["g"], 200)]
    KM = []
    for keys, mn in LEVELS:
        tab = {}
        for k, sub in R.groupby(keys, sort=False):
            if len(sub) >= mn: tab[k if isinstance(k, tuple) else (k,)] = km(sub.dur.values, sub.ev.values)
        KM.append((keys, tab)); say(f"参照 KM 分组 {keys}≥{mn}：{len(tab)} 组")

    # ---------- 第一步：四个截止时刻的预警 ----------
    warnings, wdetail = {}, []
    for cut_s in WARN_CUTS:
        cut = pd.Timestamp(cut_s)
        h = B[(B.pay_time >= max(cut - D(days=14), HIST_START)) & (B.pay_time < cut) & (B.issue_time < cut)].copy()
        yv, signed = visible_y(h.index, cut)
        f = (cut - h.pay_time).dt.total_seconds().values / 3600; ex = f - h.T0.values
        sev_known = signed & (yv - h.T0.values > 24)
        certain = ~signed & (ex > 24)
        pend = ~signed & ~(ex > 24)
        p = np.full(len(h), np.nan)
        todo = pend.copy()
        for keys, tab in KM:
            if not todo.any(): break
            sub = h.loc[todo, keys]; pos = np.flatnonzero(todo)
            for k, ii in sub.groupby(keys, sort=False).indices.items():
                k = k if isinstance(k, tuple) else (k,)
                if k not in tab: continue
                t, S = tab[k]; j = pos[ii]
                sl = S_left(t, S, ex[j]); ok = sl > 0
                p[j[ok]] = np.clip(S_right(t, S, 24.0) / sl[ok], 0, 1); todo[j[ok]] = False
        h["sev_known"] = sev_known; h["certain"] = certain; h["pend"] = pend; h["p"] = np.where(pend, p, 0.0)
        h["unest"] = pend & np.isnan(p); h["passed"] = ex >= 24; h["day"] = h.pay_time.dt.date
        warnings[cut_s] = {}
        for k in sorted(B.g.unique()):
            x = h[h.g == k]; n = len(x)
            npass = int(x.passed.sum()); days = x.day.nunique()
            rate = (x.sev_known.sum() + x.certain.sum() + np.nansum(x.p.values)) / n if n else np.nan
            enough = (n >= 200) and (days >= 3) and (npass >= 50) and (npass >= 0.10 * n) and (x.unest.sum() == 0)
            st = ("报警" if rate > 0.03 else "未报高风险") if enough else "资料不足"
            warnings[cut_s][k] = st
            wdetail.append(dict(cut=cut_s, carrier=k, n=n, pay_days=days, passed=npass, passed_share=round(npass / max(n, 1), 4),
                                signed=int((~x.pend & ~x.certain).sum()), known_severe=int(x.sev_known.sum()),
                                certain_severe=int(x.certain.sum()), pending=int(x.pend.sum()), unestimable=int(x.unest.sum()),
                                p_sum=round(float(np.nansum(x.p.values)), 1), est_rate=round(float(rate), 4) if n else None, status=st))
        say(f"预警 {cut_s}：", {s: list(warnings[cut_s].values()).count(s) for s in ["报警", "未报高风险", "资料不足"]})
    wdet = pd.DataFrame(wdetail)

    # ---------- 第二步：选票（每批用该批模型的校准池，校准池重算报价） ----------
    selection, sdetail, diag = {}, [], []
    for bname, c_s, mname in BATCHES:
        w = W[mname]; c = pd.Timestamp(c_s)
        C = df.loc[w["cal_idx"], ["lgs_company_nm", "shpp_chnl", "shpp_prvn_nm", "start_airport_cd", "end_airport_cd", "gap_us"]].copy()
        C["g"] = w["g_cal"]; C["chnl"] = C.shpp_chnl.astype(str); C["seg"] = wait_seg(C.gap_us.values); C["route"] = route(C)
        Tc = L.promise_floor(M.apply_cal(w["g_cal"], w["pa_c"], w["pb_c"], w["cal"]), C.gap_us.values)[0]
        yc, fc = w["yc"], w["fc"]; sg = np.isfinite(yc)          # yc：切分前已签收才是真值，否则 inf（缓存已按 c 截断）
        C["conf"] = sg & (yc > Tc + 24) & (yc <= Tc + 36)
        C["poss"] = ~sg & (fc <= Tc + 36)
        N = len(C); kn = C.g.value_counts()
        up = {k: float(wilson(C.conf[C.g == k].sum() + C.poss[C.g == k].sum(), kn[k], upper=True)) for k in kn.index}
        thr = {k: 12 * kn[k] / N / 500 for k in kn.index}
        gkeys = ["g", "chnl", "seg", "route"]
        if IMPROVE:   # 细组 < 200 票的包裹并入“物流商 × 等待段”合并组（渠道、线路记为 *）
            fn = C.groupby(gkeys, sort=False).conf.transform("size")
            LARGE[bname] = {tuple(r) for r in C.loc[fn >= 200, gkeys].astype(str).itertuples(index=False)}
            small = (fn < 200).values
            C.loc[small, "chnl"] = "*"; C.loc[small, "route"] = "*"
        G = C.groupby(gkeys, sort=False).agg(n=("conf", "size"), conf=("conf", "sum")).reset_index()
        G["lower"] = wilson(G.conf.values, G.n.values)
        G["carrier_upper"] = G.g.map(up); G["cost_thr"] = G.g.map(thr)
        G["pick"] = (G.n >= 200) & (G.lower > G.carrier_upper) & (G.lower > G.cost_thr)
        sel = G[G.pick]
        selection[bname] = [list(map(str, r)) for r in sel[gkeys].itertuples(index=False)]
        sdetail.append(dict(batch=bname, groups=len(G), groups_ge200=int((G.n >= 200).sum()),
                            cal_parcels_in_ge200=int(G.n[G.n >= 200].sum()), cal_parcels=N, picked=len(sel),
                            picked_cal_parcels=int(sel.n.sum()), max_lower=round(float(G.lower[G.n >= 200].max()), 4)))
        say(f"选票 {bname}：", sdetail[-1])
        # 诊断：同一参考承诺档（24h）下，短等待（<6h）vs 长等待（>24h）
        C["Tbin"] = (Tc // 24 * 24).astype(int); C["sev"] = (sg & (yc - Tc > 24)) | (~sg & (fc - Tc > 24))
        C["post"] = np.where(sg, yc - C.gap_us.values / HUS, np.nan)
        for (tb, sgm), x in C[C.seg.isin(["<6", ">24"])].groupby(["Tbin", "seg"]):
            if len(x) >= 500:
                diag.append(dict(batch=bname, Tbin=tb, seg=sgm, n=len(x), severe_lb=round(x.sev.mean(), 4),
                                 post_issue_median=round(float(np.nanmedian(x.post)), 1)))
    diagdf = pd.DataFrame(diag)

    # ---------- 四套报价（同一批包裹，同一承诺下限），封存 ----------
    manifest = dict(code=dict(predict=sha(__file__), readme=sha(Path(__file__).with_name("README.md")),
                              **{n: sha(REL / n) for n in W14.CODE_FILES}),
                    cache_keys=KEYS, registration=reg, files={})
    for bname, c_s, mname in BATCHES:
        b = B.loc[W[mname]["val_idx"]]
        warn = b.g.map(warnings[c_s]).eq("报警").values
        gk = ["g", "chnl", "seg", "route"]
        keyset = {tuple(s) for s in selection[bname]}
        kb = [tuple(r) for r in b[gk].astype(str).itertuples(index=False)]
        if IMPROVE:   # 细组在校准池里不到 200 票（或没出现过）→ 用合并组的键
            kb = [k if k in LARGE[bname] else (k[0], "*", k[2], "*") for k in kb]
        selm = np.array([k in keyset for k in kb], dtype=bool)
        arms = {"A1": b.T0.values, "A2": b.T0.values + 12 * warn, "A3": b.T0.values + 12 * selm,
                "A4": b.T0.values + 12 * (warn & selm)}
        sealed = {}
        for a, T in arms.items():
            Tf, lft, _, _ = L.promise_floor(T, b.gap_us.values); sealed[a] = Tf
        f = OUT / f"sealed_{bname}{SUF}.npz"
        np.savez(f, pkg_no=b.pkg_no.astype(str).values, g=b.g.values, gap_us=b.gap_us.values.astype(np.int64),
                 warn=warn, sel=selm, **sealed)
        manifest["files"][f.name] = sha(f)
        say(f"封存 {bname}：{len(b):,} 票，报警商包裹 {warn.sum():,}，入选组包裹 {selm.sum():,}，两者都满足 {(warn & selm).sum():,}")
    if IMPROVE:   # 预警沿用第一步封存结果，核对一致
        assert json.loads((OUT / "warnings.json").read_text()) == warnings, "改进不应改变预警"
    for nm, obj in ((f"warnings{SUF}.json", warnings), (f"selection{SUF}.json", selection)):
        (OUT / nm).write_text(json.dumps(obj, ensure_ascii=False, indent=1)); manifest["files"][nm] = sha(OUT / nm)
    manifest["sealed_at"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    (OUT / f"manifest{SUF}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    txt = "\n".join(LOG) + "\n\n== 预警明细（本机）==\n" + wdet.to_string() + "\n\n== 选票汇总 ==\n" + pd.DataFrame(sdetail).to_string() \
        + "\n\n== 诊断：同参考承诺档下 短等待 vs 长等待 ==\n" + (diagdf.to_string() if len(diagdf) else "（无满足 500 票的档）")
    (AUD / f"pr6_predict{SUF}.txt").write_text(txt)
    say(f"完成 {time.time()-t0:.0f}s；清单 {OUT / f'manifest{SUF}.json'}")


LARGE = {}  # 改进模式：各批校准池中 ≥200 票的细组

if __name__ == "__main__":
    main()
