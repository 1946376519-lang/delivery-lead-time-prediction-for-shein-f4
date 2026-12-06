"""v2 一键回测：复现 v2 在三段上的分数，并报告 v1 对照和“承诺 ≥ 已过时间”下限的影响。

逻辑全部复用 14_v2_windows.py / 12_lgb_cqr.py（不改算法）：
  1. 每段：训练池（付款早于切分 25 天、切分前已签收）训练 LightGBM Q0.94、Q0.985；
  2. 校准池（切分前 25 到 18 天付款，未签收的按删失处理）上，每家物流商找平移量 (da, db)，
     使 T = max(Q0.94 + da, Q0.985 − 24 + db) 在校准池上准时率 ≥ 90%+余量、严重超时 ≤ 3%−余量，且平均承诺最短；
  3. v1：所有物流商统一余量（准时 +2 个百分点、严重 −1 个百分点）；
     v2：每家物流商从余量网格里各自选一组，只用折 1、折 2 选，折 3 是留出段。
历史成绩（2026-11-18，当时校准池未要求“切分时已入仓”、无下限）：v2 = 84.62 / 80.65 / 96.16；v1 = 99.17 / 103.11 / 115.92。
2026-12 起：校准池只用切分时已入仓的包裹；v1、v2 都另报“加承诺下限”的成绩（三位小数向上取整，同提交文件）。
训练配置：100 万票 / 400 轮（14_v2_windows.py 里设定），和最终提交脚本的默认配置不同，见 README。
用法：python -I scripts/run_v2_backtest.py            # 三段，约 15–25 分钟（首次需训练，之后读缓存）
      python -I scripts/run_v2_backtest.py --all      # 另加 4 个队友窗口（原 14 号脚本的 7 段）
输出：experiments/v2_backtest_results.csv（只有汇总分数）
      experiments/14_margins.json（各家物流商选定的余量，供 13_final_submit.py v2 使用；按团队规则留在本机，不上传）
      experiments/cache/（逐票预测缓存，留在本机）
"""
import sys, time, json, itertools; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util, numpy as np, pandas as pd
import f4lib as L
spec = importlib.util.spec_from_file_location("w14", Path(__file__).with_name("14_v2_windows.py"))
W14 = importlib.util.module_from_spec(spec); spec.loader.exec_module(W14); M = W14.M

WINDOWS = W14.WINDOWS if "--all" in sys.argv else W14.WINDOWS[:3]
V1_MARGIN = (0.02, 0.01)


def main():
    t0 = time.time()
    print(f"训练配置：抽样 {M.N_FIT:,} 票、{M.ROUNDS} 轮", flush=True)
    df = L.load_train(); print(f"读入训练集 {len(df):,} 票，{time.time()-t0:.0f}s", flush=True)
    W, GAP = {}, {}
    for name, c, vd in WINDOWS:
        t1 = time.time(); W[name] = W14.get_window(df, name, c, vd)
        _, _, val, _, _ = L.fold_split(df, c, 18, 7, vd, fit_gap=25)
        assert np.array_equal(W[name]["y_val"], df.y.values[val]), "缓存与数据不一致，请删除 experiments/cache 后重跑"
        GAP[name] = df.gap_us.values[val]
        print(f"{name} 预测就绪 {time.time()-t1:.0f}s；校准池里因切分时未入仓被排除 {L.cal_not_issued(df, c)} 票", flush=True)
    del df
    # 每段、每组余量 → 各家平移量
    CAL = {}
    for name, w in W.items():
        surv = dict(w["surv_k"].tolist())
        for mo, ms in itertools.product(W14.GRID_ON, W14.GRID_SV):
            CAL[(name, mo, ms)] = M.calibrate(w["g_cal"], w["pa_c"], w["pb_c"], w["yc"], w["fc"], surv, mo, ms)
        print(f"{name} 校准完 {time.time()-t0:.0f}s", flush=True)
    # v2：每家物流商在折 1、折 2 上选余量（该家对 A 的贡献之和最小）
    carriers = sorted(set(W[W14.SELECT[0]]["g_val"]))
    pick = {}
    for k in carriers:
        best = None
        for mo, ms in itertools.product(W14.GRID_ON, W14.GRID_SV):
            cost = 0.0
            for name in W14.SELECT:
                w = W[name]; T = M.apply_cal(w["g_val"], w["pa_v"], w["pb_v"], CAL[(name, mo, ms)])
                cost += W14.carrier_cost(w["g_val"], w["y_val"], T, k, len(T), None)
            if best is None or cost < best[0]: best = (cost, mo, ms)
        pick[k] = best[1:]
    out_m = L.ROOT / "experiments/14_margins.json"; out_m.parent.mkdir(exist_ok=True)
    pd.Series(pick).to_json(out_m)
    rows = []
    for name, w in W.items():
        g, y = w["g_val"], w["y_val"]
        T1 = M.apply_cal(g, w["pa_v"], w["pb_v"], M.calibrate(w["g_cal"], w["pa_c"], w["pb_c"], w["yc"], w["fc"],
                                                              dict(w["surv_k"].tolist()), *V1_MARGIN))
        T2 = M.apply_cal(g, w["pa_v"], w["pb_v"], {k: CAL[(name, *pick[k])][k] for k in carriers})
        gap = GAP[name].astype(float)
        for scheme, T in (("v1 统一余量（无下限）", T1), ("v1 + 下限", L.promise_floor(T1, GAP[name])[0]),
                          ("v2 按物流商选余量（无下限）", T2), ("v2 + 下限", L.promise_floor(T2, GAP[name])[0])):
            r = L.score(g, y, T)
            rows.append(dict(window=name, scheme=scheme, **{k: round(float(v), 3) for k, v in r.items()},
                             mean_promise=round(float(T.mean()), 2), mean_actual=round(float(y.mean()), 2),
                             below_elapsed=int((T * 3_600_000_000 < gap).sum())))
    res = pd.DataFrame(rows); res.to_csv(L.ROOT / "experiments/v2_backtest_results.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n严格版 A（越低越好）：\n", res.pivot_table(index="window", columns="scheme", values="A", sort=False).to_string())
    print("\n承诺短于已过时间的票数：\n", res.pivot_table(index="window", columns="scheme", values="below_elapsed", sort=False).to_string())
    print(f"\n余量已写入 {out_m}（本机使用，不上传）。总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
