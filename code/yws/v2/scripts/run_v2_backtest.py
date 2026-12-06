"""回测入仓时的承诺。--offline-select 额外显示用两批事后结果选余量的研究成绩。"""
import importlib.util
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f4lib as L
import margin_policy as policy

spec = importlib.util.spec_from_file_location("w14", Path(__file__).with_name("14_v2_windows.py"))
W14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W14)
M = W14.M
UNIFORM = (0.02, 0.01)
SUBMISSION_CUTOFF = "2026-09-21"


def main():
    t0 = time.time()
    windows = W14.WINDOWS if "--all" in sys.argv else W14.WINDOWS[:3]
    grid = list(itertools.product(W14.GRID_ON, W14.GRID_SV))
    offline = "--offline-select" in sys.argv
    df = L.load_train()
    signature = W14.cache_signature(df)
    window = {}
    visibility = {}
    carriers = sorted(df.lgs_company_nm.astype(str).unique())
    for name, c, days in windows:
        visibility[name] = policy.batch_visibility(df, c, days)
        window[name] = W14.get_window(df, name, c, days, signature)
        print(name, "预测就绪", flush=True)
    del df
    cache, costs = {}, {}

    def adjusted(name, params):
        key = (name, *params)
        if key not in cache:
            w = window[name]
            cache[key] = M.calibrate(w["g_cal"], w["pa_c"], w["pb_c"], w["yc"], w["fc"],
                                     dict(w["surv_k"].tolist()), *params)
        return cache[key]

    def get_costs(name):
        if name in costs:
            return costs[name]
        w = window[name]
        g, y = w["g_val"], w["y_val"]
        per = {k: {} for k in np.unique(g)}
        for p in grid:
            raw = M.apply_cal(g, w["pa_v"], w["pb_v"], adjusted(name, p))
            T = L.promise_with_floor(raw, w["elapsed_val"])
            for k in per:
                per[k][p] = W14.carrier_cost(g, y, T, k, len(T), None)
        costs[name] = per
        return per

    rows = []
    legacy = policy.choose_offline(W14.SELECT, carriers, grid, get_costs)[0] if offline else None
    for name, c, _ in windows:
        w = window[name]
        pick, used = policy.choose_forward(c, W14.SELECT, visibility, carriers, grid, get_costs)
        schemes = [("统一92%/2%", dict.fromkeys(carriers, UNIFORM), []), ("按当时可见历史选余量", pick, used)]
        if offline:
            schemes.append(("离线诊断：使用前两批完整结果选余量", legacy, W14.SELECT))
        for label, selected, sources in schemes:
            by_carrier = {k: adjusted(name, tuple(selected.get(k, UNIFORM)))[k] for k in np.unique(w["g_cal"])}
            raw = M.apply_cal(w["g_val"], w["pa_v"], w["pb_v"], by_carrier)
            T = L.promise_with_floor(raw, w["elapsed_val"])
            result = L.score(w["g_val"], w["y_val"], T)
            rows.append(dict(window=name, scheme=label, margin_batches=",".join(sources),
                             n=len(T), **result, mean_promise=T.mean(), mean_actual=w["y_val"].mean(),
                             raised_to_elapsed=int((raw < w["elapsed_val"]).sum()),
                             below_elapsed=int((T < w["elapsed_val"]).sum())))
    path = L.ROOT / "experiments"
    path.mkdir(exist_ok=True)
    pick, used = policy.choose_forward(SUBMISSION_CUTOFF, W14.SELECT, visibility, carriers, grid, get_costs)
    policy.save_forward(path / "v2_forward_margins.json", pick, used, SUBMISSION_CUTOFF, signature)
    result = pd.DataFrame(rows)
    result.to_csv(path / "v2_backtest_results.csv", index=False)
    print(result[["window","scheme","A","below_elapsed","margin_batches"]].to_string(index=False))
    print(f"完成，用时 {time.time()-t0:.0f} 秒")


if __name__ == "__main__":
    main()
