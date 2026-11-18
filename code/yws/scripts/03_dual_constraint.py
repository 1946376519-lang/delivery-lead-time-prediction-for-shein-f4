"""审计补充：T = max(Q_a, Q_b − 24) 同时照顾准时率与严重超时（切分同 02）。"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util, numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("qb", Path(__file__).with_name("02_quick_baselines.py"))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    qb = importlib.util.module_from_spec(spec); spec.loader.exec_module(qb)
keys = [["g","ch","pv"],["g","ch"],["g"]]
qb.rows.clear()
for a, b in [(0.90,0.97),(0.92,0.975),(0.93,0.98),(0.94,0.985)]:
    T = np.maximum(qb.group_q(keys, a), qb.group_q(keys, b) - 24)
    qb.report(f"B4 max(Q{a}, Q{b}-24) carrier×chnl×prov", T)
# 每家服务商单独选一个统一平移量（在训练侧末周 8.25–8.31 上调），示意“按服务商校准”
print(pd.DataFrame(qb.rows).to_string(index=False))
