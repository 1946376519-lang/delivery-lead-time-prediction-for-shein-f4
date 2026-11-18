"""评分一致性测试：score_fast 与官方 tools/score.py 的 score() 在随机数据与边界情形上完全一致。"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from f4lib import score, score_fast

rng = np.random.default_rng(0)
for t in range(200):
    n = rng.integers(10, 5000); k = rng.integers(1, 9)
    g = rng.choice([f"LSP_{i}" for i in range(k)], n)
    y = rng.gamma(4, 40, n); T = y + rng.normal(rng.uniform(-40, 60), 50, n)
    if t % 10 == 0:
        T = np.round(y) ; T[:5] = y[:5] - 24  # 边界：y==T、y−T==24
    a, b = score(g, y, T), score_fast(g, y, T)
    for key in a:
        assert abs(a[key] - b[key]) < 1e-9, (t, key, a[key], b[key])
print("OK：200 组随机/边界用例，score_fast 与官方 score() 误差 < 1e-9")
