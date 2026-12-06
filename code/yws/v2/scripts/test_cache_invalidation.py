"""缓存自动失效测试（PR #3 审核第 1 条）。

场景：评分段的包裹和日期都不变，只改训练池里包裹的运输时长（y + 24 小时），看程序会不会误用旧缓存。
做法（小样本、小模型，几分钟跑完；只用 14_v2_windows.get_window，和正式回测同一段代码）：
  1. 数据 A，空缓存 → 训练，存缓存；
  2. 数据 B（A 的训练池 y + 24），保留第 1 步的缓存 → 应该发现指纹变了、自动重算；
  3. 数据 B，空缓存 → 从头跑；
  4. 数据 B，保留缓存再跑一次 → 这次应该复用缓存，结果不变。
通过标准：第 2 步 = 第 3 步（逐票相同），且和第 1 步不同；第 4 步复用缓存并与第 3 步相同。
用法：python -I scripts/test_cache_invalidation.py      （需要能读到训练集 Parquet，见 README）
临时数据和缓存放在系统临时目录，跑完删除，不碰 experiments/cache。
"""
import sys, tempfile, shutil, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util, duckdb, numpy as np
import f4lib as L
spec = importlib.util.spec_from_file_location("w14", Path(__file__).with_name("14_v2_windows.py"))
W14 = importlib.util.module_from_spec(spec); spec.loader.exec_module(W14); M = W14.M

M.N_FIT, M.ROUNDS = 30_000, 60          # 测试用小模型；正式回测是 100 万票 / 400 轮
C, VD = "2026-09-03", 6                 # 折 1：评分段 9.03–9.08；训练池 = 付款早于 8.09
FIT_END = "2026-08-09"
KEYS = ["pa_c", "pb_c", "pa_v", "pb_v", "T_tm", "y_val", "yc"]


def run(data, cache):
    L.TRAIN = data; W14.CACHE = cache; cache.mkdir(exist_ok=True)
    df = L.load_train()
    hit_before = set(p.name for p in cache.glob("*.npz"))
    w = W14.get_window(df, "测试窗口", C, VD)
    reused = set(p.name for p in cache.glob("*.npz")) == hit_before and len(hit_before) > 0
    y_fit = df.y[(df.pay_time < L.day(FIT_END)) & (df.sign_time < L.day(C))]
    return w, reused, float(np.median(y_fit))


def same(a, b):
    return all(np.array_equal(a[k], b[k], equal_nan=True) for k in KEYS)


def main():
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="f4_cache_test_"))
    try:
        con = duckdb.connect()
        con.execute(f"""COPY (SELECT * FROM '{L.TRAIN}' WHERE pay_time < TIMESTAMP '2026-09-09' AND hash(pkg_no) % 10 = 0
                        ORDER BY pkg_no) TO '{tmp}/A.parquet'""")
        con.execute(f"""COPY (SELECT * REPLACE (CASE WHEN pay_time < TIMESTAMP '{FIT_END}' THEN y_total_hours + 24
                        ELSE y_total_hours END AS y_total_hours) FROM '{tmp}/A.parquet' ORDER BY pkg_no) TO '{tmp}/B.parquet'""")
        A, B = tmp / "A.parquet", tmp / "B.parquet"
        wA, _, medA = run(A, tmp / "cache1")
        wBk, reusedBk, medB = run(B, tmp / "cache1")
        wBf, _, _ = run(B, tmp / "cache2")
        wBa, reusedBa, _ = run(B, tmp / "cache1")
        mean = lambda w: float(np.mean(w["pa_v"]))
        print("\n================ 缓存失效测试结果 ================")
        print(f"训练池运输时长中位数：数据 A {medA:.2f} 小时 → 数据 B {medB:.2f} 小时（训练池每票 +24）")
        print(f"评分段 Q0.94 预测均值：A {mean(wA):.3f}；B 保留缓存 {mean(wBk):.3f}；B 从头跑 {mean(wBf):.3f}；B 再跑一次 {mean(wBa):.3f}")
        print(f"B 保留缓存与 B 从头跑的最大逐票差：{max(float(np.nanmax(np.abs(wBk[k] - wBf[k]))) for k in KEYS if k != 'yc'):.6f}")
        checks = {
            "第 2 步（B，保留旧缓存）没有误用 A 的缓存": not reusedBk and not same(wBk, wA),
            "第 2 步结果与第 3 步（B，从头跑）逐票相同": same(wBk, wBf),
            "第 4 步（B，再跑一次）复用了缓存，且结果相同": reusedBa and same(wBa, wBf),
        }
        for k, v in checks.items(): print(("通过 " if v else "失败 ") + k)
        print(f"耗时 {time.time()-t0:.0f}s")
        if not all(checks.values()): raise SystemExit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
