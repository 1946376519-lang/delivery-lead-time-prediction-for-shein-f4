"""F4 公共库：数据读取、官方一致评分、时间切分、实验日志。

时间规则（赛题第六节）：
  切分时刻 c；验证集 = 付款 ∈ [c, c+6天)，用完整标签。
  训练侧只能用 sign_time < c 的标签；在“校准池”中，c 时仍未签收的包裹按 y=+inf 处理
  （它们在 c 时尚未送达，任何 T < c−pay 都必然是“未准时”；T+24 < c−pay 时也必然是严重超时；
  其余极少数情况取保守估计）。
环节时间戳只用于按组汇总的历史统计，绝不作为单包裹特征。
"""
import csv, datetime as dt, hashlib, importlib.util, os
from decimal import Decimal
from pathlib import Path
import duckdb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# 路径默认在本包的 data/ 下；也可用环境变量 F4_TRAIN / F4_TEST / F4_OFFICIAL_SCORE 指到别处
TRAIN = Path(os.environ.get("F4_TRAIN", ROOT / "data/parquet/train_202608_0920.parquet"))
TEST = Path(os.environ.get("F4_TEST", ROOT / "data/parquet/test_202609.parquet"))
OFFICIAL = Path(os.environ.get("F4_OFFICIAL_SCORE", ROOT / "data/F4_raw/extracted/F4_包裹何时到_资料包/tools/score.py"))
LOG = ROOT / "experiments/log.csv"

_spec = importlib.util.spec_from_file_location("official_score", OFFICIAL)
official = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(official)

CAT = ["shpp_prvn_nm", "shpp_city_nm", "stk_cate_tp_nm", "shpp_chnl", "lgs_company_nm", "combine_flag",
       "combine_type", "start_airport_cd", "end_airport_cd", "mode_category", "pay_mthd", "business_tp",
       "operation_type", "route_cat", "sale_area", "send_country_nm", "zip3"]
BASE_NUM = ["pkg_goods_cnt", "weight", "pay_hour", "pay_dow", "issue_hour", "issue_dow", "issue_minus_pay_h"]


def score(g, y, T):
    """直接调用官方 tools/score.py 的 score()。"""
    return official.score(g, y, T)


def score_fast(g, y, T):
    """向量化等价实现（用于校准搜索），一致性由 10_score_consistency_test.py 保证。"""
    g = pd.Categorical(g); codes = g.codes; k = len(g.categories)
    y = np.asarray(y, float); T = np.asarray(T, float)
    n = np.bincount(codes, minlength=k)
    r = np.bincount(codes, weights=(y <= T), minlength=k) / n
    s = np.bincount(codes, weights=((y - T) > 24), minlength=k) / n
    me = abs(T.mean() - y.mean())
    on = 5 * np.maximum(0, (0.90 - r) * 100).sum(); sv = 5 * np.maximum(0, (s - 0.03) * 100).sum()
    return dict(ME=me, pen_ontime=on, pen_severe=sv, B=me + on, A=me + on + sv)


def per_carrier(g, y, T):
    d = pd.DataFrame({"g": np.asarray(g), "y": y, "T": T})
    return d.groupby("g")[["y", "T"]].apply(lambda x: pd.Series(dict(
        n=len(x), ontime=(x.y <= x["T"]).mean(), severe=((x.y - x["T"]) > 24).mean(),
        meanT=x["T"].mean(), meany=x.y.mean())))


def _select(src, extra=""):
    return f"""SELECT pkg_no, {", ".join(c for c in CAT if c != "zip3")},
      substr(CAST(shpp_post_no AS VARCHAR),1,3) zip3,
      pkg_goods_cnt, weight, pay_time, issue_time,
      hour(pay_time) pay_hour, dayofweek(pay_time) pay_dow, hour(issue_time) issue_hour, dayofweek(issue_time) issue_dow,
      date_diff('second', pay_time, issue_time)/3600.0 issue_minus_pay_h,
      epoch_us(issue_time) - epoch_us(pay_time) gap_us {extra}
    FROM '{src}'"""


def load_train():
    con = duckdb.connect(); con.execute("PRAGMA threads=8")
    df = con.execute(_select(TRAIN, """, sign_time, y_total_hours y,
      date_diff('second', issue_time, outsend_time)/3600.0 st_a,
      date_diff('second', outsend_time, sign_time)/3600.0 st_b""")).df()
    return _cats(df)


def load_test():
    con = duckdb.connect(); return _cats(con.execute(_select(TEST)).df())


def _cats(df):
    for c in CAT:
        df[c] = df[c].astype("string").fillna("NA").astype("category")
    for c in ["pkg_goods_cnt", "weight", "issue_minus_pay_h"]:
        df[c] = df[c].astype("float32")
    return df


def day(s):
    return pd.Timestamp(s)


FOLDS = ["2026-09-03", "2026-09-09", "2026-09-15"]


def fold_split(df, c, mature_days=18, calib_days=7, val_days=6, fit_gap=None):
    """返回 (fit_mask, calib_mask, val_mask, y_calib, f_calib)。
    fit：付款 < c−mature−calib 且 sign < c；calib：付款 ∈ [c−mature−calib, c−mature) 且入仓 < c，未签收→inf；
    val：付款 ∈ [c, c+val_days)，完整标签。"""
    c = day(c); t1 = c - pd.Timedelta(days=mature_days + calib_days); t2 = c - pd.Timedelta(days=mature_days)
    signed = df.sign_time < c
    fit = (df.pay_time < (t1 if fit_gap is None else c - pd.Timedelta(days=fit_gap))) & signed
    # 2026-12 起：校准池只要切分时“已经入仓”的包裹（入仓时间 < c），c 时还没入仓的包裹在真实场景里还看不到
    cal = (df.pay_time >= t1) & (df.pay_time < t2) & (df.issue_time < c)
    val = (df.pay_time >= c) & (df.pay_time < c + pd.Timedelta(days=val_days))
    y_cal = np.where(signed[cal], df.y[cal], np.inf)
    f_cal = ((c - df.pay_time[cal]).dt.total_seconds() / 3600).values  # 截至 c 的随访时长
    return fit.values, cal.values, val.values, y_cal, f_cal


def log(scheme, features, params, res, fold, note=""):
    LOG.parent.mkdir(exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "fold", "scheme", "features", "params", "ME", "pen_ontime", "pen_severe", "A", "B", "note"])
        w.writerow([dt.datetime.now().strftime("%Y-%m-%d %H:%M"), fold, scheme, features, params,
                    *[round(float(res[k]), 3) for k in ["ME", "pen_ontime", "pen_severe", "A", "B"]], note])


def cal_not_issued(df, c, mature_days=18, calib_days=7):
    """付款落在校准池日期内、但切分时刻 c 还没入仓、因此被排除出校准池的票数。"""
    c = day(c); t1 = c - pd.Timedelta(days=mature_days + calib_days); t2 = c - pd.Timedelta(days=mature_days)
    return int(((df.pay_time >= t1) & (df.pay_time < t2) & ~(df.issue_time < c)).sum())


# ---------- 承诺下限：承诺 ≥ 付款到入仓已过时间（按提交文件的三位小数向上取整） ----------
MILLI_US = 3_600_000  # 0.001 小时 = 3.6 秒 = 3,600,000 微秒


def promise_floor(T, gap_us):
    """把承诺 T 变成提交用的三位小数，并保证不低于“付款到入仓已过时间”。
    已过时间用付款、入仓时间戳的精确差（微秒整数）算，下限按千分之一小时向上取整：
    例如已过 30.1234 小时，最少写 30.124。整数运算，不受浮点误差影响。
    间隔缺失或为负（入仓早于付款）的票不加下限，单独计数报告。
    返回 (T_3位小数, 被上调票数, 间隔缺失票数, 间隔为负票数)。"""
    g = pd.array(np.asarray(gap_us, dtype=object), dtype="Int64")
    miss = np.asarray(g.isna()); gi = np.asarray(g.fillna(0), dtype=np.int64)
    neg = ~miss & (gi < 0)
    lo = np.where(~miss & ~neg, -(-gi // MILLI_US), 0)          # 向上取整到千分之一小时
    Tm = np.round(np.asarray(T, dtype=float) * 1000).astype(np.int64)
    lifted = int((Tm < lo).sum())
    Tm = np.maximum(Tm, lo)
    return Tm / 1000, lifted, int(miss.sum()), int(neg.sum())


def check_floor_csv(path, pkg_no, gap_us):
    """把写好的提交 CSV 按文本读回，逐票核对 pred_hours ≥ 已过时间（Decimal 精确比较，不经过浮点）。
    返回 dict：总票数、低于下限票数、间隔缺失、间隔为负、对不上包裹号的票数。"""
    sub = pd.read_csv(path, dtype=str)
    gap = pd.Series(pd.array(np.asarray(gap_us, dtype=object), dtype="Int64"), index=pd.Index(pkg_no).astype(str))
    g = gap.reindex(sub.pkg_no.values)
    matched = np.asarray(g.index.isin(gap.index)); unmatched = int((~matched).sum())
    miss = matched & np.asarray(g.isna()); neg = matched & ~miss & np.asarray(g.fillna(0) < 0)
    us_per_h = Decimal(3_600_000_000)
    below = sum(1 for p, gv, bad in zip(sub.pred_hours.values, g.fillna(0).astype("int64").values, miss | neg)
                if not bad and Decimal(p) * us_per_h < int(gv))
    return dict(rows=len(sub), below_floor=int(below), gap_missing=int(miss.sum()), gap_negative=int(neg.sum()),
                pkg_unmatched=int(unmatched))


def fingerprint(df, rows, extra):
    """缓存指纹：把本次计算会用到的数据行（全部列、含行号）和配置一起哈希。
    数据里任何一个值、模型参数、相关代码改了，指纹就变，旧缓存自动作废。"""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df.loc[rows], index=True).values.tobytes())
    h.update(repr(extra).encode())
    return h.hexdigest()[:16]
