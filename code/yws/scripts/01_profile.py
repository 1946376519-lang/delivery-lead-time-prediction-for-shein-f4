"""F4 只读数据画像：schema、缺失、label 分布、截尾、服务商、未见类别。"""
import duckdb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/parquet"
con = duckdb.connect()
con.execute("PRAGMA threads=8")
con.execute(f"CREATE VIEW tr AS SELECT * FROM '{P}/train_202608_0920.parquet'")
con.execute(f"CREATE VIEW te AS SELECT * FROM '{P}/test_202609.parquet'")
def q(title, sql):
    print(f"\n### {title}")
    print(con.execute(sql).df().to_string(index=False))

q("train schema", "SELECT column_name, column_type FROM (DESCRIBE tr)")
cols23 = [r[0] for r in con.execute("DESCRIBE te").fetchall()]
nulls = " UNION ALL ".join(
    f"SELECT '{c}' col, (SELECT avg(({c} IS NULL)::INT) FROM tr) tr_null, (SELECT avg(({c} IS NULL)::INT) FROM te) te_null, "
    f"(SELECT count(DISTINCT {c}) FROM tr) tr_nuniq, (SELECT count(DISTINCT {c}) FROM te) te_nuniq" for c in cols23)
q("23 common columns: null rate & cardinality", nulls)
q("dup pkg_no", "SELECT (SELECT count(*)-count(DISTINCT pkg_no) FROM tr) tr_dup, (SELECT count(*)-count(DISTINCT pkg_no) FROM te) te_dup, (SELECT count(*) FROM tr JOIN te USING(pkg_no)) overlap")
q("label overall", """SELECT count(*) n, avg(y_total_hours) mean, quantile_cont(y_total_hours,[0.1,0.5,0.9,0.97,0.99]) q10_50_90_97_99,
  min(y_total_hours) mn, max(y_total_hours) mx, max(sign_time) max_sign FROM tr""")
q("label by pay date (censoring check)", """SELECT CAST(pay_time AS DATE) d, count(*) n, round(avg(y_total_hours),1) mean,
  round(quantile_cont(y_total_hours,0.5),1) p50, round(quantile_cont(y_total_hours,0.9),1) p90, round(quantile_cont(y_total_hours,0.97),1) p97
  FROM tr GROUP BY 1 ORDER BY 1""")
q("test volume by pay date", "SELECT CAST(pay_time AS DATE) d, count(*) n FROM te GROUP BY 1 ORDER BY 1")
q("issue - pay hours", """SELECT 'train' s, quantile_cont(date_diff('second',pay_time,issue_time)/3600.0,[0.01,0.5,0.9,0.99]) q FROM tr
  UNION ALL SELECT 'test', quantile_cont(date_diff('second',pay_time,issue_time)/3600.0,[0.01,0.5,0.9,0.99]) FROM te""")
q("carriers: train vs test", """WITH a AS (SELECT lgs_company_nm g, count(*) n_tr, round(avg(y_total_hours),1) mean_y,
   round(quantile_cont(y_total_hours,0.9),1) p90, round(quantile_cont(y_total_hours,0.97),1) p97,
   round(avg(y_total_hours) FILTER (WHERE pay_time < '2026-09-01'),1) mean_aug FROM tr GROUP BY 1),
  b AS (SELECT lgs_company_nm g, count(*) n_te FROM te GROUP BY 1)
  SELECT coalesce(a.g,b.g) g, n_tr, n_te, round(100.0*n_te/sum(n_te) OVER (),2) te_pct, mean_y, mean_aug, p90, p97
  FROM a FULL JOIN b USING(g) ORDER BY n_te DESC NULLS LAST""")
cats = [c for c in cols23 if c not in ("pkg_no","pkg_goods_cnt","weight","pay_time","issue_time")]
unseen = " UNION ALL ".join(
    f"SELECT '{c}' col, count(*) FILTER (WHERE te.{c} IS NOT NULL AND te.{c} NOT IN (SELECT DISTINCT {c} FROM tr WHERE {c} IS NOT NULL)) te_rows_unseen, "
    f"count(DISTINCT te.{c}) FILTER (WHERE te.{c} NOT IN (SELECT DISTINCT {c} FROM tr WHERE {c} IS NOT NULL)) n_new_codes FROM te" for c in cats)
q("test codes unseen in train", unseen)
q("timestamp columns: null rate in train", " UNION ALL ".join(
    f"SELECT '{c}' col, round(avg(({c} IS NULL)::INT),3) null_rate FROM tr" for c in
    [r[0] for r in con.execute("DESCRIBE tr").fetchall()][23:66]))
