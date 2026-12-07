"""把官方 CSV 转成 Parquet（只读原始文件，输出到 data/parquet/）。"""
import sys, time, duckdb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/F4_raw/extracted/F4_包裹何时到_资料包/data"
OUT = ROOT / "data/parquet"
OUT.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
con.execute("PRAGMA threads=8; PRAGMA memory_limit='10GB'")
for name in ["test_202609", "train_202608_0920"]:
    t = time.time()
    con.execute(f"""
        COPY (SELECT * FROM read_csv('{RAW}/{name}.csv', header=true, sample_size=-1,
              types={{'pkg_no':'VARCHAR','shpp_post_no':'VARCHAR'}}))
        TO '{OUT}/{name}.parquet' (FORMAT parquet, COMPRESSION zstd)""")
    n = con.execute(f"SELECT count(*) FROM '{OUT}/{name}.parquet'").fetchone()[0]
    print(name, n, f"{time.time()-t:.0f}s", flush=True)
