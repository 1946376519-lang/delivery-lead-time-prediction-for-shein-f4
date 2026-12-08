"""Build the local Parquet input from the official F4 training CSV."""
from pathlib import Path
from tempfile import TemporaryDirectory
import duckdb


def sql_path(path: Path) -> str:
    return "'" + path.resolve().as_posix().replace("'", "''") + "'"


def prepare_train(train_csv: Path, dest: Path) -> Path:
    """Preserve CSV row order, package IDs and leading zeroes in postcodes."""
    train_csv, dest = Path(train_csv), Path(dest)
    if not train_csv.is_file():
        raise FileNotFoundError(train_csv)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=dest.parent) as temporary:
        tmp = Path(temporary) / "train.parquet"
        with duckdb.connect() as con:
            con.execute("SET threads=8")
            con.execute("SET memory_limit='10GB'")
            con.execute("SET preserve_insertion_order=true")
            con.execute(f"""
                COPY (SELECT * FROM read_csv({sql_path(train_csv)}, header=true,
                  sample_size=-1, types={{'pkg_no':'VARCHAR','shpp_post_no':'VARCHAR'}}))
                TO {sql_path(tmp)} (FORMAT parquet, COMPRESSION zstd)
            """)
            count = con.execute(f"SELECT count(*) FROM read_parquet({sql_path(tmp)})").fetchone()[0]
            if count != 5_267_074:
                raise ValueError(f"Expected 5,267,074 rows in the official training CSV, found {count:,}")
        tmp.replace(dest)
    return dest


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(prepare_train(args.train_csv, args.dest))
