import time, sys
import pandas as pd
from pathlib import Path

# 원본 데이터(엑셀 원본)는 농촌진흥청 데이터 이용 서약에 따라 포함하지 않음 --
# 실제 실행 시 본인이 받은 원본 데이터 폴더 경로로 교체
BASE = Path("./data/raw")
OUT = Path("./data/parquet")
OUT.mkdir(parents=True, exist_ok=True)

def log(msg):
    print(msg, flush=True)

def summarize(df, name):
    n = len(df)
    yr_min, yr_max = df["year"].min(), df["year"].max()
    code_null = df["product_code"].isna().sum()
    code_null_pct = round(100 * code_null / n, 2) if n else 0
    n_products = df["product"].nunique()
    n_codes = df["product_code"].nunique()
    log(f"  rows={n} years={yr_min}-{yr_max} product_code_null={code_null} ({code_null_pct}%) "
        f"unique_product_text={n_products} unique_product_code={n_codes}")

single_files = [f for f in BASE.glob("(대분류) *.xlsx")]

for f in sorted(single_files):
    name = f.stem.replace("(대분류) ", "").replace("_1625", "")
    out_path = OUT / f"{name}.parquet"
    if out_path.exists():
        log(f"SKIP {name} (already converted)")
        continue
    t0 = time.time()
    log(f"Reading {name} ...")
    df = pd.read_excel(f, engine="calamine")
    df.insert(0, "wide_category", name)
    df.to_parquet(out_path, index=False)
    t1 = time.time()
    log(f"OK {name}: {round(t1-t0,1)}s -> {out_path.name}")
    summarize(df, name)
    del df

# 가공식품 folder: multiple year files -> cache each year individually
# first (so a later failure never forces re-reading the slow xlsx files),
# then combine, fixing any column whose dtype differs across year-files.
proc_dir = BASE / "(대분류) 가공식품_1625"
proc_cache_dir = OUT / "_가공식품_by_year"
proc_cache_dir.mkdir(exist_ok=True)
proc_out = OUT / "가공식품.parquet"

if proc_out.exists():
    log("SKIP 가공식품 (already converted)")
else:
    year_paths = []
    for f in sorted(proc_dir.glob("*.xlsx")):
        cache_path = proc_cache_dir / f"{f.stem}.parquet"
        if cache_path.exists():
            log(f"SKIP read {f.name} (cached)")
            year_paths.append(cache_path)
            continue
        t0 = time.time()
        log(f"Reading {f.name} ...")
        df = pd.read_excel(f, engine="calamine")
        df.to_parquet(cache_path, index=False)
        t1 = time.time()
        log(f"  read+cached {round(t1-t0,1)}s, rows={len(df)}")
        year_paths.append(cache_path)
        del df

    log("Loading cached per-year parquet files to combine ...")
    dfs = [pd.read_parquet(p) for p in year_paths]

    from collections import defaultdict
    dtype_sets = defaultdict(set)
    for df in dfs:
        for col in df.columns:
            dtype_sets[col].add(str(df[col].dtype))
    mixed_cols = [c for c, s in dtype_sets.items() if len(s) > 1]
    if mixed_cols:
        log(f"Columns with inconsistent dtype across years, forcing to string: {mixed_cols}")
    for df in dfs:
        for col in mixed_cols:
            df[col] = df[col].astype("string")

    full = pd.concat(dfs, ignore_index=True)
    full.insert(0, "wide_category", "가공식품")
    full.to_parquet(proc_out, index=False)
    log(f"OK 가공식품: combined {len(full)} rows -> {proc_out.name}")
    summarize(full, "가공식품")
    del full, dfs

log("ALL DONE")
