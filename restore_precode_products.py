"""
Final deliverable for the rule-based (1번) method: apply the validated
exact-match-after-normalization lookup, built from ALL 2021-2025 rows
(known product_code), to every 2016-2020 row (product_code always NaN) --
this is the "코드 신설 이전 구간까지 복원" step the project idea needs.

Validated via eval_harness.py using held-out post-2021 rows as a proxy
ground truth (same-era benchmark). We expect similar coverage/accuracy
here since the pre-2021 product/detail text comes from the same panel
and taxonomy as the reference.
"""
import pandas as pd
from pathlib import Path
from eval_harness import load_all
from lib_text_normalize import normalize_product_name

# 원본 데이터는 농촌진흥청 데이터 이용 서약에 따라 포함하지 않음 --
# 실제 실행 시 본인 환경의 경로로 교체
OUT_PATH = Path("./data/parquet/precode_restored_2016_2020.parquet")

print("Loading full dataset ...")
df = load_all()

post = df[(df["year"] >= 2021) & df["product_code"].notna()].copy()
pre = df[df["year"] <= 2020].copy()
print(f"post-2021 reference rows: {len(post)}   pre-2021 target rows: {len(pre)}")

post["norm"] = post["product"].map(normalize_product_name)
counts = post.groupby(["detail", "norm", "product_code"]).size().reset_index(name="n")
counts = counts.sort_values("n", ascending=False).drop_duplicates(subset=["detail", "norm"])
lut = counts[["detail", "norm", "product_code"]].rename(columns={"product_code": "restored_code"})
print("lookup table size (unique detail+text keys):", len(lut))

pre["norm"] = pre["product"].map(normalize_product_name)
restored = pre.merge(lut, on=["detail", "norm"], how="left")
restored["is_restored"] = restored["restored_code"].notna()

overall_coverage = restored["is_restored"].mean()
print(f"\nReal-target restoration coverage (2016-2020, n={len(restored)}): {overall_coverage:.1%}")

by_cat = restored.groupby("wide_category")["is_restored"].agg(["mean", "size"]).sort_values("mean")
with pd.option_context("display.float_format", "{:.1%}".format):
    print("\nCoverage by category:")
    print(by_cat.rename(columns={"mean": "coverage", "size": "n_rows"}))

by_year = restored.groupby("year")["is_restored"].mean()
print("\nCoverage by year:")
print((by_year * 100).round(1))

restored.drop(columns=["norm"]).to_parquet(OUT_PATH, index=False)
print(f"\nSaved -> {OUT_PATH}")
print("Columns: original columns + restored_code (predicted product_code) + is_restored (bool)")
