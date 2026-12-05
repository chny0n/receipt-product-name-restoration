"""
Final deliverable for stage 2 (trial/repeat + adoption curve): combines
① rule-based (primary) with ② similarity at the validated score_cutoff=88
(fallback for whatever ① misses) into ONE final restored_code column per
row, ready to feed into lib_code_timeline.py / lib_trial_repeat.py.
③ embedding is computed too and kept as a side column for reference/paper
use, but is NOT part of the final combined code (deprioritized for the
real deliverable).
"""
import pandas as pd
from pathlib import Path
from eval_harness import load_all, predict_rule_based_batch, predict_similarity_batch, COLS

# 원본 데이터(parquet)는 농촌진흥청 데이터 이용 서약에 따라 포함하지 않음 --
# 실제 실행 시 본인 환경의 parquet 폴더 경로로 교체
PARQ = Path("./data/parquet")

# panel_code_new/shop_day were missing from eval_harness.COLS entirely -- a
# gap that went unnoticed until stage 2 actually needed them (2026-09-25).
# Every scope needs these for lib_trial_repeat.py. FRUIT_CORE additionally
# has the teammate's quantity/country/unit-cost imputation columns (only on
# 과일류/과일과채혼합/건과_견과류 parquet, added 2026-09-25) -- CONTROL's
# parquet files don't have those columns, so requesting them there would
# raise an error.
BASE_COLS = COLS + ["panel_code_new", "shop_day", "panel_type"]
FRUIT_EXTRA_COLS = [
    "quantity", "q_unit", "q_unit_filled", "q_unit_fill_method",
    "country", "country_filled", "country_fill_method",
    "unit_cost", "unit_cost_filled", "unit_cost_fill_method",
    "family_num_level", "age1_group", "income_v2",
]

SCOPES = {
    "FRUIT_CORE": (["과일류", "과일과채혼합", "건과_견과류"], BASE_COLS + FRUIT_EXTRA_COLS),
    "CONTROL": (["근채류", "서류"], BASE_COLS),
}

for name, (categories, load_cols) in SCOPES.items():
    df = load_all(categories=categories, columns=load_cols)
    post = df[(df["year"] >= 2021) & df["product_code"].notna()].copy()
    pre = df[df["year"] <= 2020].copy()

    rule_codes = predict_rule_based_batch(pre, post)
    sim_codes = predict_similarity_batch(pre, post)  # default score_cutoff=88 now

    restored = pre.copy()
    restored["restored_code_rule"] = rule_codes
    restored["restored_code_sim"] = sim_codes
    restored["final_restored_code"] = restored["restored_code_rule"].fillna(restored["restored_code_sim"])
    restored["final_is_restored"] = restored["final_restored_code"].notna()
    restored["final_source"] = pd.Series(
        ["rule" if pd.notna(r) else ("sim" if pd.notna(s) else None)
         for r, s in zip(rule_codes, sim_codes)],
        index=restored.index,
    )

    cov = restored["final_is_restored"].mean()
    by_source = restored["final_source"].value_counts(dropna=False)
    print(f"=== {name} ===")
    print(f"FINAL combined coverage: {cov:.1%}")
    print(by_source)

    out_path = PARQ / f"precode_restored_FINAL_{name}_2016_2020.parquet"
    restored.to_parquet(out_path, index=False)
    print(f"saved -> {out_path}\n")
