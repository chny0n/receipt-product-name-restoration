"""
Detect "code introduction events": cases where a normalized product-name
text was already being purchased before its product_code existed (or while
it was still folded into a generic/기타 code), and a specific product_code
appears only from some later date onward.

This is the core evidence needed for "상품명 원문 복원 기반 ... 코드 신설
이전 구간까지 복원": if such text->code transitions exist and are common,
the restoration idea is viable; if product_code is just missing at random
(not time-clustered), the premise needs to shift.
"""
import pandas as pd
from lib_text_normalize import normalize_product_name


def parse_shop_day(s: pd.Series) -> pd.Series:
    """
    `shop_day` is a string "MM/DD/YYYY" in most year-files, but some
    year-files store it as an Excel date serial number instead
    (an integer day count) -- found when rows from those years silently
    vanished from a stage-2 analysis because plain `pd.to_datetime` (no
    format, or format="%m/%d/%Y") can't parse a serial number and just
    returns NaT for those rows without warning. Handles both: parse as the
    string format first, then reinterpret whatever's still NaT as an Excel
    serial (days since 1899-12-30, Excel's epoch with its leap-year quirk).
    """
    dt = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")
    still_missing = dt.isna() & s.notna()
    if still_missing.any():
        serials = pd.to_numeric(s[still_missing], errors="coerce")
        dt.loc[still_missing] = pd.to_datetime(serials, unit="D", origin="1899-12-30")
    return dt


def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["norm_product"] = df["product"].map(normalize_product_name)
    df["shop_date"] = parse_shop_day(df["shop_day"])
    return df


def code_introduction_events(df: pd.DataFrame, detail_col: str = "detail") -> pd.DataFrame:
    """
    For each (detail, norm_product) group with >=2 distinct product_code
    values over time (including NaN as a pseudo-code), report the sequence
    of codes by first-seen date. Flags groups where an early period has
    no code (or a different code) and a later period has a new, stable code
    -- i.e. a genuine "code introduced mid-timeline" pattern.
    """
    df = prep(df)
    rows = []
    for (detail, text), g in df.groupby([detail_col, "norm_product"], dropna=False):
        if text == "" or pd.isna(text):
            continue
        codes = g.dropna(subset=["shop_date"]).sort_values("shop_date")
        if codes.empty:
            continue
        code_seq = codes[["shop_date", "product_code"]].drop_duplicates(subset="product_code", keep="first")
        n_distinct = codes["product_code"].nunique(dropna=False)
        has_null_then_code = (
            code_seq["product_code"].isna().any()
            and code_seq["product_code"].notna().any()
        )
        first_overall = codes["shop_date"].min()
        first_code_date = codes.loc[codes["product_code"].notna(), "shop_date"].min() if codes["product_code"].notna().any() else pd.NaT
        rows.append({
            "detail": detail,
            "norm_product": text,
            "n_rows": len(g),
            "n_distinct_codes": n_distinct,
            "first_purchase_date": first_overall,
            "first_coded_date": first_code_date,
            "pre_code_gap_days": (first_code_date - first_overall).days if pd.notna(first_code_date) else None,
            "has_null_then_code_pattern": has_null_then_code,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("pre_code_gap_days", ascending=False)
    return out


if __name__ == "__main__":
    import sys
    from pathlib import Path
    # 원본 데이터는 농촌진흥청 데이터 이용 서약에 따라 포함하지 않음 --
    # 실제 실행 시 본인이 받은 원본 엑셀 경로로 교체
    sample = Path("./data/sample_category.xlsx")
    df = pd.read_excel(sample, engine="calamine")
    events = code_introduction_events(df)
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(events.head(20))
