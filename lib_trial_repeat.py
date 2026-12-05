"""
Given a resolved item identity (a product_code, or a norm_product text
for pre-code purchases), split each household's (panel_code_new) purchase
history into trial (first-ever purchase) vs repeat (subsequent purchases),
and build the cumulative-adoption curve: how many distinct households have
tried the item by month t since the item's first observed purchase in the
whole panel.

Panel attrition/composition change (confirmed against the panel_type
codebook entry): the panel is NOT a fixed cohort across
2016-2025 in two distinct ways that need different fixes:
  1. Individual attrition -- any household can stop reporting at any time.
     `panel_windows()` + the `panel_windows_df` arg to `repeat_rate()` tell
     "left the panel" apart from "tried it once and genuinely never
     repeated" (which would otherwise bias repeat_rate downward).
  2. Structural regional recomposition -- `panel_type` codes mark
     cohorts from different regions, and the regional mix of the panel
     changes over the period. Comparing periods with different regional
     mixes conflates "adoption changed" with "the population being measured
     changed region." The project's approach: restrict all of stage 2 to the
     panel_type cohorts covering one consistent region for the full span,
     trading some early-period sample size for a consistent, comparable
     population throughout.
`active_household_series()` + `adoption_rate_curve()` below normalize by
how many of (whichever population you fed into panel_windows()) were
actually active at each point in time -- fixing both problems at once, as
long as panel_windows_df was itself built on the same filtered population
you're computing trial/repeat on.
"""
import pandas as pd


def panel_windows(raw_df: pd.DataFrame, panel_col: str = "panel_code_new",
                   date_col: str = "shop_date") -> pd.DataFrame:
    """
    Each household's observed first/last purchase date, used as a proxy for
    its panel membership window. MUST be built from the full cross-category
    panel data (every category a household could have bought in), not from
    one item's or one category's rows -- otherwise a household that kept
    shopping in other categories looks like it left the panel just because
    it stopped buying this particular item/category.
    """
    dates = raw_df[date_col]
    if not pd.api.types.is_datetime64_any_dtype(dates):
        dates = pd.to_datetime(dates, errors="coerce")
    d = raw_df[[panel_col]].assign(_date=dates).dropna()
    return d.groupby(panel_col)["_date"].agg(first_seen="min", last_seen="max")


def trial_repeat_table(df: pd.DataFrame, item_col: str, panel_col: str = "panel_code_new",
                        date_col: str = "shop_date") -> pd.DataFrame:
    """
    Returns one row per (item, panel, purchase) with:
      - purchase_seq: 1 = trial, 2+ = repeat
      - is_trial: bool
      - days_since_item_intro: days between this purchase and the item's
        first-ever purchase date across the whole panel (item age at time
        of this purchase)
    """
    d = df.dropna(subset=[date_col, item_col, panel_col]).copy()
    d = d.sort_values([item_col, panel_col, date_col])
    d["purchase_seq"] = d.groupby([item_col, panel_col]).cumcount() + 1
    d["is_trial"] = d["purchase_seq"] == 1

    item_intro = d.groupby(item_col)[date_col].min().rename("item_intro_date")
    d = d.join(item_intro, on=item_col)
    d["days_since_item_intro"] = (d[date_col] - d["item_intro_date"]).dt.days
    return d


def adoption_curve(trial_repeat_df: pd.DataFrame, item_col: str, bucket: str = "M") -> pd.DataFrame:
    """
    Cumulative count of distinct households that have made their trial
    purchase, by time bucket since item introduction (default monthly).
    One row per (item, period_index).
    """
    triers = trial_repeat_df[trial_repeat_df["is_trial"]].copy()
    if bucket == "M":
        triers["period_idx"] = (triers["days_since_item_intro"] // 30).astype(int)
    else:
        triers["period_idx"] = triers["days_since_item_intro"]

    counts = (
        triers.groupby([item_col, "period_idx"]).size()
        .rename("new_triers").reset_index()
        .sort_values([item_col, "period_idx"])
    )
    counts["cum_triers"] = counts.groupby(item_col)["new_triers"].cumsum()
    return counts


def active_household_series(panel_windows_df: pd.DataFrame, freq: str = "MS") -> pd.Series:
    """
    Monthly count of households whose observation window (first_seen..
    last_seen, from panel_windows()) covers each calendar month -- the
    population-at-risk denominator adoption_rate_curve() divides by. O(n)
    per month rather than expanding each household's window into rows.
    """
    start = panel_windows_df["first_seen"].min().to_period("M").to_timestamp()
    end = panel_windows_df["last_seen"].max()
    months = pd.date_range(start, end, freq=freq)
    first_seen = panel_windows_df["first_seen"].to_numpy()
    last_seen = panel_windows_df["last_seen"].to_numpy()
    counts = [
        int(((first_seen <= (m + pd.offsets.MonthEnd(0)).to_datetime64()) & (last_seen >= m.to_datetime64())).sum())
        for m in months
    ]
    return pd.Series(counts, index=months, name="active_households")


def adoption_rate_curve(trial_repeat_df: pd.DataFrame, item_col: str, panel_windows_df: pd.DataFrame,
                         bucket: str = "M") -> pd.DataFrame:
    """
    Same cumulative-trier logic as adoption_curve(), but each period_idx row
    also gets `active_households` (from active_household_series(), evaluated
    at that period's real calendar month) and `adoption_rate` =
    cum_triers / active_households. Use this instead of raw cum_triers
    whenever comparing items introduced in different eras -- raw counts
    conflate "more people adopted" with "the panel itself got bigger" (see
    module docstring: the panel's household count changes over time).
    `panel_windows_df` must be built on the SAME population (e.g. the same
    panel_type filter) as `trial_repeat_df`, or the denominator won't match
    who could actually have been a trier.
    """
    base = adoption_curve(trial_repeat_df, item_col, bucket=bucket)
    intro_dates = trial_repeat_df.groupby(item_col)["item_intro_date"].first()
    active_series = active_household_series(panel_windows_df)

    base = base.merge(intro_dates.rename("item_intro_date"), on=item_col, how="left")
    calendar_date = base["item_intro_date"] + pd.to_timedelta(base["period_idx"] * 30, unit="D")
    calendar_month = calendar_date.dt.to_period("M").dt.to_timestamp()
    base["active_households"] = calendar_month.map(active_series)
    base["adoption_rate"] = base["cum_triers"] / base["active_households"]
    return base.drop(columns=["item_intro_date"])


def repeat_rate(trial_repeat_df: pd.DataFrame, item_col: str, panel_windows_df: pd.DataFrame,
                 window_days: int = 180) -> pd.DataFrame:
    """
    For each item: among households that tried it, what fraction repeat-
    purchased within `window_days` of their trial? A low repeat rate =
    item didn't "settle" (정착 실패); high repeat rate = adoption.

    `panel_windows_df` (from `panel_windows()`, built on the full
    cross-category panel data) is required to exclude censored triers: a
    household whose last observed panel activity ends before
    trial_date + window_days hasn't had the chance to repeat yet -- it may
    have simply left the panel, not rejected the item. Counting it as a
    non-repeater would bias repeat_rate downward. Such households are
    dropped from the denominator (`observable_triers`) rather than counted
    as failures; `triers` keeps the uncensored total for reference.
    """
    d = trial_repeat_df
    trial_dates = d.loc[d["is_trial"], [item_col, "panel_code_new", "shop_date"]].rename(
        columns={"shop_date": "trial_date"}
    )
    trial_dates = trial_dates.join(panel_windows_df["last_seen"], on="panel_code_new")
    censored = trial_dates["last_seen"] < (trial_dates["trial_date"] + pd.Timedelta(days=window_days))
    observable = trial_dates.loc[~censored, [item_col, "panel_code_new", "trial_date"]]

    merged = d.merge(observable, on=[item_col, "panel_code_new"])
    merged["gap_days"] = (merged["shop_date"] - merged["trial_date"]).dt.days
    repeated_within = (
        merged[(merged["gap_days"] > 0) & (merged["gap_days"] <= window_days)]
        .groupby(item_col)["panel_code_new"].nunique()
        .rename("repeaters")
    )
    triers_n = trial_dates.groupby(item_col)["panel_code_new"].nunique().rename("triers")
    observable_n = observable.groupby(item_col)["panel_code_new"].nunique().rename("observable_triers")
    out = pd.concat([triers_n, observable_n, repeated_within], axis=1).fillna(0)
    out["repeat_rate"] = out["repeaters"] / out["observable_triers"].replace(0, pd.NA)
    return out.reset_index().sort_values("triers", ascending=False)


if __name__ == "__main__":
    from pathlib import Path
    from lib_code_timeline import prep

    # 원본 데이터는 농촌진흥청 데이터 이용 서약에 따라 포함하지 않음 --
    # 실제 실행 시 본인이 받은 원본 엑셀 경로로 교체
    sample = Path("./data/sample_category.xlsx")
    df = pd.read_excel(sample, engine="calamine")
    df = prep(df)
    df["item_id"] = df["product_code"].fillna("TXT::" + df["norm_product"])

    tr = trial_repeat_table(df, item_col="item_id")
    print("trial/repeat rows:", len(tr), "trials:", tr["is_trial"].sum())

    # Demo-only: panel window built from this single category's rows. Real
    # usage must build it from the FULL cross-category panel data (every
    # scoped category a household could buy in), not one category -- see
    # panel_windows()'s docstring.
    pw = panel_windows(df, date_col="shop_date")
    rr = repeat_rate(tr, item_col="item_id", panel_windows_df=pw)
    print(rr.head(10))

    curve = adoption_curve(tr, item_col="item_id")
    print(curve.head(10))
