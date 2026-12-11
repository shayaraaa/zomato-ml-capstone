"""Part A: clean, check, split, flag, impute, merge, explore and test.

Run from the repository root:  PYTHONPATH=. python scripts/partA_data_audit.py
Writes data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv
and reports/partA_data_audit.md. Prints every number the report quotes.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (MISSING_COLS, check_clean, clean_orders, flag_outliers,
                          impute_train_test, load_raw, missing_cells)

SEED = 42
os.makedirs("reports", exist_ok=True)


def md_table(df, floatfmt="{:.4f}", index=False):
    """Render a DataFrame as a GitHub Markdown table without extra dependencies."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def fmt_p(p):
    return f"{p:.3e}" if p < 1e-4 else f"{p:.4f}"


# ---------------------------------------------------------------- 1-3. clean and check
raw = load_raw()
log = []
clean = clean_orders(raw, log)
check_clean(clean)
print("== Cleaning log ==")
for row in log:
    print(f"{row['step']:<28} rows={row['rows']:>6,} missing={row['missing_cells']:>5,}")
print("Cleaned row count:", len(clean))

# Defect counts for the data-quality table (measured on the de-duplicated raw rows)
dedup = raw.drop_duplicates(keep="first").reset_index(drop=True)
dq = {
    "duplicates": len(raw) - len(dedup),
    "value_as_text": int(dedup["order_value_inr"].astype(str).str.contains("INR").sum()),
    "dmy_dates": int(dedup["order_ts"].str.contains("/").sum()),
    "city_variants": int((dedup["city"] != dedup["city"].str.strip().str.title()
                          .replace({"Bangalore": "Bengaluru"})).sum()),
    "weather_na_text": int((dedup["weather"] == "NA").sum()),
    "zero_items": int((dedup["items"] == 0).sum()),
    "neg_distance": int((pd.to_numeric(dedup["distance_km"]) < 0).sum()),
    "rows_missing_numeric": int(dedup[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1).sum()),
    "out_of_range_dates": int((~clean["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59")).sum()),
}
print("== Data-quality defect counts ==", dq)

# ---------------------------------------------------------------- 4. split, flag, impute
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train = train.reset_index(drop=True)
test = test.reset_index(drop=True)
print(f"Split: train={len(train):,} test={len(test):,} | cancel rate train={train.cancelled.mean():.4f} "
      f"test={test.cancelled.mean():.4f}")

train, test, (lo, hi) = flag_outliers(train, test)
n_out_tr, n_out_te = int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())
print(f"IQR fences (train): low={lo:.2f} high={hi:.2f} | flagged train={n_out_tr} test={n_out_te}")
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
miss_after_split = missing_cells(train) + missing_cells(test)

train_imp, test_imp, fills = impute_train_test(train, test)
print("Imputation values (train):", fills)
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
miss_after_imp = missing_cells(train_imp) + missing_cells(test_imp)

full_log = log + [
    {"step": "Step 5, split 80/20 (train + test)", "rows": len(train) + len(test), "missing_cells": miss_after_split},
    {"step": f"Step 6, outlier flag (train {n_out_tr}, test {n_out_te} flagged, kept)",
     "rows": len(train) + len(test), "missing_cells": missing_cells(train) + missing_cells(test)},
    {"step": "Step 7, imputation (train median / mode)", "rows": len(train_imp) + len(test_imp),
     "missing_cells": miss_after_imp},
]

# ---------------------------------------------------------------- 5. merge and summarise
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv").drop(columns=["city"])  # order city already present
merged = train_imp.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
assert (merged["_merge_restaurant"] == "both").all() and (merged["_merge_customer"] == "both").all()
assert list(merged.columns).count("city") == 1
assert len(merged) == len(train_imp)
print("Merge: all", len(merged), "rows matched both tables")

by_cw = (merged.groupby(["city", "weather"])
         .agg(mean_delivery_min=("delivery_time_min", "mean"), orders=("order_id", "size"),
              cancel_rate=("cancelled", "mean")).reset_index())
over60 = (merged.groupby("city")["delivery_time_min"].apply(lambda s: (s > 60).mean() * 100)
          .rename("pct_over_60").reset_index())
print("== City x weather ==\n", by_cw.round(4).to_string(index=False))
print("== % over 60 min ==\n", over60.round(4).to_string(index=False))

# ---------------------------------------------------------------- 6. NumPy repeat (no row loops)
cities, c_idx = np.unique(merged["city"].to_numpy(), return_inverse=True)
weathers, w_idx = np.unique(merged["weather"].to_numpy(), return_inverse=True)
eta = merged["delivery_time_min"].to_numpy()
cell = c_idx * len(weathers) + w_idx
n_cells = len(cities) * len(weathers)
np_mean = (np.bincount(cell, weights=eta, minlength=n_cells) / np.bincount(cell, minlength=n_cells)
           ).reshape(len(cities), len(weathers))
np_over60 = np.bincount(c_idx, weights=(eta > 60).astype(float)) / np.bincount(c_idx) * 100
pd_mean = by_cw.pivot(index="city", columns="weather", values="mean_delivery_min").loc[cities, weathers].to_numpy()
pd_over60 = over60.set_index("city").loc[cities, "pct_over_60"].to_numpy()
assert np_mean.shape == (5, 3)
diff_mean = float(np.max(np.abs(np_mean - pd_mean)))
diff_over60 = float(np.max(np.abs(np_over60 - pd_over60)))
assert diff_mean < 1e-6 and diff_over60 < 1e-6
print(f"NumPy vs pandas: max diff means={diff_mean:.3e}, over-60={diff_over60:.3e}")

# ---------------------------------------------------------------- 7. explore
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    s = merged[col]
    skew_rows.append({"column": col, "skew_raw": float(stats.skew(s)), "skew_log1p": float(stats.skew(np.log1p(s)))})
skew_df = pd.DataFrame(skew_rows)
print("== Skewness ==\n", skew_df.round(4).to_string(index=False))

merged["hour"] = pd.to_datetime(merged["order_ts"]).dt.hour
corr_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used", "hour",
             "rating", "avg_prep_min", "price_tier", "monthly_orders", "avg_order_value_inr", "promo_share",
             "late_night_share"]
corr = merged[corr_cols].corrwith(merged["delivery_time_min"]).rename("pearson_r")
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3).reset_index()
top3.columns = ["feature", "pearson_r"]
print("== Top 3 correlations with delivery time ==\n", top3.round(4).to_string(index=False))

# ---------------------------------------------------------------- 8. statistical tests
rng = np.random.default_rng(SEED)
clear = merged.loc[merged.weather == "clear", "delivery_time_min"]
rain = merged.loc[merged.weather == "rain", "delivery_time_min"]
sw_clear = stats.shapiro(clear.sample(500, random_state=SEED))
sw_rain = stats.shapiro(rain.sample(500, random_state=SEED))
both_normal = sw_clear.pvalue > 0.05 and sw_rain.pvalue > 0.05
if both_normal:
    t1 = stats.ttest_ind(rain, clear, equal_var=False)
    t1_name, t1_stat, t1_p = "Welch t-test", t1.statistic, t1.pvalue
else:
    t1 = stats.mannwhitneyu(rain, clear, alternative="two-sided")
    t1_name, t1_stat, t1_p = "Mann-Whitney U", t1.statistic, t1.pvalue
print(f"Shapiro clear W={sw_clear.statistic:.4f} p={fmt_p(sw_clear.pvalue)} | rain W={sw_rain.statistic:.4f} "
      f"p={fmt_p(sw_rain.pvalue)} -> {t1_name}: stat={t1_stat:.2f} p={fmt_p(t1_p)} | median clear="
      f"{clear.median():.2f} rain={rain.median():.2f}")

city_groups = [g["delivery_time_min"].to_numpy() for _, g in merged.groupby("city")]
city_sw = {c: stats.shapiro(g.sample(min(500, len(g)), random_state=SEED)["delivery_time_min"]).pvalue
           for c, g in merged.groupby("city")}
cities_normal = all(p > 0.05 for p in city_sw.values())
if cities_normal:
    t2 = stats.f_oneway(*city_groups)
    t2_name = "one-way ANOVA"
else:
    t2 = stats.kruskal(*city_groups)
    t2_name = "Kruskal-Wallis H"
city_medians = merged.groupby("city")["delivery_time_min"].median()
print(f"City Shapiro p-values: { {k: fmt_p(v) for k, v in city_sw.items()} } -> {t2_name}: "
      f"stat={t2.statistic:.3f} p={fmt_p(t2.pvalue)}")
print("City medians:", city_medians.round(2).to_dict())

observed = pd.crosstab(merged["payment_mode"], merged["cancelled"])
chi2, chi_p, chi_dof, expected = stats.chi2_contingency(observed)
expected_df = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
cancel_by_pay = merged.groupby("payment_mode")["cancelled"].mean()
print(f"Chi-square payment x cancelled: chi2={chi2:.3f} dof={chi_dof} p={fmt_p(chi_p)}")
print("Cancel rate by payment:", cancel_by_pay.round(4).to_dict())

eta_all = merged["delivery_time_min"]
m, s, n = eta_all.mean(), eta_all.std(ddof=1), len(eta_all)
ci_lo, ci_hi = m - 1.96 * s / np.sqrt(n), m + 1.96 * s / np.sqrt(n)
print(f"Mean delivery time {m:.3f} (s={s:.3f}, n={n}) 95% CI [{ci_lo:.3f}, {ci_hi:.3f}]")

# ---------------------------------------------------------------- write report
log_df = pd.DataFrame(full_log).rename(columns={"step": "After", "rows": "Rows", "missing_cells": "Missing cells"})
dq_df = pd.DataFrame([
    {"dimension": "Accuracy", "defect": "Order value stored as text such as 'INR 1,240'",
     "rows_affected": dq["value_as_text"], "fixed_by": "Step 3 (strip 'INR' and commas, convert to number)"},
    {"dimension": "Accuracy", "defect": "Impossible values: 0 items or distance -1 km",
     "rows_affected": dq["zero_items"] + dq["neg_distance"], "fixed_by": "Step 4 (rows removed)"},
    {"dimension": "Completeness", "defect": "Missing distance / prep time / rider load",
     "rows_affected": dq["rows_missing_numeric"], "fixed_by": "Step 7 (training median, after the split)"},
    {"dimension": "Completeness", "defect": "Missing weather written as the text 'NA'",
     "rows_affected": dq["weather_na_text"], "fixed_by": "Step 2 (made a real NaN), Step 7 (training mode)"},
    {"dimension": "Consistency", "defect": "City case, stray spaces and 'Bangalore'",
     "rows_affected": dq["city_variants"], "fixed_by": "Step 2 (trim, title case, Bangalore -> Bengaluru)"},
    {"dimension": "Consistency", "defect": "Dates in dd/mm/YYYY HH:MM next to YYYY-mm-dd HH:MM",
     "rows_affected": dq["dmy_dates"], "fixed_by": "Step 3 (each format parsed with its own pattern)"},
    {"dimension": "Consistency", "defect": "Exact duplicate rows",
     "rows_affected": dq["duplicates"], "fixed_by": "Step 1 (keep first)"},
    {"dimension": "Timeliness", "defect": "Dates outside 2026-01-01 to 2026-04-30",
     "rows_affected": dq["out_of_range_dates"], "fixed_by": "None found, 0 rows (assert check)"},
])
fills_txt = ", ".join(f"`{k}` = {v:.2f}" if isinstance(v, float) else f"`{k}` = {v}" for k, v in fills.items())

decision_1 = ("Rain orders are slower, so the app should add a rain buffer to promised times."
              if t1_p < 0.05 else "No evidence rain changes delivery time, so no rain buffer is needed.")
decision_2 = ("Cities differ, so ETA targets and rider staffing should be set per city."
              if t2.pvalue < 0.05 else
              "Cities do not differ significantly, so one company-wide ETA target and rider staffing rule is fine; "
              "city should not be expected to carry much signal on its own.")
decision_3 = ("Payment mode is associated with cancellation, so the cancellation model should use it and COD "
              "orders deserve closer watching." if chi_p < 0.05 else
              "No association found, so payment mode alone should not drive cancellation handling.")

report = f"""# Part A: Data audit

All numbers below are printed by `PYTHONPATH=. python scripts/partA_data_audit.py`.

## 1. Cleaning log

Missing cells count only `distance_km`, `prep_time_min`, `rider_load` and `weather`. Rows for steps 5 to 7 are
train + test together.

{md_table(log_df)}

Cleaned row count: **{len(clean):,}**. All assert checks in `check_clean` pass: no duplicates, exactly five cities,
items at least 1, distance positive where present, every date parsed and inside 2026-01-01 00:00 to 2026-04-30 23:59,
order value numeric.

## 2. Split, outlier flag and imputation

* Split 80/20, stratified on `cancelled`, seed 42: **{len(train):,}** train and **{len(test):,}** test rows.
  Cancellation rate is {train.cancelled.mean():.4f} in train and {test.cancelled.mean():.4f} in test.
* The split happened **before** any statistic was calculated. The IQR fences, medians and the weather mode were
  learned from the training set only, then applied unchanged to the test set. The test set was never used to learn
  a statistic.
* `is_value_outlier` uses training fences [{lo:.2f}, {hi:.2f}] INR on `order_value_inr`. Flagged rows:
  **{n_out_tr}** in train and **{n_out_te}** in test. They are kept, not removed.
* Fill values learned on train: {fills_txt}.
* `train.csv` / `test.csv` keep missing values; `train_imputed.csv` / `test_imputed.csv` have none (asserted).

## 3. Merge and summary tables (imputed training set)

Left joins to `restaurants.csv` and `customers.csv` with indicators `_merge_restaurant` and `_merge_customer`;
every one of the {len(merged):,} rows matched both. The customer `city` column was dropped before the join so
there is a single `city` column.

### Delivery time, orders and cancellation rate by city and weather

{md_table(by_cw)}

### Share of orders over 60 minutes, by city

{md_table(over60)}

NumPy recomputation with `np.unique` + `np.bincount` (no row loops) matches pandas: largest difference
{diff_mean:.3e} for the 5 x 3 means and {diff_over60:.3e} for the over-60 percentages (both below 1e-6).

## 4. Exploration

### Skewness before and after log1p

{md_table(skew_df)}

### Three features most correlated with delivery time (Pearson)

{md_table(top3)}

### Data quality

{md_table(dq_df)}

## 5. Statistical tests (imputed training set, alpha = 0.05)

### 5.1 Clear vs rain delivery time

* H0: delivery time has the same distribution in clear and rain. H1: the distributions differ.
* Shapiro-Wilk on 500 random rows each: clear W = {sw_clear.statistic:.4f}, p = {fmt_p(sw_clear.pvalue)};
  rain W = {sw_rain.statistic:.4f}, p = {fmt_p(sw_rain.pvalue)}.
  {"Both look normal, so a Welch t-test is used." if both_normal else
   "At least one sample is not normal (p < 0.05), so the non-parametric Mann-Whitney U test is used; it compares ranks and does not need normality."}
* {t1_name}: statistic = {t1_stat:.2f}, p = {fmt_p(t1_p)} → {"reject H0" if t1_p < 0.05 else "fail to reject H0"} at 0.05.
  Median clear = {clear.median():.2f} min, rain = {rain.median():.2f} min.
* Business decision: {decision_1}
* Type I error here: concluding rain slows deliveries when it does not, so customers get needlessly padded ETAs.
  Type II error: missing a real rain slowdown, so rainy-day ETAs are too optimistic and customers are let down.

### 5.2 Five cities

* H0: delivery time has the same distribution in all five cities. H1: at least one city differs.
* Shapiro-Wilk p-values per city: {", ".join(f"{k} {fmt_p(v)}" for k, v in city_sw.items())}.
  {"All look normal, so one-way ANOVA is used." if cities_normal else "Not all are normal, so Kruskal-Wallis is used instead of ANOVA."}
* {t2_name}: statistic = {t2.statistic:.3f}, p = {fmt_p(t2.pvalue)} → {"reject H0" if t2.pvalue < 0.05 else "fail to reject H0"}.
  City medians (min): {", ".join(f"{k} {v:.2f}" for k, v in city_medians.items())}.
* Business decision: {decision_2}

### 5.3 Payment mode vs cancellation

* H0: payment mode and cancellation are independent. H1: they are associated.
* Chi-square = {chi2:.3f}, dof = {chi_dof}, p = {fmt_p(chi_p)} → {"reject H0" if chi_p < 0.05 else "fail to reject H0"}.

Observed:

{md_table(observed.rename(columns={0: "not_cancelled", 1: "cancelled"}), index=True)}

Expected under independence:

{md_table(expected_df.rename(columns={0: "not_cancelled", 1: "cancelled"}), floatfmt="{:.2f}", index=True)}

Cancellation rate by payment mode: {", ".join(f"{k} {v:.4f}" for k, v in cancel_by_pay.items())}.

* Business decision: {decision_3}
* Association is not cause: COD customers may differ in other ways (order size, distance, time of day), so the
  link could come from those factors. Only a controlled experiment could show that payment mode itself causes
  cancellations.

### 5.4 Average delivery time

* Mean = {m:.3f} min, s = {s:.3f}, n = {n:,}. 95% CI = mean ± 1.96 × s / √n = **[{ci_lo:.3f}, {ci_hi:.3f}]** min.
* Meaning: if we repeated this sampling many times, about 95% of intervals built this way would contain the true
  average delivery time. It is a range for the average, not a range for individual orders.
"""
with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write(report)
print("Wrote reports/partA_data_audit.md")
