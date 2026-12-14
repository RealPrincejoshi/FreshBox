# Generated from 01_data_audit.ipynb; edit the notebook, then regenerate.
from IPython.display import display
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])

# Notebook cell 5
import os
from pathlib import Path
if Path.cwd().name == "notebooks" and Path("../data/raw").is_dir():
    os.chdir("..")

import pandas as pd
import numpy as np
from pathlib import Path

# Notebook cell 6
BASE = Path("/kaggle/input/datasets/princeencodedots/fresh-box")
if not (BASE / "customers.csv").is_file():
    BASE = Path("/kaggle/input/datasets/princeencodedots/freshbox-dataset")

# Notebook cell 7
if not (BASE / "customers.csv").is_file():
    BASE = Path("data/raw")
if not (BASE / "customers.csv").is_file():
    BASE = Path("../data/raw")


# Notebook cell 8
if not (BASE / "customers.csv").is_file():
    BASE = Path(".")

# Notebook cell 9
# List the 5 raw CSV files required for Phase 1
required_files = [
    "customers.csv",
    "monthly_activity.csv",
    "daily_city_orders.csv",
    "labels_train.csv",
    "test_features.csv",
]

# Collect any required file not found inside BASE
missing_files = [name for name in required_files if not (BASE / name).is_file()]

# Stop immediately and list all missing filenames if any are absent
assert not missing_files, f"Missing source files: {missing_files}"

# Print the full folder path being used
print("Input folder:", BASE.resolve())

# Notebook cell 10
PROJECT_DIR = Path(".")
(PROJECT_DIR / "data/processed").mkdir(parents=True, exist_ok=True)
(PROJECT_DIR / "reports").mkdir(parents=True, exist_ok=True)

# Notebook cell 12
cs = pd.read_csv(BASE / "customers.csv")
print("Loaded customers:", cs.shape)

# Notebook cell 14
cs.head()

# Notebook cell 15
print("Shape (rows, cols):", cs.shape)

# Notebook cell 16
cs.info()

# Notebook cell 17
print("Exact duplicate rows:", cs.duplicated().sum())
print("Unique customer IDs:", cs["customer_id"].nunique())
print("Missing values:\n", cs.isna().sum())

# Notebook cell 18
cs.describe()

# Notebook cell 20
cs["household_size"].value_counts().sort_index()

# Notebook cell 22
print("Rows with 99:", (cs["household_size"] == 99).sum())

# Notebook cell 24
print("Unique cities found:", cs["city"].nunique())
print(cs["city"].unique())

# Notebook cell 25
cs["city"].value_counts()

# Notebook cell 26
print("city_tier values:", cs["city_tier"].unique())

# Notebook cell 28
cs["signup_date"].dtype

# Notebook cell 29
dates = pd.to_datetime(cs["signup_date"], format="%Y-%m-%d", errors="coerce")

# Notebook cell 30
bad_date = dates.isna()
bad_text = dates.dt.strftime("%Y-%m-%d") != cs["signup_date"]
too_late = dates > "2026-03-31"

# Notebook cell 31
date_issues = bad_date | bad_text | too_late
print("Earliest:", dates.min(), "| Latest:", dates.max())
print("Flagged date rows:", date_issues.sum())

# Notebook cell 33
print("age_band:", cs["age_band"].unique())
print("plan_type:", cs["plan_type"].unique())

# Notebook cell 34
print("acquisition_channel:", cs["acquisition_channel"].unique())
print("diet_preference:", cs["diet_preference"].unique())

# Notebook cell 35
for col in ["age_band", "plan_type", "acquisition_channel", "diet_preference"]:
    print(col, "missing:", cs[col].isna().sum(), "extra spaces:", cs[col].ne(cs[col].str.strip()).sum())

# Notebook cell 38
issues_log = []

# Notebook cell 39
issues_log.append({
    "issue_id": "ISS-01", "file": "customers.csv", "column": "household_size",
    "quality_dimension": "Completeness", "rows_affected": int((cs["household_size"] == 99).sum()),
    "count_basis": "unique customers", "status": "Fixed",
    "problem": "Observed household sizes are 1 to 6; 69 rows have 99 (suspected missing-value sentinel).",
    "action": "Keep household_size blank (pd.NA) using Int64 and set household_size_is_missing to 1."
})

# Notebook cell 40
official_cities = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Pune",
                   "Ahmedabad", "Kolkata", "Jaipur", "Indore", "Lucknow", "Kochi"]

# Notebook cell 41
issues_log.append({
    "issue_id": "ISS-02", "file": "customers.csv", "column": "city",
    "quality_dimension": "Consistency", "rows_affected": int((~cs["city"].isin(official_cities)).sum()),
    "count_basis": "unique customers", "status": "Fixed",
    "problem": "19 city strings instead of 12 (spaces, casing, Bombay/Bangalore/New Delhi).",
    "action": "Strip spaces, title-case, map synonyms to 12 official cities."
})

# Notebook cell 42
issues_log.append({
    "issue_id": "ISS-03", "file": "customers.csv", "column": "signup_date",
    "quality_dimension": "Datatype preparation", "rows_affected": int(len(cs)),
    "count_basis": "unique customers", "status": "Prepared",
    "problem": "Valid date strings require datetime parsing for analysis.",
    "action": "Convert signup_date column using pd.to_datetime()."
})

# Notebook cell 43
issues_df = pd.DataFrame(issues_log)
issues_df

# Notebook cell 45
cs_clean = cs.copy()

# Notebook cell 47
cs_clean["household_size"] = cs_clean["household_size"].replace(99, np.nan)
cs_clean["household_size"] = cs_clean["household_size"].astype("Int64")
cs_clean["household_size_is_missing"] = cs_clean["household_size"].isna().astype(int)

# Notebook cell 49
print("BEFORE -> Max:", cs["household_size"].max(),
      "| Mean:", round(cs["household_size"].mean(), 2))

print("AFTER -> Max:", cs_clean["household_size"].max(),
      "| Mean:", round(cs_clean["household_size"].mean(), 2))

print("Dtype now:", cs_clean["household_size"].dtype)

# Notebook cell 50
cs_clean["household_size"].value_counts(dropna=False).sort_index()

# Notebook cell 52
city_map = {"Bombay": "Mumbai", "Bangalore": "Bengaluru", "New Delhi": "Delhi"}

cs_clean["city"] = cs_clean["city"].str.strip()
cs_clean["city"] = cs_clean["city"].str.title()
cs_clean["city"] = cs_clean["city"].replace(city_map)

# Notebook cell 54
print("BEFORE -> Unique cities:", cs["city"].nunique())
print("AFTER  -> Unique cities:", cs_clean["city"].nunique())

# Notebook cell 55
pd.crosstab(cs_clean["city"], cs_clean["city_tier"])

# Notebook cell 57
cs_clean["signup_date"] = pd.to_datetime(cs_clean["signup_date"], format="%Y-%m-%d")
print("signup_date dtype:", cs_clean["signup_date"].dtype)

# Notebook cell 59
raw_missing = cs["household_size"].isna() | (cs["household_size"] == 99)

print("Rows before:", len(cs))
print("Rows after:", len(cs_clean))
print("Expected nulls:", raw_missing.sum())
print("Actual nulls:", cs_clean["household_size"].isna().sum())

# Notebook cell 60
assert (cs_clean["household_size"].isna() == raw_missing).all()
assert (cs_clean["household_size_is_missing"] == raw_missing).all()

# Notebook cell 61
assert cs_clean["customer_id"].is_unique
assert cs_clean["city_tier"].isin([1, 2]).all()
assert cs_clean["plan_type"].isin(["2 meals", "3 meals", "4 meals"]).all()

# Notebook cell 62
assert date_issues.sum() == 0
assert pd.api.types.is_datetime64_any_dtype(cs_clean["signup_date"])
assert set(cs_clean["city"]) == set(official_cities)
assert cs_clean["customer_id"].notna().all()
assert len(cs_clean) == len(cs)

# Notebook cell 64
cs_clean.to_csv(PROJECT_DIR / "data/processed/customers_clean.csv", index=False)
issues_df.to_csv(PROJECT_DIR / "reports/issues_log_customers.csv", index=False)
print("Saved customers_clean.csv and issues_log_customers.csv!")

# Notebook cell 66
(cs_clean["city"].value_counts(normalize = True) * 100).round(1)

# Notebook cell 68
(cs_clean["city_tier"].value_counts(normalize=True) * 100).round(1)

# Notebook cell 70
(cs_clean["plan_type"].value_counts(normalize=True) * 100).round(1)

# Notebook cell 71
(cs_clean["acquisition_channel"].value_counts(normalize=True) * 100).round(1)

# Notebook cell 75
ma = pd.read_csv(BASE / "monthly_activity.csv")
print("Loaded successfully!")

# Notebook cell 77
ma.head()

# Notebook cell 78
ma.info()

# Notebook cell 79
ma.describe()

# Notebook cell 80
ma.loc[ma["avg_rating"] > 5].head()

# Notebook cell 81
(ma['avg_rating'] > 5).sum()

# Notebook cell 82
print("Missing values:\n", ma.isna().sum())
print("Total missing values:", ma.isna().sum().sum())

# Notebook cell 83
missing_count = ma.isna().sum()
total_rows = len(ma)

missing_pct = (missing_count / total_rows) * 100
missing_pct

# Notebook cell 84
print("Exact duplicate rows:", ma.duplicated().sum())
print("Duplicate (customer_id, month) pairs:", ma.duplicated(subset=["customer_id", "month"]).sum())

# Notebook cell 85
assert not ma.drop_duplicates().duplicated(["customer_id", "month"]).any(), "Conflicting customer-month records"

# Notebook cell 86
duplicates = ma.duplicated(subset=["customer_id", "month"], keep=False)
duplicate_rows = ma[duplicates]
duplicate_rows = duplicate_rows.sort_values(["customer_id", "month"])
duplicate_rows.head(6)

# Notebook cell 87
print("Unique months:", sorted(ma["month"].unique().tolist()))

# Notebook cell 88
print("Unique customers in ma:", ma["customer_id"].nunique(), "| in cs_clean:", cs_clean["customer_id"].nunique())

# Notebook cell 89
print("ma IDs missing from cs_clean:", (~ma["customer_id"].isin(cs_clean["customer_id"])).sum())

# Notebook cell 91
print("Months 1-7 with rating > 5:", ((ma["month"] <= 7) & (ma["avg_rating"] > 5)).sum())
print("Months 8-14 with rating <= 5:", ((ma["month"] >= 8) & (ma["avg_rating"] <= 5)).sum())

# Notebook cell 92
print("Blank rating % when orders == 0:", round(ma[ma["orders"] == 0]["avg_rating"].isna().mean() * 100, 1))
print("Blank rating % when orders >  0:", round(ma[ma["orders"] > 0]["avg_rating"].isna().mean() * 100, 1))

# Notebook cell 93
ma.groupby("month")["avg_rating"].agg(["count", "min", "mean", "max"]).round(2)

# Notebook cell 96
ma.groupby("month")[["order_value_inr", "discount_used_inr"]].max()

# Notebook cell 97
print("Max order_value <= 20k:", ma.loc[ma["order_value_inr"] <= 20000, "order_value_inr"].max())
print("Min order_value >  20k:", ma.loc[ma["order_value_inr"] > 20000, "order_value_inr"].min())
print("Rows with order_value > 20k:", (ma["order_value_inr"] > 20000).sum())

# Notebook cell 98
ma[ma["order_value_inr"] > 20000][["customer_id", "month", "orders", "order_value_inr", "discount_used_inr"]].head(5)

# Notebook cell 99
print("Max discount when order_value <= 20k:",
      ma.loc[ma["order_value_inr"] <= 20000, "discount_used_inr"].max())

print("Negative order_value:", (ma["order_value_inr"] < 0).sum(),
      "| Negative discount:", (ma["discount_used_inr"] < 0).sum())

# Notebook cell 100
m9_11 = ma[ma["month"].isin([9, 10, 11])]

print("Total rows in M9-11:", len(m9_11),
      "| Paise rows (>20k):", (m9_11["order_value_inr"] > 20000).sum())

# Notebook cell 101
paise_cities = ma[ma["order_value_inr"] > 20000].merge(
    cs_clean[["customer_id", "city"]], on="customer_id"
)

print(paise_cities["city"].value_counts())

# Notebook cell 104
ma["delivery_delays"].value_counts(dropna=False).sort_index()

# Notebook cell 105
ma[ma["delivery_delays"] < 0]["month"].value_counts().sort_index()

# Notebook cell 106
neg_delays = ma[ma["delivery_delays"] == -1]

print("When delivery_delays == -1 -> orders == 0:",
      (neg_delays["orders"] == 0).sum(),
      "| orders > 0:", (neg_delays["orders"] > 0).sum())

# Notebook cell 107
print("Rows where delivery_delays > orders:",
      (ma["delivery_delays"] > ma["orders"]).sum())

ma[ma["delivery_delays"] > ma["orders"]][
    ["customer_id", "month", "orders", "delivery_delays", "avg_rating", "support_tickets"]
].head(5)

# Notebook cell 110
login_dt = pd.to_datetime(ma["last_login_date"], format="%Y-%m-%d", errors="coerce")
print("Raw nulls:", ma["last_login_date"].isna().sum())
print("Parse failures:", (login_dt.isna() & ma["last_login_date"].notna()).sum())
print("Earliest:", login_dt.min(), "Latest:", login_dt.max())
print("After historical cutoff:", (login_dt > "2026-02-28").sum())

# Notebook cell 112
snapshot_period = pd.PeriodIndex.from_fields(year=2025 + (ma["month"] - 1) // 12, month=(ma["month"] - 1) % 12 + 1, freq="M")
future_login = login_dt.dt.to_period("M") > snapshot_period
print("Raw future-login rows:", future_login.sum())
print("Deduplicated future-login rows:", (future_login & ~ma.duplicated()).sum())

# Notebook cell 113
dates_per_cust = ma.groupby("customer_id")["last_login_date"].nunique(dropna=True)
print(dates_per_cust.value_counts().sort_index())

# Notebook cell 114
ma[ma["customer_id"] == "FB101100"][["customer_id", "month", "orders", "app_sessions", "last_login_date"]].head(6)

# Notebook cell 115
missing_login = ma[ma["last_login_date"].isna()]

print("Missing login rows:", len(missing_login),
      "| Unique customers:", missing_login["customer_id"].nunique())

print("App sessions counts on missing rows:",
      missing_login["app_sessions"].value_counts().head().to_dict())

missing_login[
    ["customer_id", "month", "orders", "app_sessions", "last_login_date"]
].head(5)

# Notebook cell 118
ma_dedup = ma.drop_duplicates(keep="first")

# Notebook cell 119
ma_issues_log = []

# Notebook cell 120
ma_issues_log.append({
    "issue_id": "ISS-04", "file": "monthly_activity.csv", "column": "all (customer_id, month)",
    "quality_dimension": "Uniqueness", "rows_affected": int(ma.duplicated().sum()),
    "count_basis": "raw duplicate rows", "status": "Fixed",
    "problem": "420 exact duplicate (customer_id, month) rows.",
    "action": "Drop exact duplicate rows keeping first occurrence."
    })

# Notebook cell 121
ma_issues_log.append({
    "issue_id": "ISS-05", "file": "monthly_activity.csv", "column": "avg_rating",
    "quality_dimension": "Accuracy", "rows_affected": int(((ma_dedup["month"] >= 8) & ma_dedup["avg_rating"].notna()).sum()),
    "count_basis": "unique customer-months (post-dedup)", "status": "Fixed",
    "problem": "Evidence suggests scale shifted from 1-5 (M1-M7) to 1-10 (M8-M14), including low ratings <= 5.0.",
    "action": "Divide avg_rating by 2 for all rows where month >= 8."
    })

# Notebook cell 122
ma_issues_log.append({
    "issue_id": "ISS-06", "file": "monthly_activity.csv", "column": "avg_rating",
    "quality_dimension": "Completeness", "rows_affected": int(ma_dedup["avg_rating"].isna().sum()),
    "count_basis": "unique customer-months (post-dedup)", "status": "Fixed",
    "problem": "47.26% missing (100% when orders == 0, 43.4% when orders > 0).",
    "action": "Keep NaN (do not impute) and add has_rating (1/0) flag."
    })

# Notebook cell 123
ma_issues_log.append({
    "issue_id": "ISS-07", "file": "monthly_activity.csv", "column": "order_value_inr, discount_used_inr",
    "quality_dimension": "Accuracy", "rows_affected": int((ma_dedup["order_value_inr"] > 20000).sum()),
    "count_basis": "unique customer-months (post-dedup)", "status": "Fixed",
    "problem": "Months 9-11 Kochi records appear to be stored in paise (100x INR; 1,039 unique customer-months, 1,041 raw rows).",
    "action": "Divide both order_value_inr and discount_used_inr by 100 where order_value_inr > 20000; verify Kochi and M9-M11."
    })

# Notebook cell 124
ma_issues_log.append({
    "issue_id": "ISS-08", "file": "monthly_activity.csv", "column": "delivery_delays",
    "quality_dimension": "Completeness", "rows_affected": int((ma_dedup["delivery_delays"] == -1).sum()),
    "count_basis": "unique customer-months (post-dedup)", "status": "Fixed",
    "problem": "Impossible -1 placeholder in Months 3-4 (suspected tracking issue).",
    "action": "Replace -1 with pd.NA (Int64) and set delivery_delays_missing = 1."
    })

# Notebook cell 125
ma_issues_log.append({
    "issue_id": "ISS-09", "file": "monthly_activity.csv", "column": "delivery_delays",
    "quality_dimension": "Validity", "rows_affected": int((ma_dedup["delivery_delays"] > ma_dedup["orders"]).sum()),
    "count_basis": "unique customer-months (post-dedup)", "status": "Fixed",
    "problem": "92 historical customer-months record more delivery_delays than delivered orders.",
    "action": "Keep rows, set delivery_delays to pd.NA (Int64), and set delivery_delays_missing = 1 (2,635 unknown delays total)."
    })

# Notebook cell 126
ma_issues_log.append({
    "issue_id": "ISS-10", "file": "monthly_activity.csv", "column": "last_login_date",
    "quality_dimension": "Validity / Leakage", "rows_affected": int(len(ma_dedup)),
    "count_basis": "unique customer-months (post-dedup)", "status": "Fixed",
    "problem": "Dates repeat across historical months and can exceed the row snapshot month; consistent with a latest-login overwrite.",
    "action": "Drop last_login_date to prevent future data leakage; use app_sessions instead."
    })

# Notebook cell 127
ma_issues_df = pd.DataFrame(ma_issues_log)
ma_issues_df

# Notebook cell 129
ma_clean = ma.copy()
print("Copied ma -> ma_clean:", ma_clean.shape)

# Notebook cell 131
ma_clean = ma_clean.drop_duplicates(keep="first").reset_index(drop=True)

print("BEFORE -> Rows:", len(ma),
      "| Duplicates:", ma.duplicated(subset=["customer_id", "month"]).sum())

print("AFTER -> Rows:", len(ma_clean),
      "| Duplicates:", ma_clean.duplicated(subset=["customer_id", "month"]).sum())

# Notebook cell 132
assert not ma_clean.duplicated(["customer_id", "month"]).any()
assert ma_clean["customer_id"].notna().all()
assert ma_clean["month"].notna().all()

# Notebook cell 134
ma_clean = ma_clean.drop(columns=["last_login_date"])

print("BEFORE -> Cols:", ma.shape[1],
      "| Has last_login_date:", "last_login_date" in ma.columns)

print("AFTER -> Cols:", ma_clean.shape[1],
      "| Has last_login_date:", "last_login_date" in ma_clean.columns)

# Notebook cell 136
ma_dedup = ma.drop_duplicates().reset_index(drop=True)

rating_mask = ma_clean["month"] >= 8

ma_clean.loc[rating_mask, "avg_rating"] = (
    ma_dedup.loc[rating_mask, "avg_rating"] / 2
).round(2)

# Notebook cell 137
print("BEFORE -> M1-7 mean:", round(ma.loc[ma["month"] <= 7, "avg_rating"].mean(), 2),
      "| M8-14 mean:", round(ma.loc[ma["month"] >= 8, "avg_rating"].mean(), 2),
      "| Max:", ma["avg_rating"].max())

# Notebook cell 138
print("AFTER  -> M1-7 mean:", round(ma_clean.loc[ma_clean["month"] <= 7, "avg_rating"].mean(), 2),
      "| M8-14 mean:", round(ma_clean.loc[ma_clean["month"] >= 8, "avg_rating"].mean(), 2),
      "| Max:", ma_clean["avg_rating"].max())

# Notebook cell 140
paise_mask = ma_clean["order_value_inr"] > 20000

customer_city = ma_clean["customer_id"].map(
    cs_clean.set_index("customer_id")["city"]
)

expected_group = (customer_city == "Kochi") & ma_clean["month"].isin([9, 10, 11])

assert expected_group[paise_mask].all(), "Unexpected currency outlier group"

ma_clean.loc[paise_mask, ["order_value_inr", "discount_used_inr"]] /= 100

# Notebook cell 141
print("Before / after max spend:",
      ma["order_value_inr"].max(), ma_clean["order_value_inr"].max())

print("Before / after max discount:",
      ma["discount_used_inr"].max(), ma_clean["discount_used_inr"].max())

print("Corrected rows:", paise_mask.sum())

# Notebook cell 143
ma_clean["has_rating"] = ma_clean["avg_rating"].notna().astype(int)

print(ma_clean["has_rating"].value_counts().sort_index())
print("Nulls in avg_rating:", ma_clean["avg_rating"].isna().sum(),
      "| has_rating == 0:", (ma_clean["has_rating"] == 0).sum())

# Notebook cell 145
ma_clean["delivery_delays"] = ma_clean["delivery_delays"].astype("Int64")
bad_delay = (ma_clean["delivery_delays"] == -1) | (ma_clean["delivery_delays"] > ma_clean["orders"])
ma_clean.loc[bad_delay.fillna(False), "delivery_delays"] = pd.NA
ma_clean["delivery_delays_missing"] = ma_clean["delivery_delays"].isna().astype(int)

# Notebook cell 146
print("BEFORE -> Min:", ma["delivery_delays"].min(),
      "| Delays > orders:", (ma["delivery_delays"] > ma["orders"]).sum())

print("AFTER -> Min:", ma_clean["delivery_delays"].min(),
      "| Unknown delays (expected 2635):", ma_clean["delivery_delays_missing"].sum())

print(ma_clean["delivery_delays"].value_counts(dropna=False).sort_index())

# Notebook cell 148
print("Rows:", len(ma), "->", len(ma_clean))

print("Columns:", ma.shape[1], "->", ma_clean.shape[1])

print("Duplicates:", ma.duplicated(["customer_id", "month"]).sum(),
      "->", ma_clean.duplicated(["customer_id", "month"]).sum())

print("Rating max:", ma["avg_rating"].max(),
      "->", ma_clean["avg_rating"].max())

print("Rating M8-14:", round(ma.loc[ma["month"] >= 8, "avg_rating"].mean(), 2),
      "->", round(ma_clean.loc[ma_clean["month"] >= 8, "avg_rating"].mean(), 2))

# Notebook cell 149
print("Max order ₹:  ", ma["order_value_inr"].max(), "->", ma_clean["order_value_inr"].max())
print("Max disc  ₹:  ", ma["discount_used_inr"].max(), "->", ma_clean["discount_used_inr"].max())
print("Delay min:    ", ma["delivery_delays"].min(), "->", ma_clean["delivery_delays"].min())

# Notebook cell 150
assert len(ma_clean) == len(ma) - ma.duplicated().sum()
assert ma_clean.duplicated(["customer_id", "month"]).sum() == 0
assert "last_login_date" not in ma_clean.columns

assert ma_clean["avg_rating"].dropna().between(1.0, 5.0).all()

# Notebook cell 151
assert (ma_clean["avg_rating"].notna() == (ma_clean["has_rating"] == 1)).all()

assert ma_clean["order_value_inr"].between(0, 20000).all()
assert ma_clean["discount_used_inr"].between(0, 2000).all()

# Notebook cell 152
valid_delays = ma_clean["delivery_delays"].notna()
assert (ma_clean.loc[valid_delays, "delivery_delays"] >= 0).all()
assert (ma_clean.loc[valid_delays, "delivery_delays"] <= ma_clean.loc[valid_delays, "orders"]).all()
assert ma_clean["delivery_delays_missing"].sum() == 2635

# Notebook cell 153
assert (ma_clean["delivery_delays"].isna() == (ma_clean["delivery_delays_missing"] == 1)).all()

assert ma_clean["month"].isin(range(1, 15)).all()
assert ma_clean["customer_id"].isin(cs_clean["customer_id"]).all()

# Notebook cell 154
print("ALL 13 ASSERTION CHECKS PASSED!")

# Notebook cell 155
for col in ["orders", "skipped_weeks", "support_tickets", "payment_failures", "app_sessions"]:
    assert ma_clean[col].notna().all() and ma_clean[col].ge(0).all(), col

# Notebook cell 157
ma_clean.to_csv(PROJECT_DIR / "data/processed/monthly_activity_clean.csv", index=False)
ma_issues_df.to_csv(PROJECT_DIR / "reports/issues_log_monthly_activity.csv", index=False)
print("Saved monthly_activity_clean.csv and issues_log_monthly_activity.csv!")
ma_clean.dtypes

# Notebook cell 159
ma_clean.describe().round(2)

# Notebook cell 160
ma_clean.groupby("month").agg(
    active_customers=("customer_id", "nunique"),
    avg_orders=("orders", "mean"),
    avg_order_inr=("order_value_inr", "mean"),
    avg_rating=("avg_rating", "mean")
).round(2)

# Notebook cell 161
print("Rated months %:", round(ma_clean["has_rating"].mean() * 100, 1))
print("Any skipped week %:", round((ma_clean["skipped_weeks"] > 0).mean() * 100, 1))
print("Any delay % among known delay counts:", round((ma_clean["delivery_delays"].dropna() > 0).mean() * 100, 1))
print("Any support ticket %:", round((ma_clean["support_tickets"] > 0).mean() * 100, 1))
print("Any payment failure %:", round((ma_clean["payment_failures"] > 0).mean() * 100, 1))

# Notebook cell 162


# Notebook cell 164
monthly_churn_context = ma_clean.groupby("month")["customer_id"].nunique()
print("Active customers at M1 and M14:", monthly_churn_context.loc[1], monthly_churn_context.loc[14])

# Notebook cell 166
dco = pd.read_csv(BASE / "daily_city_orders.csv")
print("Shape (rows, cols):", dco.shape)
display(dco.head())
display(dco.tail())

# Notebook cell 168
dco.info()

# Notebook cell 169
print("\nMissing values:\n", dco.isna().sum())
print("\nExact duplicate rows:", dco.duplicated().sum())

# Notebook cell 170
dco.describe(include="all").round(2)

# Notebook cell 172
dco["city"].value_counts()

# Notebook cell 173
print("Duplicate (date, city) pairs:", dco.duplicated(["date", "city"]).sum())
dco[dco.duplicated(keep=False)].head(6)

# Notebook cell 174
assert not dco.drop_duplicates().duplicated(["date", "city"]).any(), "Conflicting city-day records"

# Notebook cell 175
print("Start:", dco["date"].min(), "| End:", dco["date"].max())

# Notebook cell 176
expected_dates = pd.date_range("2025-01-01", "2026-05-31", freq="D")

observed_dates = pd.to_datetime(dco["date"], format="%Y-%m-%d")

expected_grid = pd.MultiIndex.from_product(
    [official_cities, expected_dates], names=["city", "date"]
)

observed_grid = pd.MultiIndex.from_arrays(
    [dco["city"], observed_dates], names=["city", "date"]
)

missing_dates = expected_grid.difference(observed_grid)

# Notebook cell 177
assert len(observed_grid.difference(expected_grid)) == 0
missing_dates.to_frame(index=False)

# Notebook cell 179
print("Negative orders:", (dco["orders"] < 0).sum())
print("Zero orders:", (dco["orders"] == 0).sum())
dco[dco["orders"] == 0]

# Notebook cell 180
for day in ["2025-06-11", "2025-12-27"]:
    center = pd.Timestamp(day)
    start = center - pd.Timedelta(days=2)
    end = center + pd.Timedelta(days=2)

    nearby = observed_dates.between(start, end)

    display(dco[(dco["city"] == "Chennai") & nearby].sort_values("date"))

# Notebook cell 183
print("Min:", dco["active_subscribers"].min(), "| Max:", dco["active_subscribers"].max())
print("Zero or negative:", (dco["active_subscribers"] <= 0).sum())
print("Orders > active_subscribers:", (dco["orders"] > dco["active_subscribers"]).sum())

# Notebook cell 184
print("\npromotion_running:\n", dco["promotion_running"].value_counts(dropna=False))

# Notebook cell 185
print("\npublic_holiday:\n", dco["public_holiday"].value_counts(dropna=False))

# Notebook cell 187
dco_dedup = dco.drop_duplicates(keep="first")

# Notebook cell 188
dco_issues_log = []

# Notebook cell 189
dco_issues_log.append({
    "issue_id": "ISS-11", "file": "daily_city_orders.csv", "column": "all (date, city)",
    "quality_dimension": "Uniqueness", "rows_affected": int(dco.duplicated().sum()),
    "count_basis": "raw duplicate rows", "status": "Fixed",
    "problem": "12 exact duplicate (date, city) rows, all in Kochi.",
    "action": "Drop exact duplicate rows keeping first occurrence."
    })

# Notebook cell 190
dco_issues_log.append({
    "issue_id": "ISS-12", "file": "daily_city_orders.csv", "column": "date",
    "quality_dimension": "Datatype preparation", "rows_affected": int(len(dco_dedup)),
    "count_basis": "unique city-days (post-dedup)", "status": "Prepared",
    "problem": "Valid date strings require datetime parsing for forecasting.",
    "action": "Convert date column using pd.to_datetime()."
    })

# Notebook cell 191
dco_issues_log.append({
    "issue_id": "ISS-13", "file": "daily_city_orders.csv", "column": "date (Lucknow)",
    "quality_dimension": "Completeness", "rows_affected": len(missing_dates),
    "count_basis": "missing calendar city-days", "status": "Fixed",
    "problem": "Lucknow is missing 8 consecutive calendar days (2025-07-30 to 2025-08-06).",
    "action": "Reindex full 12-city x 516-day grid (6,192 rows), keep missing day values as pd.NA (Int64), add is_missing_day (1/0) flag."
    })

# Notebook cell 192
dco_issues_log.append({
    "issue_id": "ISS-14", "file": "daily_city_orders.csv", "column": "orders (Chennai)",
    "quality_dimension": "Accuracy", "rows_affected": int((dco_dedup["orders"] == 0).sum()),
    "count_basis": "unique city-days (post-dedup)", "status": "Flagged",
    "problem": "2 isolated non-holiday days in Chennai (2025-06-11, 2025-12-27) record 0 orders despite 740-827 subscribers; root cause unknown.",
    "action": "Keep both recorded 0 values intact and add is_zero_order_anomaly (1/0) review flag."
    })

# Notebook cell 193
dco_issues_df = pd.DataFrame(dco_issues_log)
dco_issues_df

# Notebook cell 195
dco_clean = dco.copy()
print("Copied dco -> dco_clean:", dco_clean.shape)

# Notebook cell 197
dco_clean = dco_clean.drop_duplicates(keep="first").reset_index(drop=True)

print("BEFORE -> Rows:", len(dco), "| Duplicates:", dco.duplicated(["date", "city"]).sum())
print("AFTER  -> Rows:", len(dco_clean), "| Duplicates:", dco_clean.duplicated(["date", "city"]).sum())

# Notebook cell 199
dco_clean["date"] = pd.to_datetime(dco_clean["date"], format="%Y-%m-%d")

print("BEFORE -> dtype:", dco["date"].dtype)
print("AFTER  -> dtype:", dco_clean["date"].dtype)

# Notebook cell 201
full_dates = expected_dates

full_grid = pd.MultiIndex.from_product(
    [sorted(official_cities), full_dates], names=["city", "date"]
)

source_grid = pd.MultiIndex.from_frame(dco_clean[["city", "date"]])

assert source_grid.is_unique

missing_mask = full_grid.isin(source_grid) == False

# Notebook cell 202
dco_clean = dco_clean.set_index(["city", "date"])

# Notebook cell 203
dco_clean = dco_clean.reindex(full_grid)
dco_clean = dco_clean.reset_index()

# Notebook cell 204
dco_clean = dco_clean[["date", "city", "orders",
                       "active_subscribers", "promotion_running",
                       "public_holiday"]]

# Notebook cell 205
dco_clean["is_missing_day"] = missing_mask.astype(int)

# Notebook cell 206
for col in ["orders", "active_subscribers", "promotion_running", "public_holiday"]:
    dco_clean[col] = dco_clean[col].astype("Int64")

# Notebook cell 207
print("Total city-days:", len(dco_clean))
print("Flagged missing days:", dco_clean["is_missing_day"].sum())
dco_clean.loc[dco_clean["is_missing_day"].eq(1)]

# Notebook cell 209
zero_mask = (dco_clean["orders"] == 0).fillna(False)
dco_clean["is_zero_order_anomaly"] = zero_mask.astype(int)

print("BEFORE -> Min orders:", dco["orders"].min(), "| Zero-order rows:", (dco["orders"] == 0).sum())
print("AFTER  -> Min orders:", dco_clean["orders"].min(), "| Flagged zero rows (kept as 0):", dco_clean["is_zero_order_anomaly"].sum())

# Notebook cell 210
print("Total <NA> in orders (expected 8 — Lucknow only):", dco_clean["orders"].isna().sum())

# Notebook cell 212
print("Rows:         ", len(dco), "->", len(dco_clean))
print("Columns:      ", dco.shape[1], "->", dco_clean.shape[1])
print("Duplicates:   ", dco.duplicated(["date", "city"]).sum(), "->", dco_clean.duplicated(["date", "city"]).sum())
print("Date dtype:   ", dco["date"].dtype, "->", dco_clean["date"].dtype)
print("Min orders:   ", dco["orders"].min(), "->", dco_clean["orders"].min())

# Notebook cell 213
print("Days per city:", dco_clean["city"].value_counts().unique().tolist())

assert len(dco_clean) == 12 * 516
assert dco_clean.duplicated(["date", "city"]).sum() == 0
assert (dco_clean["city"].value_counts() == 516).all()

# Notebook cell 214
assert dco_clean["city"].isin(official_cities).all()
assert pd.api.types.is_datetime64_any_dtype(dco_clean["date"])

assert dco_clean["is_missing_day"].sum() == 8
assert dco_clean["is_zero_order_anomaly"].sum() == 2

# Notebook cell 215
assert (dco_clean["orders"] == 0).sum() == 2
assert dco_clean["orders"].isna().sum() == 8
assert (dco_clean["orders"].dropna() >= 0).all()

assert (dco_clean["active_subscribers"].dropna() > 0).all()

# Notebook cell 216
assert dco_clean["promotion_running"].dropna().isin([0, 1]).all()
assert dco_clean["public_holiday"].dropna().isin([0, 1]).all()

print("\nALL 13 ASSERTION CHECKS PASSED!")

# Notebook cell 217
assert dco_clean["city"].notna().all()
assert dco_clean["date"].notna().all()
assert dco_clean.loc[dco_clean["is_missing_day"].eq(0), ["orders", "active_subscribers", "promotion_running", "public_holiday"]].notna().all().all()

# Notebook cell 219
dco_clean.to_csv(PROJECT_DIR / "data/processed/daily_city_orders_clean.csv", index=False)
dco_issues_df.to_csv(PROJECT_DIR / "reports/issues_log_daily_city_orders.csv", index=False)

print("Saved daily_city_orders_clean.csv and issues_log_daily_city_orders.csv!")
dco_clean.dtypes

# Notebook cell 221
lt = pd.read_csv(BASE / "labels_train.csv")
print("Shape:", lt.shape)
lt.head()

# Notebook cell 223
lt.info()

# Notebook cell 224
print("\nMissing values:\n", lt.isna().sum())

# Notebook cell 225
print("\nExact duplicate rows:", lt.duplicated().sum())

# Notebook cell 226
print("\nTarget counts:\n", lt["churned_next_month"].value_counts(dropna=False))

# Notebook cell 227
print("\nChurn rate (%):", round(lt["churned_next_month"].mean() * 100, 2))

# Notebook cell 228
print("Snapshot months:", sorted(lt["snapshot_month"].unique().tolist()))

# Notebook cell 229
print("Duplicate (customer_id, snapshot_month):", lt.duplicated(["customer_id", "snapshot_month"]).sum())

# Notebook cell 230
print("IDs missing from cs_clean:", (~lt["customer_id"].isin(cs_clean["customer_id"])).sum())

# Notebook cell 232
lt_keys = pd.MultiIndex.from_frame(lt[["customer_id", "snapshot_month"]])
ma_keys = pd.MultiIndex.from_frame(ma_clean[["customer_id", "month"]])
missing_rows = (~lt_keys.isin(ma_keys)).sum()
print("Label keys missing from monthly activity:", missing_rows)

# Notebook cell 233
lt_clean = lt.copy()
lt_clean.shape

# Notebook cell 234
assert lt_clean.notna().all().all()
assert lt_clean["churned_next_month"].isin([0, 1]).all()
assert lt_clean["snapshot_month"].isin(range(3, 15)).all()
assert lt_clean.duplicated(["customer_id", "snapshot_month"]).sum() == 0
assert lt_clean["customer_id"].isin(cs_clean["customer_id"]).all()

# Notebook cell 235
assert missing_rows == 0
print("All label checks passed.")

# Notebook cell 236
lt_clean.to_csv(PROJECT_DIR / "data/processed/labels_train_clean.csv", index=False)
print("Saved labels_train_clean.csv! Shape:", lt_clean.shape)

# Notebook cell 238
tf = pd.read_csv(BASE / "test_features.csv")
print("Shape:", tf.shape)

# Notebook cell 239
display(tf.head())

# Notebook cell 240
tf.info()

# Notebook cell 241
display(tf.describe(include="all").round(2))

# Notebook cell 242
print("\nMissing values:\n", tf.isna().sum())
print("\nExact duplicate rows:", tf.duplicated().sum())

# Notebook cell 243
tf["customer_id"].nunique()

# Notebook cell 244
print("Missing from cs_clean:", (~tf["customer_id"].isin(cs_clean["customer_id"])).sum())

# Notebook cell 245
print("Also in ma_clean:", tf["customer_id"].isin(ma_clean["customer_id"]).sum())

# Notebook cell 246
tf_login = pd.to_datetime(tf["last_login_date"], format="%Y-%m-%d", errors="coerce")
print("Earliest:", tf_login.min(), "| Latest:", tf_login.max())
print("Dates after 2026-03-31:", (tf_login > "2026-03-31").sum())

# Notebook cell 247
print("Test rating range:", tf["avg_rating"].min(), tf["avg_rating"].max())
print("Missing test ratings:", tf["avg_rating"].isna().sum())
print("Negative delays:", tf["delivery_delays"].lt(0).sum())

# Notebook cell 248
tf[tf["delivery_delays"] > tf["orders"]][["customer_id", "month", "orders", "delivery_delays"]]

# Notebook cell 250
tf_issues_log = []

# Notebook cell 251
tf_issues_log.append({
    "issue_id": "ISS-15", "file": "test_features.csv", "column": "avg_rating",
    "quality_dimension": "Accuracy / Completeness", "rows_affected": int(len(tf)),
    "count_basis": "March test customers (4,926 rescaled, 3,949 missing)", "status": "Fixed",
    "problem": "Month 15 ratings appear to use a 1-10 scale (mean 7.45, max 10.0) and 3,949 rows are NaN.",
    "action": "Divide avg_rating by 2 to match 1-5 scale in ma_clean and add has_rating (1/0) flag."
    })

# Notebook cell 252
tf_issues_log.append({
    "issue_id": "ISS-16", "file": "test_features.csv", "column": "delivery_delays",
    "quality_dimension": "Validity", "rows_affected": int((tf["delivery_delays"] > tf["orders"]).sum()),
    "count_basis": "March test customers", "status": "Fixed",
    "problem": "1 March test row (FB110382) has more delivery_delays (2) than delivered orders (1).",
    "action": "Keep row, set delivery_delays to pd.NA (Int64), and set delivery_delays_missing = 1."
    })

# Notebook cell 253
tf_issues_log.append({
    "issue_id": "ISS-17", "file": "test_features.csv", "column": "last_login_date, delivery_delays",
    "quality_dimension": "Consistency / Schema", "rows_affected": int(len(tf)),
    "count_basis": "March test customers", "status": "Fixed",
    "problem": "Contains dropped column last_login_date and lacks ma_clean schema flags/dtypes.",
    "action": "Drop last_login_date, cast delivery_delays to Int64, and add delivery_delays_missing (1/0)."
    })

# Notebook cell 254
tf_issues_df = pd.DataFrame(tf_issues_log)
tf_issues_df

# Notebook cell 256
tf_clean = tf.copy()
tf_clean = tf_clean.drop(columns=["last_login_date"])

print("BEFORE -> Shape:", tf.shape, "| Has last_login_date:", "last_login_date" in tf.columns)
print("AFTER  -> Shape:", tf_clean.shape, "| Has last_login_date:", "last_login_date" in tf_clean.columns)

# Notebook cell 258
tf_clean["avg_rating"] = (tf["avg_rating"] / 2).round(2)
tf_clean["has_rating"] = tf_clean["avg_rating"].notna().astype(int)

print("BEFORE -> Min:", tf["avg_rating"].min(), "| Mean:", round(tf["avg_rating"].mean(), 2), "| Max:", tf["avg_rating"].max())
print("AFTER  -> Min:", tf_clean["avg_rating"].min(), "| Mean:", round(tf_clean["avg_rating"].mean(), 2), "| Max:", tf_clean["avg_rating"].max())

# Notebook cell 259
print("Nulls:", tf_clean["avg_rating"].isna().sum(), "| has_rating == 0:", (tf_clean["has_rating"] == 0).sum())

# Notebook cell 261
tf_clean["delivery_delays"] = tf_clean["delivery_delays"].astype("Int64")
bad_tf_delay = (tf_clean["delivery_delays"] < 0) | (tf_clean["delivery_delays"] > tf_clean["orders"])
tf_clean.loc[bad_tf_delay.fillna(False), "delivery_delays"] = pd.NA
tf_clean["delivery_delays_missing"] = tf_clean["delivery_delays"].isna().astype(int)

# Notebook cell 262
print("BEFORE -> Delays > orders:", (tf["delivery_delays"] > tf["orders"]).sum())
print("AFTER  -> Dtype:", tf_clean["delivery_delays"].dtype, "| Unknown delays (expected 1):", tf_clean["delivery_delays_missing"].sum())
print("Columns match ma_clean:", list(tf_clean.columns) == list(ma_clean.columns))

# Notebook cell 264
print("Rows:       ", len(tf), "->", len(tf_clean))
print("Columns:    ", tf.shape[1], "->", tf_clean.shape[1])
print("Rating mean:", round(tf["avg_rating"].mean(), 2), "->", round(tf_clean["avg_rating"].mean(), 2))
print("Rating max: ", tf["avg_rating"].max(), "->", tf_clean["avg_rating"].max())

# Notebook cell 265
assert len(tf_clean) == len(tf)
assert tf_clean["customer_id"].is_unique
assert tf_clean["customer_id"].isin(cs_clean["customer_id"]).all()
assert (tf_clean["month"] == 15).all()

# Notebook cell 266
assert "last_login_date" not in tf_clean.columns

assert tf_clean["avg_rating"].dropna().between(1.0, 5.0).all()
assert (tf_clean["avg_rating"].notna() == (tf_clean["has_rating"] == 1)).all()

# Notebook cell 267
valid_tf_delays = tf_clean["delivery_delays"].notna()
assert (tf_clean.loc[valid_tf_delays, "delivery_delays"] >= 0).all()
assert (tf_clean.loc[valid_tf_delays, "delivery_delays"] <= tf_clean.loc[valid_tf_delays, "orders"]).all()
assert tf_clean["delivery_delays_missing"].sum() == 1

# Notebook cell 268
assert (tf_clean["delivery_delays"].isna() == (tf_clean["delivery_delays_missing"] == 1)).all()

assert list(tf_clean.columns) == list(ma_clean.columns)
assert (tf_clean.dtypes == ma_clean.dtypes).all()

# Notebook cell 269
print("\nALL 13 test_features ASSERTION CHECKS PASSED!")

# Notebook cell 270
assert tf_clean["customer_id"].notna().all()
assert tf_clean["order_value_inr"].ge(0).all()
assert tf_clean["discount_used_inr"].ge(0).all()

# Notebook cell 272
ma_city = ma_clean.merge(cs_clean[["customer_id", "city"]], on="customer_id", validate="many_to_one")
assert len(ma_city) == len(ma_clean)
ma_totals = ma_city.groupby(["city", "month"])["orders"].sum()

# Notebook cell 273
# Step 2: Sum daily orders by city and month (Months 1-14 only)
dco_m = dco_clean.copy()
dco_m["month"] = (dco_m["date"].dt.year - 2025) * 12 + dco_m["date"].dt.month
dco_m = dco_m[dco_m["month"] <= 14]

# Notebook cell 274
dco_totals = dco_m.groupby(["city", "month"])["orders"].sum()
missing_days = dco_m.groupby(["city", "month"])["is_missing_day"].sum()

# Notebook cell 275
compare = pd.DataFrame({"ma_orders": ma_totals, "dco_orders": dco_totals, "missing_days": missing_days})
complete = compare.loc[compare["missing_days"].eq(0) & compare[["ma_orders", "dco_orders"]].notna().all(axis=1)]
diff_count = int(complete["ma_orders"].ne(complete["dco_orders"]).sum())
print("Complete comparable city-months:", len(complete))
print("Differing totals:", diff_count)

# Notebook cell 276
# Step 4: Log ISS-18 as an open cross-table discrepancy
cross_issues_df = pd.DataFrame([{
    "issue_id": "ISS-18",
    "file": "monthly_activity.csv vs daily_city_orders.csv",
    "column": "orders (city, month)",
    "quality_dimension": "Cross-table Consistency",
    "rows_affected": diff_count,
    "count_basis": f"complete city-months (out of {len(complete)})",
    "status": "Open",
    "problem": f"Monthly and daily order totals differ in {diff_count} of {len(complete)} complete city-months.",
    "action": "Logged as open discrepancy; do not alter either table without source confirmation."
}])

# Notebook cell 277
cross_issues_df

# Notebook cell 279
march_subscribers = dco_clean.loc[dco_clean["date"] == "2026-03-31", "active_subscribers"].sum()
march_customers = tf_clean["customer_id"].nunique()

print("Daily subscribers:", march_subscribers)
print("Test customers:", march_customers)
print("Difference:", march_subscribers - march_customers)

# Notebook cell 280
monthly_customers = ma_city.groupby(["city", "month"])["customer_id"].nunique()
monthly_customers = monthly_customers.reset_index(name="monthly_customers")

# Notebook cell 281
subscriber_check = dco_m.merge(monthly_customers, on=["city", "month"])

above_count = (subscriber_check["active_subscribers"] > subscriber_check["monthly_customers"]).sum()

print("City-days with excess subscribers:", above_count)

# Notebook cell 283
iss19 = pd.DataFrame([{
    "issue_id": "ISS-19",
    "file": "daily_city_orders.csv vs monthly_activity.csv and test_features.csv",
    "column": "active_subscribers",
    "quality_dimension": "Cross-table Consistency",
    "rows_affected": int(above_count),
    "count_basis": "Historical city-days",
    "status": "Open",
    "problem": "91 historical city-days have excess subscribers. March customer counts differ by 472.",
    "action": "Keep original values until the reason is confirmed."
}])

# Notebook cell 285
march_active = tf_clean[["customer_id", "month"]]
march_active = march_active.rename(columns={"month": "snapshot_month"})

active_roster = pd.concat(
    [lt_clean[["customer_id", "snapshot_month"]], march_active],
    ignore_index=True
)

# Notebook cell 286
churned = lt_clean[lt_clean["churned_next_month"] == 1].copy()
churned["next_month"] = churned["snapshot_month"] + 1

# Notebook cell 287
next_active = active_roster.rename(columns={"snapshot_month": "next_month"})

churn_check = churned.merge(
    next_active, on=["customer_id", "next_month"],
    validate="one_to_one"
)

# Notebook cell 288
print("Matching records:", len(churn_check))
print("Unique customers:", churn_check["customer_id"].nunique())

# Notebook cell 290
iss20 = pd.DataFrame([{
    "issue_id": "ISS-20",
    "file": "labels_train.csv vs next-month active records",
    "column": "churned_next_month",
    "quality_dimension": "Cross-table Consistency",
    "rows_affected": len(churn_check),
    "count_basis": "Customer-month records",
    "status": "Open",
    "problem": "145 churned records appear active at the next month-end.",
    "action": "Keep original labels as customers may have reactivated."
}])

# Notebook cell 292
tf_clean.to_csv(PROJECT_DIR / "data/processed/test_features_clean.csv", index=False)
tf_issues_df.to_csv(PROJECT_DIR / "reports/issues_log_test_features.csv", index=False)

# Notebook cell 293
all_issues_df = pd.concat(
    [issues_df, ma_issues_df, dco_issues_df,
     tf_issues_df, cross_issues_df, iss19, iss20],
    ignore_index=True
)

# Notebook cell 294
assert all_issues_df["issue_id"].is_unique, "Duplicate issue_id found!"
assert len(all_issues_df) == 20, f"Expected 20 issues, got {len(all_issues_df)}"

all_issues_df.to_csv(PROJECT_DIR / "reports/issues_log_master.csv", index=False)

# Notebook cell 295
print("Saved test_features_clean.csv and issues_log_master.csv!")
print("Total logged issues:", len(all_issues_df), "| Unique IDs:", all_issues_df["issue_id"].nunique())

# Notebook cell 296
print("Processed files:", sorted([f.name for f in (PROJECT_DIR / "data/processed").glob("*.csv")]))
print("Report files:   ", sorted([f.name for f in (PROJECT_DIR / "reports").glob("*.csv")]))
display(all_issues_df[["issue_id", "file", "column", "rows_affected", "count_basis", "status"]])

# Notebook cell 299
raw_unique = ma.drop_duplicates().merge(cs_clean[["customer_id", "city"]], on="customer_id", validate="many_to_one")
kochi = raw_unique[raw_unique["city"].eq("Kochi") & raw_unique["month"].isin([9, 10, 11])]

# Notebook cell 300
print("Positive-order Kochi records below currency threshold:", (kochi["orders"].gt(0) & kochi["order_value_inr"].le(20000)).sum())

# Notebook cell 301
reconciliation = complete.copy()
reconciliation["difference"] = reconciliation["ma_orders"] - reconciliation["dco_orders"]
reconciliation["abs_pct_difference"] = reconciliation["difference"].abs() / reconciliation["dco_orders"].replace(0, np.nan) * 100

# Notebook cell 302
print(reconciliation[["ma_orders", "dco_orders", "difference"]].sum())
print(reconciliation["abs_pct_difference"].agg(["median", "max"]).round(2))
reconciliation.sort_values("abs_pct_difference", ascending=False).head()

# Notebook cell 304
eligible_activity = ma_clean[ma_clean["month"].between(3, 14)]
label_keys = lt_clean.rename(columns={"snapshot_month": "month"})

label_coverage = eligible_activity.merge(
    label_keys, on=["customer_id", "month"],
    how="outer", indicator=True, validate="one_to_one"
)

label_coverage["_merge"].value_counts()

# Notebook cell 306
activity_signup = ma_clean[["customer_id", "month"]].merge(cs_clean[["customer_id", "signup_date"]], on="customer_id", validate="many_to_one")
signup_month_number = (activity_signup["signup_date"].dt.year - 2025) * 12 + activity_signup["signup_date"].dt.month
print("Activity before signup month:", (activity_signup["month"] < signup_month_number).sum())

# Notebook cell 307
delay_audit = raw_unique.merge(lt_clean, left_on=["customer_id", "month"], right_on=["customer_id", "snapshot_month"], validate="one_to_one")
delay_audit["excess_delay"] = delay_audit["delivery_delays"] > delay_audit["orders"]
delay_audit.groupby("excess_delay")["churned_next_month"].agg(["count", "mean"])

# Notebook cell 309
holiday_counts = dco_clean.groupby("date")["public_holiday"].nunique()
print("Dates with conflicting observed holiday flags:", holiday_counts.gt(1).sum())
missing_dates = dco_clean.loc[dco_clean["is_missing_day"].eq(1), "date"]
dco_clean.groupby("date")["public_holiday"].first().reindex(missing_dates.unique())

# Notebook cell 311
assert tf_clean["order_value_inr"].between(0, 20000).all()
assert tf_clean["discount_used_inr"].between(0, 2000).all()

# Notebook cell 313
import matplotlib.pyplot as plt
DATA_DIR = PROJECT_DIR / "data/processed"
print("Loading clean files from:", DATA_DIR.resolve())

# Notebook cell 314
cs = pd.read_csv(DATA_DIR / "customers_clean.csv", parse_dates=["signup_date"])
ma = pd.read_csv(DATA_DIR / "monthly_activity_clean.csv")
dco = pd.read_csv(DATA_DIR / "daily_city_orders_clean.csv", parse_dates=["date"])
lt = pd.read_csv(DATA_DIR / "labels_train_clean.csv")
tf = pd.read_csv(DATA_DIR / "test_features_clean.csv")

# Notebook cell 315
for name, table in [("Customers", cs), ("Activity", ma), ("Daily orders", dco), ("Labels", lt), ("Test", tf)]:
    print(name, table.shape)

# Notebook cell 317
eda_df = lt.merge(cs, on="customer_id", how="left", validate="many_to_one", indicator=True)
assert eda_df["_merge"].eq("both").all()
eda_df = eda_df.drop(columns="_merge")

# Notebook cell 318
eda_df = eda_df.merge(ma, left_on=["customer_id", "snapshot_month"], right_on=["customer_id", "month"], how="left", validate="one_to_one", indicator=True)
assert eda_df["_merge"].eq("both").all()
eda_df = eda_df.drop(columns="_merge")
assert len(eda_df) == len(lt)
eda_df.head(3)

# Notebook cell 320
print("Overall churn rate (%):", round(eda_df["churned_next_month"].mean() * 100, 2))



# Notebook cell 321
monthly_churn = eda_df.groupby("snapshot_month").agg(
    customers=("customer_id", "count"),
    churned=("churned_next_month", "sum"),
    churn_rate_pct=("churned_next_month", lambda x: round(x.mean() * 100, 2))
)


# Notebook cell 322
monthly_churn

# Notebook cell 323
plt.figure(figsize=(8, 4))
plt.plot(monthly_churn.index, monthly_churn["churn_rate_pct"], marker="o")
plt.title("Monthly Churn Rate (Months 3 to 14)")
plt.xlabel("Snapshot Month")
plt.ylabel("Churn Rate (%)")
plt.xticks(monthly_churn.index)
plt.grid(True, alpha=0.3)
plt.show()

# Notebook cell 325
def churn_by(col):
    result = eda_df.groupby(col, dropna=False, observed=False)["churned_next_month"].agg(["count", "mean"])
    result.columns = ["rows", "churn_rate_pct"]
    result["churn_rate_pct"] = (result["churn_rate_pct"] * 100).round(2)
    return result.sort_values("churn_rate_pct", ascending=False)

# Notebook cell 326
print("--- By Plan Type ---")
display(churn_by("plan_type"))

print("--- By Acquisition Channel ---")


# Notebook cell 327
display(churn_by("acquisition_channel"))

print("--- By City Tier ---")
display(churn_by("city_tier"))

# Notebook cell 328
print("--- By City ---")
display(churn_by("city"))

print("--- By Age Band ---")


# Notebook cell 329
display(churn_by("age_band"))

print("--- By Diet Preference ---")
display(churn_by("diet_preference"))



# Notebook cell 330
print("--- By Household Size ---")
display(churn_by("household_size"))

# Notebook cell 331
year = eda_df["signup_date"].dt.year
month = eda_df["signup_date"].dt.month

signup_month = (year - 2025) * 12 + month

eda_df["tenure_months"] = eda_df["snapshot_month"] - signup_month

# Notebook cell 332
eda_df["tenure_group"] = pd.cut(
    eda_df["tenure_months"],
    bins=[-1, 3, 6, 12, 24, 100],
    labels=["0-3m", "4-6m", "7-12m", "13-24m", "24m+"]
)



# Notebook cell 333
churn_by("tenure_group")

# Notebook cell 335
num_cols = [
    "orders", "order_value_inr", "discount_used_inr", "skipped_weeks",
    "avg_rating", "support_tickets", "delivery_delays",
    "payment_failures", "app_sessions"
]



# Notebook cell 336
eda_df.groupby("churned_next_month")[num_cols].mean().round(2).T

# Notebook cell 337
print("--- By Orders ---")
display(churn_by("orders").sort_index())

print("--- By Skipped Weeks ---")


# Notebook cell 338
display(churn_by("skipped_weeks").sort_index())

print("--- By Has Rating (0 = Missing, 1 = Rated) ---")
display(churn_by("has_rating").sort_index())

# Notebook cell 339
print("--- By Delivery Delays ---")
display(churn_by("delivery_delays").sort_index())

print("--- By Support Tickets ---")


# Notebook cell 340
display(churn_by("support_tickets").sort_index())

print("--- By Payment Failures ---")
display(churn_by("payment_failures").sort_index())

# Notebook cell 342
eda_df["rating_group"] = pd.cut(
    eda_df["avg_rating"],
    bins=[0, 2.5, 3.5, 4.0, 5.0],
    labels=["<= 2.5", "2.5 - 3.5", "3.5 - 4.0", "> 4.0"]
)



# Notebook cell 343
eda_df["sessions_group"] = pd.cut(
    eda_df["app_sessions"],
    bins=[-1, 0, 3, 7, 12, 100],
    labels=["0", "1 - 3", "4 - 7", "8 - 12", "13+"]
)



# Notebook cell 344
print("--- By Avg Rating Group ---")
display(churn_by("rating_group").sort_index())

print("--- By App Sessions Group ---")
display(churn_by("sessions_group").sort_index())

# Notebook cell 345
overall_churn = eda_df["churned_next_month"].mean() * 100

# Notebook cell 346
churn_by("rating_group").sort_index()["churn_rate_pct"].plot(kind="bar")
plt.axhline(overall_churn, color="red", linestyle="--")
plt.title("Churn Rate by Average Rating")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.show()

# Notebook cell 347
churn_by("sessions_group").sort_index()["churn_rate_pct"].plot(kind="bar")
plt.axhline(overall_churn, color="red", linestyle="--")
plt.title("Churn Rate by App Sessions")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.show()

# Notebook cell 350
corr_cols = [
    "orders", "order_value_inr", "discount_used_inr", "skipped_weeks",
    "avg_rating", "has_rating", "support_tickets", "delivery_delays",
    "payment_failures", "app_sessions", "tenure_months", "churned_next_month"
]

churn_corr = eda_df[corr_cols].corr()["churned_next_month"].drop("churned_next_month").sort_values()
print(churn_corr.round(3))

churn_corr.plot(kind="barh", figsize=(8, 5), title="Correlation with Churn (Next Month)")
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Correlation")
plt.show()

# Notebook cell 352
feat_cols = [
    "orders", "order_value_inr", "discount_used_inr", "skipped_weeks",
    "avg_rating", "support_tickets", "delivery_delays",
    "payment_failures", "app_sessions"
]



# Notebook cell 353
eda_df[feat_cols].corr().round(2)

# Notebook cell 354
prev = ma_clean[["customer_id", "month", "orders", "app_sessions"]].copy()

prev["month"] = prev["month"] + 1

prev = prev.rename(columns={
    "month": "snapshot_month",
    "orders": "prev_orders",
    "app_sessions": "prev_sessions"
})

# Notebook cell 355
trend_df = eda_df.merge(prev, on=["customer_id", "snapshot_month"], how="left", validate="one_to_one")
trend_df["orders_change"] = trend_df["orders"] - trend_df["prev_orders"]
trend_df["sessions_change"] = trend_df["app_sessions"] - trend_df["prev_sessions"]

print("Average 1-month change (0 = Stayed, 1 = Churned):")


# Notebook cell 356
trend_df.groupby("churned_next_month")[["orders_change", "sessions_change"]].mean().round(2)

# Notebook cell 357
trend_df["order_trend"] = pd.cut(
    trend_df["orders_change"],
    bins=[-np.inf, -1, 0, np.inf],
    labels=["Dropped", "Same", "Increased"]
)

# Notebook cell 358
result = trend_df.groupby("order_trend", observed=False)["churned_next_month"].agg(["count", "mean"])

result.columns = ["rows", "churn_rate_pct"]
result["churn_rate_pct"] = (result["churn_rate_pct"] * 100).round(2)

result

# Notebook cell 359
print("Snapshots without previous-month orders:", trend_df["orders_change"].isna().sum())

# Notebook cell 362
check_cols = [
    "orders", "order_value_inr", "discount_used_inr", "skipped_weeks",
    "avg_rating", "has_rating", "support_tickets", "delivery_delays",
    "payment_failures", "app_sessions"
]



# Notebook cell 363
m5_weeks = ma[ma["month"].isin([3, 6, 9, 12])]



# Notebook cell 364
drift_df = pd.DataFrame({
    "train_all_mean": ma[check_cols].mean(),
    "train_M3_6_9_12": m5_weeks[check_cols].mean(),
    "test_M15_mean": tf[check_cols].mean()
}).round(2)



# Notebook cell 365
drift_df

# Notebook cell 367
has_history = tf["customer_id"].isin(ma["customer_id"])
print("Test customers WITH history in ma:   ", has_history.sum())
print("Test customers WITHOUT observed history:", (~has_history).sum())
print("No-history share (%):              ", round((~has_history).mean() * 100, 2))

# Notebook cell 368
dco_valid = dco[dco["is_missing_day"] == 0].copy()
dco_valid["day_name"] = dco_valid["date"].dt.day_name()

print("--- Avg Daily Orders: Promo vs. No Promo ---")


# Notebook cell 369
display(dco_valid.groupby("promotion_running")["orders"].agg(["count", "mean"]).round(1))

print("--- Avg Daily Orders: Public Holiday vs. Normal Day ---")
display(dco_valid.groupby("public_holiday")["orders"].agg(["count", "mean"]).round(1))



# Notebook cell 370
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow = dco_valid.groupby("day_name")["orders"].mean().reindex(day_order).round(1)
print("--- Avg Daily Orders by Day of Week ---")
print(dow)

# Notebook cell 371
print("Mean including observed zero days:", dco_valid["orders"].mean())
print("Mean excluding observed zero days:", dco_valid.loc[dco_valid["orders"].ne(0), "orders"].mean())

# Notebook cell 374
monthly_activity_summary = ma.groupby("month").agg(customers=("customer_id", "nunique"), avg_orders=("orders", "mean"))
monthly_activity_summary.round(2)
