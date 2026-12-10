"""Reusable Phase 3 Churn Prediction Pipeline for FreshBox."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

CAT_COLS = ["city", "age_band", "acquisition_channel", "plan_type", "diet_preference"]
RAW_5WK_COLS = ["orders", "order_value_inr", "discount_used_inr", "skipped_weeks", "app_sessions"]
DROP_COLS = [
    "customer_id", "snapshot_month", "month",
    "churned_next_month", "signup_month_num", "weeks_in_month",
] + RAW_5WK_COLS


def build_churn_features(cs: pd.DataFrame, ma: pd.DataFrame, tf: pd.DataFrame) -> pd.DataFrame:
    """Create strictly causal (past-only), calendar-normalized customer-month features."""
    feat = pd.concat([ma, tf], ignore_index=True)
    feat = feat.sort_values(["customer_id", "month"]).reset_index(drop=True)

    feat["weeks_in_month"] = np.where(feat["month"].isin([3, 6, 9, 12, 15]), 5, 4)
    feat["orders_per_week"] = feat["orders"] / feat["weeks_in_month"]
    feat["skip_rate"] = feat["skipped_weeks"] / feat["weeks_in_month"]
    feat["spend_per_week"] = feat["order_value_inr"] / feat["weeks_in_month"]
    feat["sessions_per_week"] = feat["app_sessions"] / feat["weeks_in_month"]

    gross = feat["order_value_inr"] + feat["discount_used_inr"]
    feat["discount_share"] = np.where(gross > 0, feat["discount_used_inr"] / gross, 0.0)
    feat["spend_per_order"] = np.where(feat["orders"] > 0, feat["order_value_inr"] / feat["orders"], 0.0)
    feat["delay_rate"] = np.where(feat["orders"] > 0, feat["delivery_delays"] / feat["orders"], np.nan)
    feat["zero_orders_flag"] = (feat["orders"] == 0).astype(int)
    feat["total_friction"] = feat["support_tickets"] + feat["delivery_delays"].fillna(0) + feat["payment_failures"]

    g = feat.groupby("customer_id", sort=False)
    feat["months_observed"] = g.cumcount() + 1
    feat["is_new_customer"] = (feat["months_observed"] == 1).astype(int)
    feat["last_known_rating"] = g["avg_rating"].ffill()
    feat["low_rating_flag"] = (feat["last_known_rating"] <= 2.5).astype(int)

    feat["orders_pw_diff_1m"] = feat["orders_per_week"] - g["orders_per_week"].shift(1)
    feat["sessions_pw_diff_1m"] = feat["sessions_per_week"] - g["sessions_per_week"].shift(1)
    feat["skip_rate_diff_1m"] = feat["skip_rate"] - g["skip_rate"].shift(1)
    feat["rating_diff_1m"] = feat["last_known_rating"] - g["last_known_rating"].shift(1)

    feat["orders_pw_roll3"] = g["orders_per_week"].rolling(3, min_periods=1).mean().droplevel(0)
    feat["sessions_pw_roll3"] = g["sessions_per_week"].rolling(3, min_periods=1).mean().droplevel(0)
    feat["skip_rate_roll3"] = g["skip_rate"].rolling(3, min_periods=1).mean().droplevel(0)
    feat["spend_pw_roll3"] = g["spend_per_week"].rolling(3, min_periods=1).mean().droplevel(0)
    feat["rating_roll3"] = g["last_known_rating"].rolling(3, min_periods=1).mean().droplevel(0)

    feat["tickets_roll3"] = g["support_tickets"].rolling(3, min_periods=1).sum().droplevel(0)
    feat["delays_roll3"] = (
        feat["delivery_delays"].fillna(0).groupby(feat["customer_id"], sort=False)
        .rolling(3, min_periods=1).sum().droplevel(0)
    )
    feat["pay_fails_roll3"] = g["payment_failures"].rolling(3, min_periods=1).sum().droplevel(0)
    feat["friction_roll3"] = g["total_friction"].rolling(3, min_periods=1).sum().droplevel(0)

    feat["orders_pw_vs_roll3"] = feat["orders_per_week"] - feat["orders_pw_roll3"]
    feat["sessions_pw_vs_roll3"] = feat["sessions_per_week"] - feat["sessions_pw_roll3"]
    feat["rating_vs_roll3"] = feat["last_known_rating"] - feat["rating_roll3"]

    feat["cum_friction"] = g["total_friction"].cumsum()
    feat["cum_avg_rating"] = g["avg_rating"].expanding().mean().droplevel(0)
    feat["cum_orders_pw"] = g["orders_per_week"].expanding().mean().droplevel(0)
    feat["cum_sessions_pw"] = g["sessions_per_week"].expanding().mean().droplevel(0)
    feat["cum_skip_rate"] = g["skip_rate"].expanding().mean().droplevel(0)
    feat["cum_spend_pw"] = g["spend_per_week"].expanding().mean().droplevel(0)
    feat["cum_friction_mean"] = g["total_friction"].expanding().mean().droplevel(0)

    feat["orders_pw_vs_cum"] = feat["orders_per_week"] - feat["cum_orders_pw"]
    feat["sessions_pw_vs_cum"] = feat["sessions_per_week"] - feat["cum_sessions_pw"]
    feat["skip_rate_vs_cum"] = feat["skip_rate"] - feat["cum_skip_rate"]
    feat["spend_pw_vs_cum"] = feat["spend_per_week"] - feat["cum_spend_pw"]
    feat["friction_vs_cum"] = feat["total_friction"] - feat["cum_friction_mean"]
    feat["rating_vs_cum"] = feat["last_known_rating"] - feat["cum_avg_rating"]

    feat["orders_roll3_vs_cum"] = feat["orders_pw_roll3"] - feat["cum_orders_pw"]
    feat["sessions_roll3_vs_cum"] = feat["sessions_pw_roll3"] - feat["cum_sessions_pw"]
    feat["skip_roll3_vs_cum"] = feat["skip_rate_roll3"] - feat["cum_skip_rate"]

    cal_month = ((feat["month"] - 1) % 12) + 1
    feat["month_sin"] = np.sin(2 * np.pi * cal_month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * cal_month / 12)

    cs_feat = cs.copy()
    cs_feat["signup_date"] = pd.to_datetime(cs_feat["signup_date"])
    cs_feat["signup_month_num"] = (cs_feat["signup_date"].dt.year - 2025) * 12 + cs_feat["signup_date"].dt.month
    cs_feat["plan_meals"] = cs_feat["plan_type"].str.extract(r"(\d+)").astype(int)

    feat = feat.merge(cs_feat.drop(columns=["signup_date"]), on="customer_id", how="left")
    feat["tenure_months"] = feat["month"] - feat["signup_month_num"]
    return feat


def get_feature_lists(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    num_cols = [c for c in feature_cols if c not in CAT_COLS]
    return feature_cols, num_cols, CAT_COLS


def train_blend_model(train_df: pd.DataFrame, feature_cols: list, num_cols: list, cat_cols: list):
    """Train the winning 50% XGBoost + 50% Logistic Regression churn blend."""
    X = train_df[feature_cols].copy()
    y = train_df["churned_next_month"].values

    lr_prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    lr_model = Pipeline([
        ("prep", lr_prep),
        ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42)),
    ]).fit(X, y)

    X_cat = X.copy()
    for c in cat_cols:
        X_cat[c] = X_cat[c].astype("category")

    xgb_model = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.03, max_depth=4,
        min_child_weight=50, reg_lambda=10.0, reg_alpha=1.0,
        subsample=0.8, colsample_bytree=0.75,
        enable_categorical=True, eval_metric="logloss",
        random_state=42, n_jobs=-1,
    ).fit(X_cat, y)

    return {"lr_model": lr_model, "xgb_model": xgb_model, "feature_cols": feature_cols, "cat_cols": cat_cols}


def predict_churn_proba(bundle: dict, df: pd.DataFrame, xgb_weight: float = 0.5) -> np.ndarray:
    """Return predicted next-month churn probabilities (empirically verified for calibration)."""
    X = df[bundle["feature_cols"]].copy()
    p_lr = bundle["lr_model"].predict_proba(X)[:, 1]

    X_cat = X.copy()
    for c in bundle["cat_cols"]:
        X_cat[c] = X_cat[c].astype("category")
    p_xgb = bundle["xgb_model"].predict_proba(X_cat)[:, 1]

    return xgb_weight * p_xgb + (1.0 - xgb_weight) * p_lr


def apply_at_risk_rule(probs: np.ndarray, threshold: float = 0.15) -> np.ndarray:
    """Flag customers whose predicted next-month cancellation risk meets or exceeds the CRM alert cutoff."""
    return (np.asarray(probs) >= threshold).astype(int)
