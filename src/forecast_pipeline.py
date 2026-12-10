import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def clean_training_series(df_train, sanitize_zeros=True):
    """Impute Lucknow missing days (and optionally Chennai 0-order anomalies) strictly inside training."""
    df = df_train.sort_values(["city", "date"]).copy()
    bad = df["is_missing_day"] == 1
    if sanitize_zeros:
        bad = bad | (df["is_zero_order_anomaly"] == 1)
    df["orders_clean"] = df["orders"].astype(float)
    df.loc[bad, "orders_clean"] = np.nan
    df["orders_clean"] = df.groupby(["city", "dow_num"])["orders_clean"].transform(
        lambda s: s.interpolate(method="linear").bfill().ffill()
    )
    df["subs_clean"] = df.groupby("city")["active_subscribers"].transform(
        lambda s: s.interpolate(method="linear").bfill().ffill()
    )
    return df


def forecast_subscribers(tr_clean, target_df, lookback_days=30):
    """Extrapolate each city's active_subscribers strictly from data <= forecast origin."""
    preds = []
    for city, grp in tr_clean.groupby("city"):
        recent = grp.sort_values("date").tail(lookback_days)
        x = np.arange(len(recent), dtype=float)
        slope, intercept = np.polyfit(x, recent["subs_clean"].values, 1)
        cv = target_df[target_df["city"] == city].sort_values("date").copy()
        h = (cv["date"] - recent["date"].iloc[-1]).dt.days.values.astype(float)
        cv["pred_subs"] = np.maximum(1.0, intercept + slope * (len(recent) - 1 + h))
        preds.append(cv[["date", "city", "pred_subs"]])
    return pd.concat(preds, ignore_index=True)


def add_cal_features(df):
    out = df.copy()
    out["public_holiday"] = out.groupby("date")["public_holiday"].transform("max").fillna(0.0)
    out["promotion_running"] = out["promotion_running"].fillna(0.0)
    out["city_dow"] = out["city"] + "_" + out["dow_num"].astype(str)

    doy = out["date"].dt.dayofyear
    out["doy_sin1"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos1"] = np.cos(2 * np.pi * doy / 365.25)
    out["doy_sin2"] = np.sin(4 * np.pi * doy / 365.25)
    out["doy_cos2"] = np.cos(4 * np.pi * doy / 365.25)

    return out


def build_ml_features(df_panel):
    """Horizon-safe features for 28-day forecasting."""

    df = add_cal_features(df_panel.sort_values(["city", "date"]).copy())

    df["day_of_month"] = df["date"].dt.day
    df["is_weekend"] = df["dow_num"].isin([5, 6]).astype(int)
    df["rate_clean"] = df["orders_clean"] / df["subs_clean"]

    g = df.groupby("city", sort=False)

    # Rate and raw-order lag features
    for lag in [28, 35, 42, 49, 56]:
        df[f"rate_lag_{lag}"] = g["rate_clean"].shift(lag)
        df[f"orders_lag_{lag}"] = g["orders_clean"].shift(lag)

    # Rate-based historical averages
    df["rate_same_dow_4w"] = df[
        ["rate_lag_28", "rate_lag_35", "rate_lag_42", "rate_lag_49"]
    ].mean(axis=1)

    df["rate_roll28_lag28"] = g["rate_clean"].transform(
        lambda s: s.shift(28).rolling(28, min_periods=7).mean()
    )

    # Raw-order historical averages
    df["orders_same_dow_4w"] = df[
        ["orders_lag_28", "orders_lag_35", "orders_lag_42", "orders_lag_49"]
    ].mean(axis=1)

    df["orders_roll28_lag28"] = g["orders_clean"].transform(
        lambda s: s.shift(28).rolling(28, min_periods=7).mean()
    )

    return df


ml_feat_cols = [
    "city", "dow_num", "day_of_month", "is_weekend",
    "public_holiday", "promotion_running",
    "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2",
    "rate_lag_28", "rate_lag_35", "rate_lag_42",
    "rate_lag_49", "rate_lag_56",
    "rate_same_dow_4w", "rate_roll28_lag28",
]

ridge_cols = ["city_dow", "public_holiday", "promotion_running", "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2"]

def forecast_baseline(full_tr, future_grid, model_name):
    origin = full_tr['date'].max()
    if model_name == 'Naive (Last Day)':
        ref = full_tr.groupby('city')['orders_clean'].last().rename('pred')
        future = future_grid.merge(ref, on='city', validate='many_to_one')
    elif model_name in ['Seasonal Naive (Last Week)', '4-Wk Same-Weekday Avg']:
        days = 7 if model_name == 'Seasonal Naive (Last Week)' else 28
        recent = full_tr[full_tr['date'] > origin - pd.Timedelta(days=days)]
        ref = recent.groupby(['city', 'dow_num'])['orders_clean'].mean().rename('pred')
        future = future_grid.merge(ref, on=['city', 'dow_num'], validate='many_to_one')
    elif model_name == 'Holt-Winters (Per-City)':
        parts, models = [], {}
        for city, grp in full_tr.groupby('city'):
            fit = ExponentialSmoothing(grp['orders_clean'].values, trend='add',
                damped_trend=True, seasonal='mul', seasonal_periods=7,
                initialization_method='heuristic').fit(optimized=True)
            cv = future_grid[future_grid['city'] == city].sort_values('date').copy()
            cv['pred'] = fit.forecast(len(cv))
            parts.append(cv)
            models[city] = fit
        return pd.concat(parts, ignore_index=True), models
    else:
        raise ValueError(f'Unknown model: {model_name}')
    return future, {'reference': ref}


def forecast_ml(full_tr, future_grid, model_name, alpha, lookback_days=30):
    subs = forecast_subscribers(full_tr, future_grid, lookback_days)
    tr_cal = add_cal_features(full_tr)
    fu_cal = add_cal_features(future_grid).merge(subs, on=['date', 'city'], validate='one_to_one')
    models = {}
    blend = model_name == 'Equal Blend (Ridge + LGB + XGB)'
    predictions = fu_cal[['date', 'city']].copy()
    if blend or model_name == 'Subscriber-Scaled Ridge':
        prep = ColumnTransformer([
            ('cat', OneHotEncoder(handle_unknown='ignore'), ['city_dow']),
            ('num', 'passthrough', ridge_cols[1:]),
        ])
        ridge = Pipeline([('prep', prep), ('reg', Ridge(alpha=alpha))])
        ridge.fit(tr_cal[ridge_cols], tr_cal['orders_clean'] / tr_cal['subs_clean'])
        predictions['p_ridge'] = np.clip(ridge.predict(fu_cal[ridge_cols]) * fu_cal['pred_subs'].values, 0, None)
        models['ridge'] = ridge
    if model_name != 'Subscriber-Scaled Ridge':
        panel = build_ml_features(pd.concat([full_tr, future_grid], ignore_index=True))
        origin = full_tr['date'].max()
        tr = panel[(panel['date'] <= origin) & panel['rate_lag_56'].notna()]
        fu = panel[panel['date'] > origin].merge(subs, on=['date', 'city'], validate='one_to_one')
        X_tr, X_fu = tr[ml_feat_cols].copy(), fu[ml_feat_cols].copy()
        X_tr['city'] = X_tr['city'].astype('category')
        X_fu['city'] = pd.Categorical(X_fu['city'], categories=X_tr['city'].cat.categories)
        y = tr['rate_clean'].values
        p = fu[['date', 'city']].copy()
        if blend or model_name == 'Global LightGBM (Rate)':
            m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, max_depth=5,
                num_leaves=23, min_child_samples=30, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1)
            m.fit(X_tr, y)
            p['p_lgb'] = np.clip(m.predict(X_fu) * fu['pred_subs'].values, 0, None)
            models['lgb'] = m
        if blend or model_name == 'Global XGBoost (Rate)':
            m = xgb.XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=4,
                min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=5.0, enable_categorical=True, random_state=42, n_jobs=-1)
            m.fit(X_tr, y)
            p['p_xgb'] = np.clip(m.predict(X_fu) * fu['pred_subs'].values, 0, None)
            models['xgb'] = m
        if model_name == 'Global Random Forest (Rate)':
            prep = ColumnTransformer([
                ('cat', OneHotEncoder(handle_unknown='ignore'), ['city']),
                ('num', 'passthrough', [c for c in ml_feat_cols if c != 'city']),
            ])
            m = Pipeline([('prep', prep), ('reg', RandomForestRegressor(n_estimators=200,
                max_depth=12, min_samples_leaf=10, n_jobs=-1, random_state=42))])
            m.fit(X_tr, y)
            p['p_rf'] = np.clip(m.predict(X_fu) * fu['pred_subs'].values, 0, None)
            models['rf'] = m
        predictions = predictions.merge(p, on=['date', 'city'], validate='one_to_one')
    cols = {'Subscriber-Scaled Ridge': ['p_ridge'], 'Global LightGBM (Rate)': ['p_lgb'],
        'Global XGBoost (Rate)': ['p_xgb'], 'Global Random Forest (Rate)': ['p_rf'],
        'Equal Blend (Ridge + LGB + XGB)': ['p_ridge', 'p_lgb', 'p_xgb']}
    predictions['pred'] = predictions[cols[model_name]].mean(axis=1, skipna=False)
    return predictions, models


def fit_final_forecast(history, model_name, alpha, lookback_days=30):
    history = history.sort_values(['city', 'date']).copy()
    history['dow_num'] = history['date'].dt.dayofweek
    origin = history['date'].max()
    cities = sorted(history['city'].unique())
    assert len(cities) == 12 and origin == pd.Timestamp('2026-05-31')
    expected_history = pd.MultiIndex.from_product(
        [cities, pd.date_range('2025-01-01', origin)], names=['city', 'date'])
    assert pd.MultiIndex.from_frame(history[['city', 'date']]).equals(expected_history)
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=28)
    future = pd.MultiIndex.from_product([dates, cities], names=['date','city']).to_frame(index=False)
    future['dow_num'] = future['date'].dt.dayofweek
    future[['orders', 'active_subscribers', 'orders_clean', 'subs_clean']] = np.nan
    future[['public_holiday', 'promotion_running']] = 0.0
    future[['is_missing_day', 'is_zero_order_anomaly']] = 0
    full_tr = clean_training_series(history)
    if model_name in ['Naive (Last Day)', 'Seasonal Naive (Last Week)',
                      '4-Wk Same-Weekday Avg', 'Holt-Winters (Per-City)']:
        pred, models = forecast_baseline(full_tr, future, model_name)
    else:
        pred, models = forecast_ml(full_tr, future, model_name, alpha, lookback_days)
    result = pred[['date', 'city']].copy()
    result['predicted_orders'] = np.clip(pred['pred'].to_numpy(), 0, None).round(2)
    result = result.sort_values(['date', 'city']).reset_index(drop=True)
    expected = pd.MultiIndex.from_product([dates, cities], names=['date', 'city'])
    actual = pd.MultiIndex.from_frame(result[['date', 'city']])
    assert actual.equals(expected)
    assert np.isfinite(result['predicted_orders']).all()
    return result, models


def main():
    parser = argparse.ArgumentParser(description="FreshBox 28-day forecast")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    history = pd.read_csv(args.data, parse_dates=["date"])
    result, _ = fit_final_forecast(history, args.model, args.alpha, args.lookback)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False, date_format="%Y-%m-%d")
    print(f"Saved {len(result)} predictions to {path}")

if __name__ == "__main__":
    main()
