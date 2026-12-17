import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge


def clean_training_series(df_train):
    training = df_train.sort_values(["city", "date"]).copy()

    abnormal = (training["is_missing_day"] == 1) | (training["is_zero_order_anomaly"] == 1)

    training["orders_clean"] = training["orders"].astype(float)
    training.loc[abnormal, "orders_clean"] = np.nan

    training["orders_clean"] = training.groupby(
        ["city", "dow_num"]
    )["orders_clean"].transform(
        lambda values: values.interpolate().bfill().ffill()
    )

    training["subs_clean"] = training.groupby("city")["active_subscribers"].transform(
        lambda values: values.interpolate().bfill().ffill()
    )

    return training


def forecast_subscribers(training, future, lookback_days=30):
    predictions = []

    for city, city_data in training.groupby("city"):
        recent = city_data.tail(lookback_days)

        slope, intercept = np.polyfit(
            np.arange(len(recent)), recent["subs_clean"], 1
        )

        target = future[future["city"] == city].copy()

        days_ahead = (target["date"] - recent["date"].iloc[-1]).dt.days

        target["pred_subs"] = np.maximum(
            1, intercept + slope * (len(recent) - 1 + days_ahead)
        )

        predictions.append(target[["date", "city", "pred_subs"]])

    return pd.concat(predictions, ignore_index=True)


def add_cal_features(data):
    data = data.copy()

    data["dow_num"] = data["date"].dt.dayofweek
    data["cal_month"] = data["date"].dt.month

    data["public_holiday"] = data.groupby("date")["public_holiday"].transform("max").fillna(0)
    data["promotion_running"] = data["promotion_running"].fillna(0)

    return data


def fit_final_forecast(history, model_name, alpha, lookback_days=30):
    if model_name != "Simple Ridge":
        raise ValueError("The final pipeline supports Simple Ridge only.")

    history = add_cal_features(history.sort_values(["city", "date"]))
    origin = history["date"].max()
    cities = sorted(history["city"].unique())

    assert len(cities) == 12
    assert origin == pd.Timestamp("2026-05-31")

    expected_history = pd.MultiIndex.from_product(
        [cities, pd.date_range("2025-01-01", origin)],
        names=["city", "date"]
    )

    assert pd.MultiIndex.from_frame(history[["city", "date"]]).equals(expected_history)

    training = clean_training_series(history)

    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=28)

    future = pd.MultiIndex.from_product(
        [dates, cities], names=["date", "city"]
    ).to_frame(index=False)

    future[["public_holiday", "promotion_running"]] = 0.0
    future = add_cal_features(future)

    future = future.merge(
        forecast_subscribers(training, future, lookback_days),
        on=["date", "city"], validate="one_to_one"
    )

    features = [
        "city", "dow_num", "cal_month",
        "public_holiday", "promotion_running"
    ]

    preprocessing = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), features[:3]),
        ("num", "passthrough", features[3:])
    ])

    model = Pipeline([
        ("prep", preprocessing),
        ("reg", Ridge(alpha=alpha))
    ])

    model.fit(
        training[features],
        training["orders_clean"] / training["subs_clean"]
    )

    result = future[["date", "city"]].copy()

    result["predicted_orders"] = np.clip(
        model.predict(future[features]) * future["pred_subs"].to_numpy(),
        0, None
    ).round(2)

    result = result.sort_values(["date", "city"]).reset_index(drop=True)

    expected = pd.MultiIndex.from_product(
        [dates, cities], names=["date", "city"]
    )

    assert pd.MultiIndex.from_frame(result[["date", "city"]]).equals(expected)
    assert np.isfinite(result["predicted_orders"]).all()
    assert (result["predicted_orders"] >= 0).all()

    return result, {"ridge": model}


def main():
    parser = argparse.ArgumentParser(description="FreshBox 28-day forecast")

    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    history = pd.read_csv(args.data, parse_dates=["date"])

    result, _ = fit_final_forecast(
        history, args.model, args.alpha, args.lookback
    )

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(path, index=False, date_format="%Y-%m-%d")

    print(f"Saved {len(result)} predictions to {path}")


if __name__ == "__main__":
    main()
