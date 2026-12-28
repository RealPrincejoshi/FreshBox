import argparse
from pathlib import Path
import numpy as np
import pandas as pd

FIVE_WEEK_MONTHS = {3, 6, 9, 12, 15}
STANDARD_WEEKS = 4.333333333333333
VOUCHER_COST = 200
EFFECTIVENESS = 0.3
RETENTION_MONTHS = 6
PROFIT_MARGIN = 0.25
MAX_VOUCHERS = 1000
SPEND_METHOD = 'avg_history'

def build_panel(ma, tf):
    panel = pd.concat([ma, tf], ignore_index=True).copy()
    panel["weeks"] = np.where(panel["month"].isin(FIVE_WEEK_MONTHS), 5, 4)
    panel["norm_spend"] = panel["order_value_inr"] / panel["weeks"] * STANDARD_WEEKS
    assert not panel.duplicated(["customer_id", "month"]).any()
    return panel.sort_values(["customer_id", "month"])


def spending_at(panel, month, value_col="norm_spend"):
    history = panel[panel["month"] <= month]
    current = history[history["month"] == month].set_index("customer_id")
    spend = current[[value_col]].rename(columns={value_col: "latest_spend"})
    for window in [3, 6]:
        recent = history[history["month"] >= month - window + 1]
        spend[f"avg_{window}m"] = recent.groupby("customer_id")[value_col].mean()
    spend["avg_history"] = history.groupby("customer_id")[value_col].mean()
    return spend.reset_index()


def score_customers(frame, method, profit_margin=PROFIT_MARGIN):
    if not 0 <= profit_margin <= 1:
        raise ValueError("Profit margin must be between 0 and 1.")
    spend = frame[method]
    risk_value = frame["churn_probability"] * spend
    return frame.assign(estimated_spend=spend, risk_value=risk_value,
        expected_net=risk_value * EFFECTIVENESS * RETENTION_MONTHS * profit_margin - VOUCHER_COST)


def choose(frame, score, positive_only=False):
    eligible = frame[frame[score] > 0] if positive_only else frame
    return eligible.sort_values([score, "customer_id"], ascending=[False, True]).head(MAX_VOUCHERS)


def final_vouchers(ma, tf, churn, month=15, profit_margin=PROFIT_MARGIN):
    assert tf["customer_id"].is_unique and churn["customer_id"].is_unique
    assert set(tf["customer_id"]) == set(churn["customer_id"])
    assert churn["churn_probability"].between(0, 1).all()
    assert tf["month"].eq(month).all() and ma["month"].between(1, month - 1).all()
    panel = build_panel(ma, tf)
    assert np.isfinite(panel["norm_spend"]).all() and panel["norm_spend"].ge(0).all()
    candidates = churn.merge(spending_at(panel, month), on="customer_id", validate="one_to_one")
    chosen = choose(score_customers(candidates, SPEND_METHOD, profit_margin), "expected_net", True)
    assert len(chosen) <= MAX_VOUCHERS and chosen["expected_net"].gt(0).all()
    return chosen[["customer_id"]]


def main():
    parser = argparse.ArgumentParser(description="FreshBox voucher allocation")
    for name in ["history", "test", "churn", "output"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--month", type=int, default=15)
    parser.add_argument("--profit-margin", type=float, default=PROFIT_MARGIN)
    args = parser.parse_args()
    result = final_vouchers(
        pd.read_csv(args.history), pd.read_csv(args.test),
        pd.read_csv(args.churn), month=args.month,
        profit_margin=args.profit_margin
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Saved {len(result)} voucher recipients to {output}")


if __name__ == '__main__':
    main()
