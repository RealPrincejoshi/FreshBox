"""Train the selected churn blend and write test predictions without a notebook."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from churn_pipeline import build_churn_features, get_feature_lists, train_blend_model, predict_churn_proba

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description='Train the final churn model and score March customers.')
    parser.add_argument('--output', required=True, help='Path for the two-column prediction CSV')
    args = parser.parse_args()
    clean = ROOT / 'data/processed'
    cs = pd.read_csv(clean / 'customers_clean.csv', parse_dates=['signup_date'])
    ma = pd.read_csv(clean / 'monthly_activity_clean.csv')
    lt = pd.read_csv(clean / 'labels_train_clean.csv')
    tf = pd.read_csv(clean / 'test_features_clean.csv')
    panel = build_churn_features(cs, ma, tf)
    train = lt.merge(panel, left_on=['customer_id', 'snapshot_month'], right_on=['customer_id', 'month'], how='left', validate='one_to_one')
    test = tf[['customer_id', 'month']].merge(panel, on=['customer_id', 'month'], how='left', validate='one_to_one')
    features, numbers, categories = get_feature_lists(train)
    bundle = train_blend_model(train, features, numbers, categories)
    probs = predict_churn_proba(bundle, test)
    result = pd.DataFrame({'customer_id': test.customer_id, 'churn_probability': np.round(probs, 6)})
    assert result.customer_id.tolist() == tf.customer_id.tolist()
    assert result.churn_probability.between(0, 1).all()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f'Saved {len(result)} churn probabilities to {output}')


if __name__ == '__main__':
    main()
