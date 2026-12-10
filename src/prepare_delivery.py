"""Build the app table and verify submission files from the latest notebook outputs."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT
CLEAN = OUT / 'data/processed'
SUB = OUT / 'submissions'
REPORTS = OUT / 'reports'
PERSONAS = ROOT / 'outputs/segmentation'
sys.path.insert(0, str(OUT / 'src'))
from churn_pipeline import build_churn_features, predict_churn_proba
from retention_pipeline import build_panel, spending_at, SPEND_METHOD, EFFECTIVENESS, RETENTION_MONTHS, PROFIT_MARGIN, VOUCHER_COST, MAX_VOUCHERS


def rank_vouchers(customers, budget, cost, effectiveness, months, margin):
    """Fixed equal voucher costs: take positive expected value, up to the budget."""
    if cost <= 0 or budget < 0:
        raise ValueError('Cost must be positive and budget cannot be negative.')
    ranked = customers.copy()
    ranked['expected_net'] = ranked['churn_probability'] * ranked['estimated_spend'] * effectiveness * months * margin - cost
    eligible = ranked[ranked['expected_net'] > 0]
    eligible = eligible.sort_values(['expected_net', 'customer_id'], ascending=[False, True])
    return eligible.head(int(budget // cost))


def main():
    cs = pd.read_csv(CLEAN / 'customers_clean.csv')
    ma = pd.read_csv(CLEAN / 'monthly_activity_clean.csv')
    tf = pd.read_csv(CLEAN / 'test_features_clean.csv')
    lt = pd.read_csv(CLEAN / 'labels_train_clean.csv')
    dco = pd.read_csv(CLEAN / 'daily_city_orders_clean.csv')
    churn = pd.read_csv(SUB / 'churn_test.csv')
    orders = pd.read_csv(SUB / 'orders_forecast.csv')
    vouchers = pd.read_csv(SUB / 'voucher_list.csv')
    personas = pd.read_csv(PERSONAS / 'customer_personas.csv')
    summary = pd.read_csv(PERSONAS / 'persona_summary.csv')
    issues = pd.read_csv(REPORTS / 'issues_log_master.csv')
    val = pd.read_csv(CLEAN / 'val_churn_predictions.csv')
    checks = {}
    checks['churn_schema'] = list(churn.columns) == ['customer_id', 'churn_probability']
    checks['churn_coverage'] = churn.customer_id.is_unique and churn.customer_id.tolist() == tf.customer_id.tolist()
    checks['churn_probability_range'] = bool(churn.churn_probability.between(0, 1).all())
    checks['forecast_schema'] = list(orders.columns) == ['date', 'city', 'predicted_orders']
    expected_dates = pd.date_range('2026-06-01', periods=28).strftime('%Y-%m-%d')
    expected = {(d, c) for d in expected_dates for c in dco.city.unique()}
    checks['forecast_coverage'] = len(orders) == 336 and set(zip(orders.date, orders.city)) == expected
    checks['forecast_valid'] = bool(np.isfinite(orders.predicted_orders).all() and orders.predicted_orders.ge(0).all())
    checks['voucher_schema'] = list(vouchers.columns) == ['customer_id']
    checks['voucher_coverage_and_budget'] = vouchers.customer_id.is_unique and set(vouchers.customer_id).issubset(tf.customer_id) and len(vouchers) <= MAX_VOUCHERS
    checks['persona_coverage'] = personas.customer_id.is_unique and set(personas.customer_id) == set(tf.customer_id)
    checks['issue_log'] = issues.issue_id.is_unique and len(issues) == 18
    checks['validation_coverage'] = len(val) == len(lt[lt.snapshot_month >= 12]) and not val.duplicated(['customer_id','snapshot_month']).any()

    # Rebuild test features with the standalone script, not notebook variables.
    bundle = joblib.load(OUT / 'models/churn_blend_model.joblib')
    panel = build_churn_features(cs, ma, tf)
    test = tf[['customer_id']].merge(panel[panel.month == 15], on='customer_id', validate='one_to_one')
    probs = predict_churn_proba(bundle, test)
    checks['standalone_churn_feature_and_prediction_parity'] = bool(np.allclose(probs, churn.churn_probability, atol=0.00000051, rtol=0))

    # Local LR contributions are signed log-odds contributions, not causal effects
    # or exact explanations of the blended probability.
    X = test[bundle['feature_cols']]
    lr = bundle['lr_model']
    transformed = lr.named_steps['prep'].transform(X)
    if hasattr(transformed, 'toarray'):
        transformed = transformed.toarray()
    names = lr.named_steps['prep'].get_feature_names_out()
    contributions = transformed * lr.named_steps['clf'].coef_[0]
    top = np.argsort(-contributions, axis=1)[:, :3]
    explanations = []
    for i, indices in enumerate(top):
        reasons = [str(names[j]).split('__', 1)[-1].replace('_', ' ') for j in indices if contributions[i, j] > 0]
        explanations.append('; '.join(reasons) if reasons else 'No positive LR feature contribution among the top three.')

    lookup = test[['customer_id','city','plan_type','orders_per_week','skip_rate','last_known_rating','total_friction']].copy()
    lookup['lr_risk_factors'] = explanations
    lookup = lookup.merge(churn, on='customer_id', validate='one_to_one')
    lookup = lookup.merge(personas[['customer_id','persona']], on='customer_id', validate='one_to_one')
    lookup = lookup.merge(summary[['persona','marketing_action']], on='persona', validate='many_to_one')
    spend = spending_at(build_panel(ma, tf), 15)
    spend = spend[['customer_id', SPEND_METHOD]].rename(columns={SPEND_METHOD:'estimated_spend'})
    lookup = lookup.merge(spend, on='customer_id', validate='one_to_one')
    lookup['expected_net'] = lookup.churn_probability * lookup.estimated_spend * EFFECTIVENESS * RETENTION_MONTHS * PROFIT_MARGIN - VOUCHER_COST
    lookup['voucher_selected'] = lookup.customer_id.isin(vouchers.customer_id)
    ranked = rank_vouchers(lookup, MAX_VOUCHERS * VOUCHER_COST, VOUCHER_COST, EFFECTIVENESS, RETENTION_MONTHS, PROFIT_MARGIN)
    checks['voucher_ranking_parity'] = ranked.customer_id.tolist() == vouchers.customer_id.tolist()
    checks['app_complete'] = len(lookup) == len(tf) and lookup[['persona','churn_probability','estimated_spend','expected_net']].notna().all().all()
    checks['zero_eligible_scenario'] = rank_vouchers(lookup, 200000, 200, 0, 6, .25).empty
    checks['reduced_budget_scenario'] = len(rank_vouchers(lookup, 100000, 200, .30, 6, .25)) <= 500
    checks['forecast_cli_parity'] = orders.equals(pd.read_csv(REPORTS / 'standalone_forecast.csv'))
    checks['voucher_cli_parity'] = vouchers.equals(pd.read_csv(REPORTS / 'voucher_cli_check.csv'))
    checks = {k: bool(v) for k, v in checks.items()}
    (OUT/'outputs').mkdir(exist_ok=True)
    lookup.to_csv(OUT/'outputs/customer_lookup.csv', index=False)
    y = val.churned_next_month
    p = val.churn_probability
    metrics = {'validation_rows': len(val), 'roc_auc': roc_auc_score(y,p), 'pr_auc': average_precision_score(y,p), 'brier': brier_score_loss(y,p), 'log_loss': log_loss(y,p), 'historical_churn': float(lt.churned_next_month.mean()), 'test_mean_risk': float(churn.churn_probability.mean()), 'threshold_15_precision': precision_score(y,p>=.15), 'threshold_15_recall': recall_score(y,p>=.15), 'threshold_15_f1': f1_score(y,p>=.15), 'threshold_20_f1': f1_score(y,p>=.20), 'at_risk_count': int((churn.churn_probability>=.15).sum()), 'forecast_total': float(orders.predicted_orders.sum()), 'voucher_count': len(vouchers), 'voucher_cost': len(vouchers)*VOUCHER_COST, 'expected_net': float(ranked.expected_net.sum()), 'expected_saves': float(ranked.churn_probability.sum()*EFFECTIVENESS), 'spend_method': SPEND_METHOD}
    (REPORTS/'metrics.json').write_text(json.dumps(metrics,indent=2))
    (REPORTS/'verification.json').write_text(json.dumps(checks,indent=2))
    for k,v in checks.items(): print('PASS' if v else 'FAIL', k)
    if not all(checks.values()): raise AssertionError('One or more delivery checks failed.')
    print(f'{sum(checks.values())}/{len(checks)} delivery checks passed.')

if __name__ == '__main__':
    main()
