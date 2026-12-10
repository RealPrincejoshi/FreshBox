# Run individual phases

Run from the repository root in the installed virtual environment. Run Phase 1 before the others, and Phase 3 before Phase 5.

## Full experiments

```bash
python run_notebook.py notebooks/01_data_audit.ipynb
python run_notebook.py notebooks/02_customer_segmentation.ipynb
python run_notebook.py notebooks/03_churn_prediction.ipynb
python run_notebook.py notebooks/04_order_forecasting.ipynb
python run_notebook.py notebooks/05_retention_decision.ipynb
```

## Selected methods without notebooks

```bash
python src/data_cleaning.py
python src/segmentation.py
python src/run_churn.py --output reports/churn_cli_check.csv
python src/forecast_pipeline.py --data data/processed/daily_city_orders_clean.csv --model "Equal Blend (Ridge + LGB + XGB)" --alpha 1.0 --lookback 30 --output reports/standalone_forecast.csv
python src/retention_pipeline.py --history data/processed/monthly_activity_clean.csv --test data/processed/test_features_clean.csv --churn submissions/churn_test.csv --output reports/voucher_cli_check.csv
```

The last three commands write check files rather than overwrite the submitted predictions. Use the full notebook run for model comparison and final saved models. On headless Linux, use `MPLBACKEND=Agg` for plotting scripts. If the cleaning or segmentation notebooks change, regenerate their scripts with `python src/export_analysis_scripts.py`.

## Recheck and regenerate reports

```bash
python src/prepare_delivery.py
python src/build_reports.py
```
