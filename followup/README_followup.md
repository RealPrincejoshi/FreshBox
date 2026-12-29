# FreshBox follow-up: running and submission

## Repository layout & changes
Phases 1–4 notebooks, data, and source modules remain unchanged. Phase 5 (`notebooks/05_retention_decision.ipynb` and `src/retention_pipeline.py`) was extended with backward-compatible `month` (default `15`) and `profit_margin` (default `0.25`) parameters (CLI flags `--month` and `--profit-margin`). All follow-up work runs from `followup/FreshBox_Followup_Tasks.ipynb`, outside `notebooks/` so `run_all.py` ignores it.

## Local run (VS Code / terminal)
1. Place the mentor-provided April file at `data/raw/viva_new_month.csv`.
2. Activate the project virtual environment and run from the repository root:
   `python run_notebook.py followup/FreshBox_Followup_Tasks.ipynb`
3. Outputs are written to `followup/outputs/`. Original raw and cleaned datasets are never overwritten.

## Kaggle run
1. Import `followup/FreshBox_Followup_Tasks.ipynb` into a new Kaggle notebook.
2. Attach `freshbox-cleaned` and `after-viva-task` (April activity).
3. For Task 3, attach `kochi_m9_m11_raw_amounts.csv` or the original raw `monthly_activity.csv` (the notebook searches `/kaggle/input` for either file).
4. Run All. Outputs are saved to `/kaggle/working/freshbox_followup/`.

## Required hand-back files (in `followup/outputs/`)
- `viva_predictions.csv`: Task 1 churn probabilities for all 8,062 April customers.
- `viva_voucher_list.csv`: Task 1 voucher recipients at 25% margin.
- `viva_voucher_list_margin20.csv`: Task 2 voucher recipients at 20% margin.
- `task_notes.md`: Plain-language answers for Tasks 1, 2, and 3, plus limitations.

Supporting CSVs in `followup/outputs/` hold voucher details, March-vs-April and 25%-vs-20% comparisons, the raw Kochi M9–M11 extract, the currency audit, `monthly_activity_corrected.csv`, persona comparison metrics, persona counts, and `viva_personas_corrected.csv`.
