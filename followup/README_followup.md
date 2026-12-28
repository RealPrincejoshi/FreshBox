# FreshBox follow-up: running and submission

## Kaggle
1. Import `FreshBox_followup_complete.ipynb` into a NEW Kaggle notebook.
2. Attach the two datasets you already added: `freshbox-cleaned` (the four cleaned tables) and `after-viva-task` (April activity). Keep datasets private and only upload data you are permitted to share.
3. For Task 3, attach `kochi_m9_m11_raw_amounts.csv` from this package as an additional private input, or attach the original raw `monthly_activity.csv`. The notebook searches Kaggle inputs for either exact filename. The other Python scripts do not need separate upload: the reusable functions were copied into notebook cells from the original repository.
4. Run All. The notebook saves results under `/kaggle/working/freshbox_followup/`. It will train the original selected churn blend once. No forecasting or algorithm search is run.

## VS Code / existing repository
Keep the original notebooks and data unchanged. Create a `followup/` folder under the repository root and place this notebook there (not in `notebooks/`, to avoid running it unexpectedly in the original run-all pipeline). Place the mentor-provided April CSV at `data/raw/viva_new_month.csv` locally. The notebook automatically reads the original cleaned and raw tables from the repository root (or its parent if run inside `followup/`). Use the existing project's Python requirements. Output files are written to `followup_outputs/` relative to the notebook execution directory. Alternatively, set `FRESHBOX_ROOT`, `FRESHBOX_APRIL` and `FRESHBOX_OUTPUT` environment variables if your paths differ.

## Required files
- `viva_predictions.csv`: Task 1 probability submission.
- `viva_voucher_list.csv`: Task 1 at 25% margin.
- `viva_voucher_list_margin20.csv`: Task 2 revised list (the base list has been kept separately for comparison).
- `task_notes.md`: Task 1, 2 and 3 reasoning and outputs.
- `FreshBox_followup_complete.ipynb`: code for all three tasks.

Additional files contain voucher details, comparison tables, the corrected historical table, corrected March personas, the raw-amount extract and the currency audit. `monthly_activity_corrected.csv` is a separate output, not an overwrite of the original data. The source dataset contains customer IDs; only commit/share data if you have the mentor's permission. Review the notebook and results, then commit the actual code and required outputs to your project repository. No remote repository has been modified by this package.

The notebook was executed locally with Python 3.12, pandas 2.2.3, scikit-learn 1.8.0, and XGBoost 3.1.3 CPU; Kaggle has not been retested from its live notebook. Small environment-dependent numerical differences are possible. The original March baseline and saved persona assignments were independently checked.
