# FreshBox Follow-up Tasks

## 1. Objective

This follow-up uses April 2026 customer activity (M16)
to complete three tasks:

1. Predict May churn and prepare a voucher list
   using a 25% profit margin.
2. Recalculate the voucher list using a 20% profit margin.
3. Verify Kochi's currency correction for months 9–11
   and rerun customer segmentation.

## 2. Changes to the original project

The original Phase 1 to Phase 4 analysis methods remain
unchanged.

Phase 5 was updated to accept the scoring month and profit
margin as parameters. The default values remain month 15
and a 25% profit margin.

All follow-up tasks are completed in
`followup/FreshBox_Followup_Tasks.ipynb`.

The follow-up notebook runs separately from the original
five phases. The original datasets and submission files
are preserved.

## 3. Run locally using VS Code

1. Place the April dataset at `data/raw/viva_new_month.csv`.
2. Activate the project virtual environment.
3. Run the following command from the project root:

   ```bash
   python run_notebook.py followup/FreshBox_Followup_Tasks.ipynb
   ```

4. The results are saved in `followup/outputs/`.

You can also open the follow-up notebook directly in
VS Code and select Run All.

## 4. Run using Kaggle

1. Import `FreshBox_Followup_Tasks.ipynb`.
2. Attach the `freshbox-cleaned` and `after-viva-task`
   datasets.
3. Attach either `kochi_m9_m11_raw_amounts.csv`
   or the original raw `monthly_activity.csv` for Task 3.
4. Run all cells.

The results are saved in
`/kaggle/working/freshbox_followup/`.

## 5. Results

| Metric | Result |
|---|---:|
| April customers scored | 8,062 |
| Customers at risk | 1,487 |
| At-risk percentage | 18.44% |
| Vouchers at 25% margin | 1,000 |
| Vouchers at 20% margin | 986 |
| Kochi records checked | 1,122 |
| Additional currency corrections | 0 |
| March persona changes | 0 |

The 15% churn threshold identifies customers at risk.
Voucher recipients are selected based on positive expected
net value within the available budget.

## 6. Main output files

All local results are available in `followup/outputs/`.

| File | Purpose |
|---|---|
| `viva_predictions.csv` | May churn probabilities for April customers |
| `viva_voucher_list.csv` | Selected customers at 25% margin |
| `viva_voucher_list_margin20.csv` | Selected customers at 20% margin |
| `task_notes.md` | Explanation and findings for all three tasks |

The remaining CSV files contain detailed voucher
calculations, month and margin comparisons, corrected
currency values and customer segmentation results.

## 7. Limitations

Actual May churn labels are unavailable, so May prediction
accuracy cannot be measured.

Expected profit and expected customers saved are estimates
based on the model predictions and business assumptions.