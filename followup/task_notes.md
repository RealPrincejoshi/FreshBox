# FreshBox follow-up — Task notes
Prince Joshi

## Task 1 — Score April (M16), predict May (M17)
- Scored 8,062 unique April customers; all have matching customer profiles.
- At risk at the existing 15% cutoff: 1,487 (18.44%).
- Selected 1,000 vouchers at INR 200 each; total cost INR 200,000. All selected customers have positive estimated net value, and the budget is not exceeded.
- Estimated net value: INR 319,261.16; estimated saves: 89.61. These are assumptions-based estimates, not realized outcomes.

### What changed from March and why
The regenerated March baseline scored 8,875 customers, with 1,621 (18.26%) flagged and 1,000 vouchers costing INR 200,000. Its estimated net value was INR 323,150.15 (the originally recorded report was INR 323,150.15). April scored 8,062 customers, a difference of -813. There were 8,062 shared IDs, 813 March IDs not observed in April and 0 April IDs not observed in March; absence does not establish cancellation.

The at-risk share increased by 0.18 percentage points. Mean predicted probability decreased from 8.93% to 8.77%. For shared IDs, mean probability changed by +1.24 percentage points. Their March mean predicted probability was 7.53%, while March IDs absent from April had a March mean of 22.84%. Consequently, the overall April mean can decline even while the comparable customers become higher-risk; removing a high-risk group changes the composition. The at-risk count declined because the cohort is smaller, while its flagged share rose. April has four inferred subscription weeks and March five, so the comparison uses weekly rates: orders per week 0.650 to 0.672; skip rate 0.316 to 0.328; average paid spend per week INR 735.18 to INR 764.51. Estimated standard monthly spend (all observed history) was INR 3,053.41 in March and INR 3,168.67 in April.

The expected net value decreased by INR 3,888.99. The model and business formula are unchanged. The different customer mix, observed activity, recent/history-derived features and estimated spending can explain why the predicted distribution and ranking differ; these descriptive comparisons do not prove the cause of any individual's risk change. Actual May churn labels are not supplied, so May accuracy or a confusion matrix cannot be calculated.

## Task 2 — Change profit margin to 20%
The same probabilities and spending estimates were used. The number with positive expected net value changed from 1,285 to 986. The voucher list changed from 1,000 to 986; 14 recipients dropped and 0 added. Cost changed from INR 200,000 to INR 197,200. Expected net value changed from INR 319,261.16 to INR 215,420.16 (-103,841.00). The uniform lower margin reduces benefit before cost by 20%, without changing the risk-times-spend ranking. Customers can cease to qualify if their estimated net becomes nonpositive. The budget is a cap, not a requirement to spend all of it.

## Task 3 — Correct Kochi amounts in months 9–11
The mentor clarified that every order and discount amount in this group was in paise. The scope contains 1,122 distinct customer-month records after exact-duplicate removal. The old >20,000 rule had already flagged 1,039; 83 records have both raw amounts zero. I applied raw amounts divided by 100 to every target record and verified that values outside the scope were unchanged. Compared with the old cleaned data, 0 rows require an additional numerical change. Dividing the previously corrected values again would be incorrect.

The original selected five-cluster K-Means configuration was rerun on M8 training, M12 comparison, M14 later evaluation and M15 March assignments. M12 persona changes: 0; March persona changes: 0 out of 8,875. The currency issue lies outside the March three-month window and M8 fit period, and the corrected amounts were compared directly against the existing cleaned values. ARI is 1.00 (identical group assignments); M12 silhouette is 0.2642 before and 0.2642 after. See the saved persona metrics and counts for the before/after evidence. No claim of improved unseen accuracy is made.

## Implementation and limitations
The follow-up retains the existing FreshBox churn feature engineering, model configuration, at-risk rule and five-cluster K-Means methodology. No new ML system was built.

The original Phase 5 notebook generates `src/retention_pipeline.py`. Its source definitions were extended to support configurable scoring month and profit margin, while preserving the original M15 and 25% defaults. March M15/25%, April M16/25% and April M16/20% voucher selections were tested and matched the verified reference outputs.

The follow-up notebook contains the execution and validation for all three tasks. The existing churn and segmentation methodology was retained; `src/churn_pipeline.py` and `src/segmentation.py` were not modified.

April's four-week treatment and rating-scale conversion follow the observed data and existing cleaning convention. The model uses historical labelled data, without using unknown May outcomes.

For Task 3, raw Kochi amounts were divided by 100 within the specified scope. The existing cleaned data already contained the corrected values, so no additional numerical changes were required. Before-and-after persona assignments were identical.

Expected saves and net value are assumptions-based estimates, not realized outcomes. Actual May churn labels are unavailable, so May prediction accuracy cannot be measured.

AI assistance was used with mentor permission, as reported by the author.
