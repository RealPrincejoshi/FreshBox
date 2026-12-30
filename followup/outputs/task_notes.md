# FreshBox Follow-up — Task Notes
Author: Prince Joshi

## Task 1 — Score April (M16), Predict May (M17)
- April customers scored: 8,062 (all unique, all matched to customer profiles)
- Customers at risk (15% cutoff): 1,487 (18.44%)
- Vouchers selected: 1,000 at INR 200 each; total cost: INR 200,000
- Expected net value: INR 319,261.16; expected saves: 89.61

### What changed from March and why
- March baseline: 8,875 customers, 1,621 at risk (18.26%), 1,000 vouchers costing INR 200,000, expected net INR 323,150.15.
- Cohort shift: 8,062 shared IDs, 813 March IDs absent from April, 0 new April IDs (absence does not confirm cancellation).
- Of the March customers missing in April, 471 were at risk. Removing them reduced the at-risk percentage among returning customers to 14.26%.
- After using April activity, 910 returning customers became at risk and 573 moved below the 15% cutoff. As a result, the at-risk percentage increased to 18.44%.
- The overall average risk decreased because the customers missing in April had higher average risk, while the average risk of returning customers increased.
- Weekly activity rates (April has 4 inferred weeks vs. 5 in March): orders/week 0.650 to 0.672; skip rate 0.316 to 0.328; spend/week INR 735.18 to INR 764.51; estimated monthly spend (all history) INR 3,053.41 to INR 3,168.67.
- Expected net value changed by INR -3,888.99 under the unchanged model and formula.

## Task 2 — Profit Margin Changed from 25% to 20%
- Only profit margin changed (25% to 20%); predictions, spend estimates, cost, effectiveness, and budget stayed fixed.
- Positive expected-net customers: 1,285 to 986
- Vouchers selected: 1,000 to 986 (14 removed, 0 added)
- Total cost: INR 200,000 to INR 197,200
- Expected net value: INR 319,261.16 to INR 215,420.16 (INR -103,841.00)
- A lower profit margin reduces the expected profit from each retained customer. Since the voucher still costs INR 200, some customers are no longer profitable to target. We therefore select fewer customers and leave INR 2,800 of the budget unused.

## Task 3 — Kochi M9–M11 Paise-to-Rupee Fix & Persona Rerun
- Scope: 1,122 distinct Kochi customer-month records in M9–M11 (after exact duplicate removal).
- Previously flagged by the >20,000 rule: 1,039; rows with both raw amounts equal to 0: 83.
- Rebuilt directly from raw amounts divided by 100 (not divided twice). Additional numerical changes vs. `monthly_activity_clean.csv`: 0.
- K-Means (K=5) rerun results — M12: 0 changes (ARI 1.00, silhouette 0.2642 to 0.2642, DBI 1.2686 to 1.2686); M14: 0 changes (ARI 1.00); M15 March: 0 changes out of 8,875 (ARI 1.00).

## Limitations and Implementation Notes
- May churn labels are unavailable, so May accuracy or a confusion matrix cannot be measured.
- Predicted churn is not confirmed cancellation, and expected saves/net value are assumption-based estimates.
- Phases 1–4 are preserved unchanged; Phase 5 (`notebooks/05_retention_decision.ipynb` and `src/retention_pipeline.py`) was extended with backward-compatible `month` (default 15) and `profit_margin` (default 0.25) parameters.
- AI assistance was used with mentor permission.
