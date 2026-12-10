# 1. Data audit and cleaning

Prince Joshi | Strategy report | Phase 1 | 15 marks | Part 1 of 2

## Objective

Make the supplied data reliable before training any model. Understand what each row means before changing values.

## Step 1. Check the five source files

Read each file, inspect its shape, columns, missing values, duplicates and ranges. Customer IDs join customer records; customer ID and month join activity and labels. Daily orders use city and date.

| File | Raw rows | Clean rows | One row means |
| --- | --- | --- | --- |
| customers | 20,574 | 20,574 | Customer |
| monthly_activity | 155,262 | 154,842 | Customer-month |
| labels_train | 119,818 | 119,818 | Labelled snapshot |
| test_features | 8,875 | 8,875 | March customer |
| daily_city_orders | 6,196 | 6,192 | City-day |



## Step 2. Investigate customer and activity problems

Check the distribution before cleaning. Keep missing values where the true value is unknown. Do not delete a valid customer just because one field is wrong.

| Finding | Decision and reason |
| --- | --- |
| 69 household sizes equal 99 | Treat as missing; keep a flag. Other observed sizes are 1–6. |
| 19 city labels for 12 cities | Strip spaces, fix case and map known synonyms. |
| 420 repeated activity rows | Remove exact duplicates so activity is counted once. |
| Ratings reach 10 from M8 | Divide later ratings by two; the scale and averages support the change. Keep blanks as missing. |
| Kochi bills in M9–M11 | Divide affected amounts and discounts by 100; the pattern suggests paise rather than rupees. |



Evidence: notebook 01, saved investigations and reports/issues_log_master.csv. Source error causes are inferred, not confirmed by operations.

# 1. Data audit and cleaning (continued)

Prince Joshi | Strategy report | Phase 1 | Part 2 of 2

## Step 3. Check service and time fields

Negative delays and delays greater than orders are unreliable; retain missingness flags instead of inventing counts. Remove last_login_date because many historical rows contain future dates. This prevents the model from using information unavailable at the snapshot date.

## Step 4. Check the daily calendar

Remove 12 exact duplicate city-day rows, restore eight missing Lucknow dates, and flag two Chennai zero-order days. Keep unknown daily values missing at this stage. Date parsing is preparation, not a source-data defect.

## Step 5. Check joins and prepare the test data

Use the same cleaning rules on March inputs. Check customer IDs, key uniqueness, valid labels and matching columns. The 9,798 activity rows without labels are consistent with activity during a month versus eligibility at month end; exact cancellation dates are unknown. Of 166 comparable city-month totals, 165 differ between the order sources. Leave that issue open and keep the forecasting source separate.

## Step 6. Find business patterns using clean data

Historical next-month churn is 8.10%. Lower ratings and low app use are associated with greater churn. The order averages show a recurring higher-volume pattern in M3, M6, M9, M12 and M15. This motivates weekly rates, but does not prove the billing calendar. 619 March customers have no observed earlier activity.

| Business observation | How it helps later |
| --- | --- |
| Low ratings and engagement | Candidate churn predictors; investigate service issues. |
| Recurring monthly order pattern | Compare rates on a common time scale. |
| Weekday demand changes | Use calendar features for forecasting. |
| Customers without history | Allow shorter histories and missing prior-month features. |



## Results and limitations

Five clean files and 18 audit entries are generated. The cleaning script reproduces the notebook outputs. The remaining source mismatch and uncertain anomaly causes are recorded. EDA uses all labelled months and is descriptive, not an untouched model test.

Evidence: notebook 01, issues_log_master.csv and data/processed/.

# 2. Customer segmentation

Prince Joshi | Strategy report | Phase 2 | 10 marks

## Objective

Find a few customer groups that marketing can understand and act on. The goal is not to predict individual cancellations.

## Step 1. Build customer behaviour

Use up to three calendar months per snapshot. Group activity by customer and calculate average spend, discount share, skipped weeks, app sessions and support tickets. Compare six features (including average orders) with five. Fit the imputer and StandardScaler on M8 so rupee values do not dominate distance.

## Step 2. Compare models

Train on M8 (M6–M8), compare on M12, check M14 and apply to M15. Test K-Means and Gaussian Mixture Models with K=2–8 for both feature sets (28 configurations). Silhouette is higher for better separation; DBI is lower for better compactness relative to separation.

| Model / feature set | K | M12 silhouette | DBI |
| --- | --- | --- | --- |
| K-Means / Full | 3 | 0.2970 | 1.2176 |
| K-Means / Reduced | 3 | 0.2858 | 1.2366 |
| K-Means / Full | 5 | 0.2715 | 1.2526 |
| K-Means / Reduced | 5 | 0.2642 | 1.2686 |



## Step 3. Select and check five groups

K=3 separates better, but five groups distinguish support-heavy, high-spend, engaged, discount-focused and skipping customers. Reduced K=5 has resampling ARI 0.9743, M14 silhouette 0.2675 and temporal ARI 0.2901. The model is stable under resampling but membership changes over time. The three-month window is a practical choice, not a proven optimum.

| Persona | March size | Feb. churn | Marketing action |
| --- | --- | --- | --- |
| Disengaged skippers | 2559 | 11.77% | Test flexible delivery reminders |
| Service-friction customers | 986 | 15.19% | Proactive support and service recovery |
| Highly engaged customers | 2345 | 4.19% | Test loyalty or referral rewards |
| Discount-focused customers | 1348 | 9.22% | Test capped targeted discounts |
| High-spend customers | 1637 | 8.55% | Recommend premium meal options |



March sizes cover all 8,875 current customers. February churn means February members cancelling in March, not March members cancelling in April. April labels are hidden. Evidence: notebook 02, experiment_log.csv, stability.csv and persona sheet.

# 3. Churn prediction

Prince Joshi | Strategy report | Phase 3 | 20 marks | Part 1 of 2

## Objective

Estimate each March customer’s probability of cancelling in April. The target is 1 for cancellation in the following month and 0 otherwise. A paused subscription is not churn.

## Step 1. Split by time

Train on M3–M11 and compare on M12–M14. Refit the chosen model on M3–M14 before predicting M15. Keep IDs and target labels out of predictors. A random split would mix earlier and later snapshots. Around 8% of labelled rows are churners, so accuracy alone is misleading.

## Step 2. Create features

Divide monthly counts by the inferred number of weeks. Sort by customer and month. Use shift for the previous observation, rolling averages for recent behaviour and expanding averages for all observed history. Forward-fill only past ratings. Add tenure and profile information. The final model uses 63 features.

| Feature experiment (Logistic Regression) | Validation ROC-AUC |
| --- | --- |
| Dummy prior | 0.5000 |
| Current-month activity | 0.7845 |
| Weekly normalization | 0.7861 |
| Recent history | 0.8056 |
| Lifetime averages and changes | 0.8211 |
| Full customer profile | 0.8219 |



## Step 3. Check assumptions

Profile fields may have changed since signup. A comparison using only signup-immutable fields scored 0.8213 versus 0.8219 for the full profile. Both delay-missing treatments gave ROC-AUC 0.8219; retain the missingness flag. Unknown delays are not confirmed zero delays.

## Evaluation metrics

ROC-AUC measures ranking across thresholds; average precision focuses on ranking the positive class. Brier score and log loss measure probability error because the voucher decision uses probabilities directly.

Evidence: notebook 03, feature experiments and missing-delay checks (cells 67–98). Values are from the recorded local execution.

# 3. Churn prediction (continued)

Prince Joshi | Strategy report | Phase 3 | Part 2 of 2

## Step 4. Compare models and choose the blend

Train Logistic Regression, Random Forest, LightGBM and XGBoost on the same split. Also compare blend weights. Equal weights are simple and competitive; other weights give slightly higher scores, so do not claim the blend is best on every metric.

| Model | ROC-AUC | Avg. precision | Brier |
| --- | --- | --- | --- |
| Logistic Regression | 0.8219 | 0.3454 | 0.0669 |
| Random Forest | 0.8158 | 0.3330 | 0.0685 |
| LightGBM | 0.8255 | 0.3496 | 0.0666 |
| XGBoost | 0.8264 | 0.3508 | 0.0666 |
| Equal blend | 0.8262 | 0.3532 | 0.0665 |



## Step 5. Set the outreach rule

Flag risk at 15% or more. On validation, precision is 29.2% and recall 56.6%. F1 at 15% is 0.3856; 20% has slightly higher F1 (0.3867). Keep 15% to find more churners for outreach, not as a compulsory voucher rule.

## Step 6. Check mistakes and probabilities

Compare predicted and actual churn across ten risk groups. At 15%, 1,041 churners are missed and 3,284 non-churners are flagged. Customers with no prior history have ROC-AUC 0.7411 versus 0.8294 for returning customers. Low ratings, skipping and declining engagement are useful signals, not proven causes.

## Step 7. Train and save the result

Refit on all labelled months and average the two model probabilities. Export all 8,875 IDs to churn_test.csv; 1,621 are flagged. Validation log loss is 0.2326. The script reproduces the final probabilities.

Evidence: notebook 03, model comparison, calibration, fold and error tables; metrics.json and churn_test.csv. Validation informed model choice; April outcomes are hidden.

# 4. Daily order forecasting

Prince Joshi | Strategy report | Phase 4 | 10 marks | Part 1 of 2

## Objective

Forecast orders for each of 12 cities for 1–28 June 2026 so operations can plan ingredients and staff.

## Step 1. Prepare time series

Use the daily city orders source through 31 May. Handle missing and flagged days within each training period, not using future observations. Compare forecasts with actual demand on four historical 28-day folds.

## Step 2. Separate subscriber trend and order rate

Predict future active subscribers with a linear trend. Predict orders per subscriber using city, weekday, calendar features and historical lags. Multiply the two predictions. Lags of at least 28 days are available for every day in the forecast horizon, avoiding recursive insertion of predicted orders.

| Subscriber method | Selection WAPE (%) |
| --- | --- |
| 30-day trend | 0.5575 |
| Last known count | 1.0524 |
| 60-day trend | 1.1713 |
| 90-day trend | 1.4548 |



## Step 3. Compare order models

Use the first three folds for selection and the fourth as a later-period check. WAPE = total absolute error divided by total actual orders, multiplied by 100. MAE gives error in orders, while RMSE penalizes large errors.

| Model | Selection WAPE (%) |
| --- | --- |
| Equal blend (Ridge, LightGBM, XGBoost) | 13.46 |
| XGBoost rate | 13.51 |
| Ridge rate | 13.53 |
| LightGBM rate | 13.54 |
| Random Forest rate | 13.70 |
| Holt-Winters | 14.43 |
| Same-weekday average | 15.86 |
| Last-week seasonal naive | 20.04 |
| Last-day naive | 34.28 |



Evidence: notebook 04 and reports/phase4_evidence.md. These are historical model-selection results.

# 4. Daily order forecasting (continued)

Prince Joshi | Strategy report | Phase 4 | Part 2 of 2

## Step 4. Check the design choices

Subscriber-scaled XGBoost had WAPE 13.51% versus 14.84% for direct-order XGBoost in the comparison. Keeping the flagged Chennai zeros gave 13.58%. These tests support the chosen approach; they do not establish the true cause of zero demand.

## Step 5. Check the later fold

The equal blend has WAPE 13.94% versus 19.01% for the last-week baseline. Individual models are close, and XGBoost is slightly better on the later fold. Keep the equal blend selected from the first three folds. The historical folds were previously explored.

## Step 6. Find where the forecast goes wrong

City-level errors differ. Lucknow, Kochi and Indore have relatively high percentage errors in the recorded error analysis. Holidays and unannounced promotions are harder to forecast.

| Error group | WAPE (%) | Interpretation |
| --- | --- | --- |
| Lucknow | 19.45 | Smaller demand makes percentage error larger. |
| Kochi | 18.37 | Review local demand fluctuations. |
| Indore | 16.82 | Review local demand fluctuations. |
| Normal days | 12.67 | Lower error in recorded comparison. |
| Public holidays | 23.10 | Demand changes on holidays. |
| Unannounced promotions | 18.31 | Extra demand is not known in advance. |



## Step 7. Save the June forecast

Generate 336 unique city-day predictions with nonnegative orders. The total is 21,044.79 orders. The standalone script matches the submission file. The app shows city totals, daily forecasts and historical error information.

## Limits

Actual future holiday and promotion indicators are not supplied; the main forecast sets them to zero. Actual June orders are hidden. The subscriber trend can change and a point forecast is not a confidence interval.

Evidence: notebook 04, phase4_evidence.md, city_forecast_validation.csv and orders_forecast.csv.

# 5. Retention decision

Prince Joshi | Strategy report | Phase 5 | 10 marks | Part 1 of 2

## Objective

Choose customers for vouchers within the budget to maximize expected extra profit. Do not simply send vouchers to the highest-risk customers.

## Step 1. Start with the business assumptions

Budget INR 200,000; voucher cost INR 200; assumed save rate 30%; six extra months; profit margin 25%. The maximum is 1,000 vouchers. These estimates are supplied by the business, not learned causal effects.

## Step 2. Estimate monthly spending

Order value is already after discounts. Convert spend to weekly values using the inferred calendar, then multiply by 52/12. Compare latest spend, three-month, six-month and all-history averages using later spending among customers who stayed. Select normalized avg_history in the recorded run.

| Later spending comparison | Actual-spend MAE (INR) |
| --- | --- |
| Normalized: avg_history | 1,178.36 |
| Original: avg_history | 1,334.82 |
| Normalized: avg_6m | 1,200.32 |
| Original: avg_6m | 1,321.01 |
| Normalized: avg_3m | 1,257.10 |
| Original: avg_3m | 1,340.82 |



## Step 3. Calculate each customer’s expected net value

Expected net = churn probability × estimated monthly spend × save rate × extra months × profit margin - voucher cost. Example: a 30% risk customer spending INR 4,000 gives 0.30 × 4,000 × 0.30 × 6 × 0.25 - 200 = INR 340.

## Step 4. Rank and select

Keep only positive expected values, sort highest first (customer ID breaks ties) and take at most 1,000. With equal costs and additive benefits this maximizes estimated net value under the assumptions. Risk × spend produces the same order when multipliers are fixed. Positive EV can leave budget unused.

Evidence: notebook 05, voucher_spend_comparison.csv and voucher_spend_later.csv. Spending tests measure historical errors, not guaranteed future spending.

# 5. Retention decision (continued)

Prince Joshi | Strategy report | Phase 5 | Part 2 of 2

## Step 5. Compare policies using past outcomes

For M12–M14, select without actual churn labels, then score the list using known outcomes and a common six-month spending proxy. Repeat random allocation 100 times. These results are simulations using the assumed voucher effect.

| Policy | Mean simulated net value (INR) |
| --- | --- |
| Positive EV | 352,213 |
| Risk x spend | 352,213 |
| Risk only | 272,708 |
| Spend only | 10,080 |
| No voucher | 0 |
| Random (mean of 100) | -87,459 |



## Step 6. Make the March decision

Select 1,000 customers, costing INR 200,000. Estimated customers saved: 90.5; estimated extra profit after voucher cost: INR 323,150. The outreach threshold is not used to exclude profitable voucher candidates.

## Step 7. Test weaker assumptions

Compare keeping the original list against choosing a new list when the save rate, extra months or margin changes. A lower budget or zero benefit must not force spending.

| Scenario | Fixed net (INR) | Adaptive net (INR) | New vouchers |
| --- | --- | --- | --- |
| Base | 323,150 | 323,150 | 1000 |
| Low effectiveness | 61,575 | 78,424 | 543 |
| Pessimistic | -121,527 | 1,088 | 26 |
| Optimistic | 1,447,923 | 1,447,923 | 1000 |



## Results and limitations

Export unique customer IDs only, within budget. Churn probability is not the probability that a voucher works. Run a randomized treatment/control pilot before claiming incremental profit or raising the budget.

Evidence: notebook 05, voucher_policy_comparison.csv, voucher_sensitivity.csv and voucher_list.csv.

# 6. Delivery and reproducibility

Prince Joshi | Strategy report | Phase 6 | 10 marks

## Objective

Make the outputs usable by marketing and operations and reproducible by a mentor.

## Step 1. Rebuild from raw data

Run python run_all.py from the repository root. It executes all five notebooks in order, exports reusable cleaning and segmentation scripts, prepares the delivery tables, verifies the outputs and rebuilds the reports. Standalone scripts can run the selected methods without the experiments.

| Location | Purpose |
| --- | --- |
| data/raw and data/processed | Input files and cleaned tables |
| notebooks and src | Experiments and reusable Python code |
| models | Generated locally; excluded from GitHub |
| outputs and submissions | App data, persona sheet and required CSVs |
| reports | Business report, strategy report and supporting evidence |
| app.py | Streamlit interface |



## Step 2. Use the app

Run streamlit run app.py. The customer view shows persona, predicted risk, voucher decision and reasons. The listed model risk factors are Logistic Regression contributions, not exact explanations of the blended probability. The city view shows individual and multiple-city daily forecasts, historical errors and CSV downloads. Changing voucher assumptions recalculates the list without retraining churn models.

## Step 3. Verify outputs

The recorded full run passed 18/18 delivery checks. The three submission files have the required columns and coverage. Reusable-script predictions and voucher ranking agree with the notebook outputs. The five notebooks contain saved execution results.

## Step 4. Final checks

Install the pinned packages on a clean environment, run the pipeline and test the app on a second machine. Review the reports against generated values. The complete pipeline and Streamlit app have been tested locally with Python 3.14. Hidden April and June outcomes are not available. Use the data only with permission to share it.

Evidence: run_all.py and reports/verification.json.
