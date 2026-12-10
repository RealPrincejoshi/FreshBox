"""Build reports from regenerated outputs."""
from pathlib import Path
import json
import re
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from xml.sax.saxutils import escape
from html import unescape

markdown_lines = []

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT
R = OUT / 'reports'
M = json.loads((R/'metrics.json').read_text())
checks = json.loads((R/'verification.json').read_text())
personas = pd.read_csv(ROOT/'outputs/segmentation/persona_summary.csv')
policy = pd.read_csv(R/'voucher_policy_comparison.csv').groupby('strategy').proxy_net_INR.mean()
sensitivity = pd.read_csv(R/'voucher_sensitivity.csv').set_index('scenario')
forecast = pd.read_csv(OUT/'submissions/orders_forecast.csv')
forecast_notes = (R/'phase4_evidence.md').read_text()
selection_wape = re.search(r'Selection WAPE: ([\d.]+)%',forecast_notes).group(1)
later_wape = re.search(r'Later-period WAPE: ([\d.]+)%',forecast_notes).group(1)
naive_wape = re.search(r'Seasonal-naive later-period WAPE: ([\d.]+)%',forecast_notes).group(1)
model = re.search(r'Selected model: (.+)',forecast_notes).group(1)
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyX',fontName='Helvetica',fontSize=10.5,leading=15,spaceAfter=9,textColor=colors.HexColor('#263645')))
styles.add(ParagraphStyle(name='HeadX',fontName='Helvetica-Bold',fontSize=18,leading=22,spaceAfter=13,textColor=colors.HexColor('#184c4c')))
styles.add(ParagraphStyle(name='SubX',fontName='Helvetica-Bold',fontSize=12,leading=15,spaceBefore=9,spaceAfter=5,textColor=colors.HexColor('#184c4c')))
styles.add(ParagraphStyle(name='SmallX',fontName='Helvetica',fontSize=8.5,leading=12,spaceAfter=7,textColor=colors.HexColor('#53616d')))

def p(t,style='BodyX'):
    return Paragraph(escape(str(t)),styles[style])

def table(rows,widths):
    cells=[[p(x,'SmallX') for x in row] for row in rows]
    t=Table(cells,colWidths=widths,hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#d9ece9')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f3f6f6')]),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#8aa9a5')),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    return t

def money(v): return f'INR {v:,.0f}'
def footer(canvas,doc):
    canvas.setFont('Helvetica',8)
    canvas.setFillColor(colors.HexColor('#53616d'))
    canvas.drawString(45,27,'FreshBox | Prince Joshi')
    canvas.drawRightString(A4[0]-45,27,str(doc.page))

def save(name,story):
    lines = []
    for item in story:
        if isinstance(item, Paragraph):
            prefix = '# ' if item.style.name == 'HeadX' else '## ' if item.style.name == 'SubX' else ''
            lines.append(prefix + unescape(item.getPlainText()))
        elif isinstance(item, Table):
            for i, row in enumerate(item._cellvalues):
                values = [unescape(cell[0].getPlainText() if isinstance(cell, (tuple, list)) else cell.getPlainText()) for cell in row]
                lines.append('| ' + ' | '.join(values) + ' |')
                if i == 0: lines.append('| ' + ' | '.join(['---'] * len(values)) + ' |')
            lines.append('')
    # Editable text accompanies the PDF. Regenerate both using this script.
    (R / name.replace('.pdf', '.md')).write_text('\n\n'.join(lines).replace(' |\n\n| ', ' |\n| ') + '\n', encoding='utf-8')
    SimpleDocTemplate(str(R/name),pagesize=A4,rightMargin=45,leftMargin=45,topMargin=43,bottomMargin=45,title=name.replace('_',' '),author='Prince Joshi').build(story,onFirstPage=footer,onLaterPages=footer)

business=[p('FreshBox | Business report','HeadX'),p('Prepared by Prince Joshi','SmallX'),p('Keeping customers and planning orders','SubX'),p('Results from the project data. The voucher figures are estimates, not money already earned.','SmallX'),p(f'About {M["historical_churn"]:.1%} of labelled customer-months ended in cancellation the next month. In March, {len(pd.read_csv(OUT/"submissions/churn_test.csv")):,} customers were active. The model flags {M["at_risk_count"]:,} customers with at least a 15% chance of cancelling.'),p('What marketing can do','SubX'),table([['Customer group','March size','Past churn','Suggested action']]+[[r.persona,str(r.customers),f'{r.feb_churn_pct:.2f}%',r.marketing_action] for r in personas.itertuples()],[133,68,67,237]),Spacer(1,8),p('Start with customers who have service problems. For active subscribers who often skip deliveries, test reminders about flexible delivery options. Use offers where they are likely to be worth the cost. Past churn means February customers who cancelled in March. April outcomes are not available.'),p('Voucher plan','SubX'),p(f'Send {M["voucher_count"]:,} vouchers costing {money(M["voucher_cost"])}. If vouchers save 30% of customers who would cancel, and those customers stay six more months at a 25% profit margin, the estimated result is {M["expected_saves"]:.1f} customers kept and {money(M["expected_net"])} extra profit after voucher costs.'),p('Choose customers by expected profit, not just cancellation risk. Do not spend money on a voucher if the estimated benefit is below its cost.'),PageBreak(),p('Planning daily orders','HeadX'),p(f'Plan for about {M["forecast_total"]:,.0f} orders across 12 cities from 1 to 28 June 2026. Use the daily forecast for each city when buying ingredients and arranging delivery staff.'),table([['City','Predicted orders, June 1–28']]+[[c,f'{v:,.0f}'] for c,v in forecast.groupby('city').predicted_orders.sum().sort_values(ascending=False).items()],[260,245]),Spacer(1,10),p('What could go wrong?','SubX'),p(f'In the later historical test, total absolute forecast error was {later_wape}% of actual orders. Unplanned promotions, holidays and changes in subscriber numbers may lead to larger errors. Keep some extra stock and update staffing when actual orders arrive.'),p(f'If the save rate, profit margin and extra months are all lower than expected, the original voucher list could lose {money(abs(sensitivity.loc["Pessimistic","fixed_net"]))}. Under those assumptions, a new list would contain only {int(sensitivity.loc["Pessimistic","adaptive_vouchers"])} customers. Test a small campaign against a randomly selected group who receive no voucher.'),p('The source tables disagree on some order totals. April churn and actual June orders are hidden. Measure actual results before increasing the voucher budget.')]
save('business_report_management.pdf',business)
# Strategy: each phase has one or two pages, with the steps and evidence together.
# Experiment values cited from notebook outputs describe the supplied dataset/run.
story = []
def page(title, subtitle):
    if story:
        story.append(PageBreak())
    story.extend([p(title,'HeadX'),p('Prince Joshi | Strategy report | '+subtitle,'SmallX')])
def section(title, body):
    story.extend([p(title,'SubX'),p(body)])
def grid(rows, widths):
    story.append(table(rows,widths))
def note(body):
    story.append(p(body,'SmallX'))

page('1. Data audit and cleaning','Phase 1 | 15 marks | Part 1 of 2')
section('Objective','Make the supplied data reliable before training any model. Understand what each row means before changing values.')
section('Step 1. Check the five source files','Read each file, inspect its shape, columns, missing values, duplicates and ranges. Customer IDs join customer records; customer ID and month join activity and labels. Daily orders use city and date.')
raw_names=['customers','monthly_activity','labels_train','test_features','daily_city_orders']
rows=[['File','Raw rows','Clean rows','One row means']]
for n,unit in zip(raw_names,['Customer','Customer-month','Labelled snapshot','March customer','City-day']):
    rows.append([n, f'{len(pd.read_csv(ROOT/"data/raw"/(n+".csv"))):,}', f'{len(pd.read_csv(ROOT/"data/processed"/(n+"_clean.csv"))):,}',unit])
grid(rows,[170,80,80,175])
section('Step 2. Investigate customer and activity problems','Check the distribution before cleaning. Keep missing values where the true value is unknown. Do not delete a valid customer just because one field is wrong.')
grid([['Finding','Decision and reason'],['69 household sizes equal 99','Treat as missing; keep a flag. Other observed sizes are 1–6.'],['19 city labels for 12 cities','Strip spaces, fix case and map known synonyms.'],['420 repeated activity rows','Remove exact duplicates so activity is counted once.'],['Ratings reach 10 from M8','Divide later ratings by two; the scale and averages support the change. Keep blanks as missing.'],['Kochi bills in M9–M11','Divide affected amounts and discounts by 100; the pattern suggests paise rather than rupees.']],[170,335])
note('Evidence: notebook 01, saved investigations and reports/issues_log_master.csv. Source error causes are inferred, not confirmed by operations.')
page('1. Data audit and cleaning (continued)','Phase 1 | Part 2 of 2')
section('Step 3. Check service and time fields','Negative delays and delays greater than orders are unreliable; retain missingness flags instead of inventing counts. Remove last_login_date because many historical rows contain future dates. This prevents the model from using information unavailable at the snapshot date.')
section('Step 4. Check the daily calendar','Remove 12 exact duplicate city-day rows, restore eight missing Lucknow dates, and flag two Chennai zero-order days. Keep unknown daily values missing at this stage. Date parsing is preparation, not a source-data defect.')
section('Step 5. Check joins and prepare the test data','Use the same cleaning rules on March inputs. Check customer IDs, key uniqueness, valid labels and matching columns. The 9,798 activity rows without labels are consistent with activity during a month versus eligibility at month end; exact cancellation dates are unknown. Of 166 comparable city-month totals, 165 differ between the order sources. Leave that issue open and keep the forecasting source separate.')
section('Step 6. Find business patterns using clean data',f'Historical next-month churn is {M["historical_churn"]:.2%}. Lower ratings and low app use are associated with greater churn. The order averages show a recurring higher-volume pattern in M3, M6, M9, M12 and M15. This motivates weekly rates, but does not prove the billing calendar. 619 March customers have no observed earlier activity.')
grid([['Business observation','How it helps later'],['Low ratings and engagement','Candidate churn predictors; investigate service issues.'],['Recurring monthly order pattern','Compare rates on a common time scale.'],['Weekday demand changes','Use calendar features for forecasting.'],['Customers without history','Allow shorter histories and missing prior-month features.']],[200,305])
section('Results and limitations','Five clean files and 18 audit entries are generated. The cleaning script reproduces the notebook outputs. The remaining source mismatch and uncertain anomaly causes are recorded. EDA uses all labelled months and is descriptive, not an untouched model test.')
note('Evidence: notebook 01, issues_log_master.csv and data/processed/.')

page('2. Customer segmentation','Phase 2 | 10 marks')
section('Objective','Find a few customer groups that marketing can understand and act on. The goal is not to predict individual cancellations.')
section('Step 1. Build customer behaviour','Use up to three calendar months per snapshot. Group activity by customer and calculate average spend, discount share, skipped weeks, app sessions and support tickets. Compare six features (including average orders) with five. Fit the imputer and StandardScaler on M8 so rupee values do not dominate distance.')
section('Step 2. Compare models','Train on M8 (M6–M8), compare on M12, check M14 and apply to M15. Test K-Means and Gaussian Mixture Models with K=2–8 for both feature sets (28 configurations). Silhouette is higher for better separation; DBI is lower for better compactness relative to separation.')
experiments=pd.read_csv(ROOT/'outputs/segmentation/experiment_log.csv')
rows=[['Model / feature set','K','M12 silhouette','DBI']]
for feat,k in [('Full',3),('Reduced',3),('Full',5),('Reduced',5)]:
    x=experiments[(experiments.features==feat)&(experiments.model=='KMeans')&(experiments.K==k)].iloc[0]
    rows.append([f'K-Means / {feat}',k,f'{x.silhouette:.4f}',f'{x.DBI:.4f}'])
grid(rows,[190,45,145,125])
section('Step 3. Select and check five groups','K=3 separates better, but five groups distinguish support-heavy, high-spend, engaged, discount-focused and skipping customers. Reduced K=5 has resampling ARI 0.9743, M14 silhouette 0.2675 and temporal ARI 0.2901. The model is stable under resampling but membership changes over time. The three-month window is a practical choice, not a proven optimum.')
grid([['Persona','March size','Feb. churn','Marketing action']]+[[x.persona,x.customers,f'{x.feb_churn_pct:.2f}%',x.marketing_action] for x in personas.itertuples()],[135,65,75,230])
note('March sizes cover all 8,875 current customers. February churn means February members cancelling in March, not March members cancelling in April. April labels are hidden. Evidence: notebook 02, experiment_log.csv, stability.csv and persona sheet.')

page('3. Churn prediction','Phase 3 | 20 marks | Part 1 of 2')
section('Objective','Estimate each March customer’s probability of cancelling in April. The target is 1 for cancellation in the following month and 0 otherwise. A paused subscription is not churn.')
section('Step 1. Split by time','Train on M3–M11 and compare on M12–M14. Refit the chosen model on M3–M14 before predicting M15. Keep IDs and target labels out of predictors. A random split would mix earlier and later snapshots. Around 8% of labelled rows are churners, so accuracy alone is misleading.')
section('Step 2. Create features','Divide monthly counts by the inferred number of weeks. Sort by customer and month. Use shift for the previous observation, rolling averages for recent behaviour and expanding averages for all observed history. Forward-fill only past ratings. Add tenure and profile information. The final model uses 63 features.')
grid([['Feature experiment (Logistic Regression)','Validation ROC-AUC'],['Dummy prior','0.5000'],['Current-month activity','0.7845'],['Weekly normalization','0.7861'],['Recent history','0.8056'],['Lifetime averages and changes','0.8211'],['Full customer profile','0.8219']],[350,155])
section('Step 3. Check assumptions','Profile fields may have changed since signup. A comparison using only signup-immutable fields scored 0.8213 versus 0.8219 for the full profile. Both delay-missing treatments gave ROC-AUC 0.8219; retain the missingness flag. Unknown delays are not confirmed zero delays.')
section('Evaluation metrics','ROC-AUC measures ranking across thresholds; average precision focuses on ranking the positive class. Brier score and log loss measure probability error because the voucher decision uses probabilities directly.')
note('Evidence: notebook 03, feature experiments and missing-delay checks (cells 67–98). Values are from the recorded local execution.')
page('3. Churn prediction (continued)','Phase 3 | Part 2 of 2')
section('Step 4. Compare models and choose the blend','Train Logistic Regression, Random Forest, LightGBM and XGBoost on the same split. Also compare blend weights. Equal weights are simple and competitive; other weights give slightly higher scores, so do not claim the blend is best on every metric.')
grid([['Model','ROC-AUC','Avg. precision','Brier'],['Logistic Regression','0.8219','0.3454','0.0669'],['Random Forest','0.8158','0.3330','0.0685'],['LightGBM','0.8255','0.3496','0.0666'],['XGBoost','0.8264','0.3508','0.0666'],['Equal blend',f'{M["roc_auc"]:.4f}',f'{M["pr_auc"]:.4f}',f'{M["brier"]:.4f}']],[200,100,105,100])
section('Step 5. Set the outreach rule',f'Flag risk at 15% or more. On validation, precision is {M["threshold_15_precision"]:.1%} and recall {M["threshold_15_recall"]:.1%}. F1 at 15% is {M["threshold_15_f1"]:.4f}; 20% has slightly higher F1 ({M["threshold_20_f1"]:.4f}). Keep 15% to find more churners for outreach, not as a compulsory voucher rule.')
section('Step 6. Check mistakes and probabilities','Compare predicted and actual churn across ten risk groups. At 15%, 1,041 churners are missed and 3,284 non-churners are flagged. Customers with no prior history have ROC-AUC 0.7411 versus 0.8294 for returning customers. Low ratings, skipping and declining engagement are useful signals, not proven causes.')
section('Step 7. Train and save the result',f'Refit on all labelled months and average the two model probabilities. Export all 8,875 IDs to churn_test.csv; {M["at_risk_count"]:,} are flagged. Validation log loss is {M["log_loss"]:.4f}. The script reproduces the final probabilities.')
note('Evidence: notebook 03, model comparison, calibration, fold and error tables; metrics.json and churn_test.csv. Validation informed model choice; April outcomes are hidden.')

page('4. Daily order forecasting','Phase 4 | 10 marks | Part 1 of 2')
section('Objective','Forecast orders for each of 12 cities for 1–28 June 2026 so operations can plan ingredients and staff.')
section('Step 1. Prepare time series','Use the daily city orders source through 31 May. Handle missing and flagged days within each training period, not using future observations. Compare forecasts with actual demand on four historical 28-day folds.')
section('Step 2. Separate subscriber trend and order rate','Predict future active subscribers with a linear trend. Predict orders per subscriber using city, weekday, calendar features and historical lags. Multiply the two predictions. Lags of at least 28 days are available for every day in the forecast horizon, avoiding recursive insertion of predicted orders.')
grid([['Subscriber method','Selection WAPE (%)'],['30-day trend','0.5575'],['Last known count','1.0524'],['60-day trend','1.1713'],['90-day trend','1.4548']],[300,205])
section('Step 3. Compare order models','Use the first three folds for selection and the fourth as a later-period check. WAPE = total absolute error divided by total actual orders, multiplied by 100. MAE gives error in orders, while RMSE penalizes large errors.')
grid([['Model','Selection WAPE (%)'],['Equal blend (Ridge, LightGBM, XGBoost)',selection_wape],['XGBoost rate','13.51'],['Ridge rate','13.53'],['LightGBM rate','13.54'],['Random Forest rate','13.70'],['Holt-Winters','14.43'],['Same-weekday average','15.86'],['Last-week seasonal naive','20.04'],['Last-day naive','34.28']],[350,155])
note('Evidence: notebook 04 and reports/phase4_evidence.md. These are historical model-selection results.')
page('4. Daily order forecasting (continued)','Phase 4 | Part 2 of 2')
section('Step 4. Check the design choices','Subscriber-scaled XGBoost had WAPE 13.51% versus 14.84% for direct-order XGBoost in the comparison. Keeping the flagged Chennai zeros gave 13.58%. These tests support the chosen approach; they do not establish the true cause of zero demand.')
section('Step 5. Check the later fold',f'The equal blend has WAPE {later_wape}% versus {naive_wape}% for the last-week baseline. Individual models are close, and XGBoost is slightly better on the later fold. Keep the equal blend selected from the first three folds. The historical folds were previously explored.')
section('Step 6. Find where the forecast goes wrong','City-level errors differ. Lucknow, Kochi and Indore have relatively high percentage errors in the recorded error analysis. Holidays and unannounced promotions are harder to forecast.')
grid([['Error group','WAPE (%)','Interpretation'],['Lucknow','19.45','Smaller demand makes percentage error larger.'],['Kochi','18.37','Review local demand fluctuations.'],['Indore','16.82','Review local demand fluctuations.'],['Normal days','12.67','Lower error in recorded comparison.'],['Public holidays','23.10','Demand changes on holidays.'],['Unannounced promotions','18.31','Extra demand is not known in advance.']],[155,90,260])
section('Step 7. Save the June forecast',f'Generate 336 unique city-day predictions with nonnegative orders. The total is {M["forecast_total"]:,.2f} orders. The standalone script matches the submission file. The app shows city totals, daily forecasts and historical error information.')
section('Limits','Actual future holiday and promotion indicators are not supplied; the main forecast sets them to zero. Actual June orders are hidden. The subscriber trend can change and a point forecast is not a confidence interval.')
note('Evidence: notebook 04, phase4_evidence.md, city_forecast_validation.csv and orders_forecast.csv.')

page('5. Retention decision','Phase 5 | 10 marks | Part 1 of 2')
section('Objective','Choose customers for vouchers within the budget to maximize expected extra profit. Do not simply send vouchers to the highest-risk customers.')
section('Step 1. Start with the business assumptions','Budget INR 200,000; voucher cost INR 200; assumed save rate 30%; six extra months; profit margin 25%. The maximum is 1,000 vouchers. These estimates are supplied by the business, not learned causal effects.')
section('Step 2. Estimate monthly spending','Order value is already after discounts. Convert spend to weekly values using the inferred calendar, then multiply by 52/12. Compare latest spend, three-month, six-month and all-history averages using later spending among customers who stayed. Select normalized avg_history in the recorded run.')
spend=pd.read_csv(R/'voucher_spend_later.csv')
rows=[['Later spending comparison','Actual-spend MAE (INR)']]
for x in spend.head(6).itertuples(): rows.append([f'{x.type}: {x.estimate}',f'{x.actual_MAE:,.2f}'])
grid(rows,[325,180])
section('Step 3. Calculate each customer’s expected net value','Expected net = churn probability × estimated monthly spend × save rate × extra months × profit margin - voucher cost. Example: a 30% risk customer spending INR 4,000 gives 0.30 × 4,000 × 0.30 × 6 × 0.25 - 200 = INR 340.')
section('Step 4. Rank and select','Keep only positive expected values, sort highest first (customer ID breaks ties) and take at most 1,000. With equal costs and additive benefits this maximizes estimated net value under the assumptions. Risk × spend produces the same order when multipliers are fixed. Positive EV can leave budget unused.')
note('Evidence: notebook 05, voucher_spend_comparison.csv and voucher_spend_later.csv. Spending tests measure historical errors, not guaranteed future spending.')
page('5. Retention decision (continued)','Phase 5 | Part 2 of 2')
section('Step 5. Compare policies using past outcomes','For M12–M14, select without actual churn labels, then score the list using known outcomes and a common six-month spending proxy. Repeat random allocation 100 times. These results are simulations using the assumed voucher effect.')
grid([['Policy','Mean simulated net value (INR)']]+[[k,f'{v:,.0f}'] for k,v in policy.sort_values(ascending=False).items()],[270,235])
section('Step 6. Make the March decision',f'Select {M["voucher_count"]:,} customers, costing {money(M["voucher_cost"])}. Estimated customers saved: {M["expected_saves"]:.1f}; estimated extra profit after voucher cost: {money(M["expected_net"])}. The outreach threshold is not used to exclude profitable voucher candidates.')
section('Step 7. Test weaker assumptions','Compare keeping the original list against choosing a new list when the save rate, extra months or margin changes. A lower budget or zero benefit must not force spending.')
grid([['Scenario','Fixed net (INR)','Adaptive net (INR)','New vouchers']]+[[k,f'{sensitivity.loc[k,"fixed_net"]:,.0f}',f'{sensitivity.loc[k,"adaptive_net"]:,.0f}',int(sensitivity.loc[k,'adaptive_vouchers'])] for k in ['Base','Low effectiveness','Pessimistic','Optimistic']],[155,125,125,100])
section('Results and limitations','Export unique customer IDs only, within budget. Churn probability is not the probability that a voucher works. Run a randomized treatment/control pilot before claiming incremental profit or raising the budget.')
note('Evidence: notebook 05, voucher_policy_comparison.csv, voucher_sensitivity.csv and voucher_list.csv.')

page('6. Delivery and reproducibility','Phase 6 | 10 marks')
section('Objective','Make the outputs usable by marketing and operations and reproducible by a mentor.')
section('Step 1. Rebuild from raw data','Run python run_all.py from the repository root. It executes all five notebooks in order, exports reusable cleaning and segmentation scripts, prepares the delivery tables, verifies the outputs and rebuilds the reports. Standalone scripts can run the selected methods without the experiments.')
grid([['Location','Purpose'],['data/raw and data/processed','Input files and cleaned tables'],['notebooks and src','Experiments and reusable Python code'],['models','Generated locally; excluded from GitHub'],['outputs and submissions','App data, persona sheet and required CSVs'],['reports','Business report, strategy report and supporting evidence'],['app.py','Streamlit interface']],[200,305])
section('Step 2. Use the app','Run streamlit run app.py. The customer view shows persona, predicted risk, voucher decision and reasons. The listed model risk factors are Logistic Regression contributions, not exact explanations of the blended probability. The city view shows individual and multiple-city daily forecasts, historical errors and CSV downloads. Changing voucher assumptions recalculates the list without retraining churn models.')
section('Step 3. Verify outputs',f'The recorded full run passed {sum(checks.values())}/{len(checks)} delivery checks. The three submission files have the required columns and coverage. Reusable-script predictions and voucher ranking agree with the notebook outputs. The five notebooks contain saved execution results.')
section('Step 4. Final checks','Install the pinned packages on a clean environment, run the pipeline and test the app on a second machine. Review the reports against generated values. The complete pipeline and Streamlit app have been tested locally with Python 3.14. Hidden April and June outcomes are not available. Use the data only with permission to share it.')
note('Evidence: run_all.py and reports/verification.json.')
save('strategy_report.pdf',story)
# The separate Phase 2 evidence file is supplementary, not a second draft strategy report.
phase2 = ROOT/'outputs/segmentation/phase2_strategy_report.md'
if phase2.exists():
    text = phase2.read_text(encoding='utf-8')
    text = text.replace('# Phase 2 strategy — draft','# Phase 2 experiment notes')
    phase2.write_text(text,encoding='utf-8')
print('Reports regenerated.')
