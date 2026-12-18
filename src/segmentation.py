# Generated from 02_customer_segmentation.ipynb; edit the notebook, then regenerate.
from IPython.display import display
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])

# Notebook cell 2
import os
from pathlib import Path
if Path.cwd().name == "notebooks" and Path("../data/raw").is_dir():
    os.chdir("..")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Notebook cell 3
from pathlib import Path

# Edit the folder if your Kaggle input has a different name.
path = Path('/kaggle/input/datasets/princeencodedots/freshbox-cleaned')


# Notebook cell 4
if not path.exists():
    path = Path('data/processed')
cs = pd.read_csv(path / 'customers_clean.csv')
ma = pd.read_csv(path / 'monthly_activity_clean.csv')
lt = pd.read_csv(path / 'labels_train_clean.csv')


# Notebook cell 5
tf = pd.read_csv(path / 'test_features_clean.csv')
print(cs.shape, ma.shape, lt.shape, tf.shape)

# Notebook cell 6
ma.head()

# Notebook cell 7
ma.describe().T

# Notebook cell 8
print("Registered customers:", cs["customer_id"].nunique())
print("Customers with activity:", ma["customer_id"].nunique())

# Notebook cell 9
print(ma.isna().sum())

# Notebook cell 10
assert cs.customer_id.is_unique
assert tf.customer_id.is_unique
assert not ma.duplicated(["customer_id", "month"]).any()
assert not lt.duplicated(["customer_id", "snapshot_month"]).any()

# Notebook cell 11
assert ma.customer_id.isin(cs.customer_id).all()
assert tf.customer_id.isin(cs.customer_id).all()
assert tf.month.eq(15).all()

# Notebook cell 12
ma["month"].value_counts().sort_index().plot.bar(
    title="Monthly activity records"
)
plt.show()

# Notebook cell 14
example_id = ma["customer_id"].min()
example = ma[ma["customer_id"] == example_id]

# Notebook cell 15
example[["month", "orders", "order_value_inr"]]

# Notebook cell 16
example["orders"].mean()

# Notebook cell 17
ma.groupby("customer_id")["orders"].mean().head()

# Notebook cell 19
# One reusable function: same calculations for every time window.
def customer_features(data):
    result = data.groupby('customer_id').agg(
        months_observed=('month', 'count'),
        avg_orders=('orders', 'mean'),
        avg_spend=('order_value_inr', 'mean'),
        total_spend=('order_value_inr', 'sum'),
        total_discount=('discount_used_inr', 'sum'),
        avg_skipped=('skipped_weeks', 'mean'),
        avg_sessions=('app_sessions', 'mean'),
        avg_tickets=('support_tickets', 'mean'),
        avg_rating=('avg_rating', 'mean'),
        avg_delays=('delivery_delays', 'mean'),
        avg_pay_fails=('payment_failures', 'mean')
    )
    # Order value is AFTER discounts, according to the data dictionary.
    result['gross_spend'] = result.total_spend + result.total_discount
    result['discount_share'] = result.total_discount / result.gross_spend
    return result.reset_index()



# Notebook cell 20
cust = customer_features(ma)
cust.head()

# Notebook cell 21
# Check that every monthly row is accounted for.
assert cust.customer_id.is_unique
assert cust.months_observed.sum() == len(ma)
assert cust.discount_share.dropna().between(0, 1).all()
print('Customers:', len(cust))


# Notebook cell 22
print('Zero gross spending:', cust.gross_spend.eq(0).sum())
print(cust.isna().sum())

# Notebook cell 24
features = ["avg_orders", "avg_spend", "discount_share",
            "avg_skipped", "avg_sessions", "avg_tickets"]

# Notebook cell 25
cust[features].hist(figsize=(11, 6), bins=25)
plt.tight_layout()
plt.show()

# Notebook cell 26
cust[features].describe().T

# Notebook cell 27
cust[features].skew()

# Notebook cell 28
# Do orders, spending and skipping describe overlapping behaviour?
sns.heatmap(cust[features].corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.show()
sns.boxplot(x=cust.avg_spend)
plt.show()

# Notebook cell 31
activity = pd.concat([ma, tf], ignore_index=True)

# Select only the months available at the snapshot date.


# Notebook cell 32
recent = activity[activity["month"].between(6, 8)]
customer_summary = customer_features(recent)
active = lt.loc[lt["snapshot_month"] == 8, ["customer_id"]]
train = active.merge(customer_summary, on="customer_id", how="left", validate="one_to_one")

# Notebook cell 33
recent = activity[activity["month"].between(10, 12)]
customer_summary = customer_features(recent)
active = lt.loc[lt["snapshot_month"] == 12, ["customer_id"]]
val = active.merge(customer_summary, on="customer_id", how="left", validate="one_to_one")

# Notebook cell 34
recent = activity[activity["month"].between(12, 14)]
customer_summary = customer_features(recent)
active = lt.loc[lt["snapshot_month"] == 14, ["customer_id"]]
hold = active.merge(customer_summary, on="customer_id", how="left", validate="one_to_one")

# Notebook cell 35
recent = activity[activity["month"].between(13, 15)]
customer_summary = customer_features(recent)
active = tf[["customer_id"]]
march = active.merge(customer_summary, on="customer_id", how="left", validate="one_to_one")

# Notebook cell 36
print("Train:", len(train))
print("Validation:", len(val))
print("Hold:", len(hold))
print("March:", len(march))

# Notebook cell 37
assert train["months_observed"].between(1, 3).all()
assert val["months_observed"].between(1, 3).all()
assert hold["months_observed"].between(1, 3).all()
assert march["months_observed"].between(1, 3).all()

# Notebook cell 39
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture


# Notebook cell 40
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

# Keep original values unchanged.


# Notebook cell 41
def inputs(data, cols):
    X = data[cols].copy()
    X['discount_share'] = X.discount_share.fillna(0)
    return X



# Notebook cell 42
reduced = ["avg_spend", "discount_share", "avg_skipped",
           "avg_sessions", "avg_tickets"]

sets = {"Full": features, "Reduced": reduced}

# Notebook cell 43
prep = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)

# Notebook cell 44
X_train = prep.fit_transform(inputs(train, features))
X_val = prep.transform(inputs(val, features))

# Notebook cell 45
pd.DataFrame(X_train, columns=features).head()

# Notebook cell 47
rows = []

for k in range(2, 9):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_train)
    labels = model.predict(X_val)
    score = silhouette_score(X_val, labels, sample_size=2000, random_state=42)
    rows.append([k, model.inertia_, score, davies_bouldin_score(X_val, labels)])

# Notebook cell 48
sweep = pd.DataFrame(rows, columns=["K", "inertia", "silhouette", "DBI"])
sweep.round(4)

# Notebook cell 49
sweep.plot(x="K", y="inertia", marker="o", title="Elbow Method")
plt.show()

# Notebook cell 52
results = []
models = {}


# Notebook cell 53
for set_name, cols in sets.items():
    scaler = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    A = scaler.fit_transform(inputs(train, cols))
    B = scaler.transform(inputs(val, cols))
    for k in range(2, 9):
        candidates = {
            'KMeans': KMeans(n_clusters=k, n_init=10, random_state=42),
            'GMM': GaussianMixture(n_components=k, n_init=2, random_state=42)
        }
        for name, model in candidates.items():
            model.fit(A)
            labels = model.predict(B)
            sizes = pd.Series(labels).value_counts(normalize=True)
            if len(sizes) != k:
                continue
            score = silhouette_score(X_val, labels, sample_size=2000, random_state=42)
            dbi = davies_bouldin_score(X_val, labels)
            results.append([set_name, name, k, score, dbi, sizes.min(),
                            getattr(model, 'converged_', True)])
            models[(set_name, name, k)] = (scaler, model)



# Notebook cell 54
experiments = pd.DataFrame(results, columns=[
    "features", "model", "K", "silhouette",
    "DBI", "min_share", "converged"
])

# Notebook cell 55
experiments.sort_values("silhouette", ascending=False).round(4)

# Notebook cell 57
scaler, model = models[("Full", "KMeans", 3)]
labels = model.predict(scaler.transform(inputs(val, features)))

# Notebook cell 58
profile = val.assign(cluster=labels).groupby("cluster")[features].mean()
profile.round(2)

# Notebook cell 59
pd.Series(labels).value_counts().sort_index()

# Notebook cell 60
scaler, model = models[("Reduced", "KMeans", 5)]
labels = model.predict(scaler.transform(inputs(val, reduced)))

# Notebook cell 61
profile = val.assign(cluster=labels).groupby("cluster")[features].mean()
profile.round(2)

# Notebook cell 62
pd.Series(labels).value_counts().sort_index()

# Notebook cell 65
checks = []


# Notebook cell 66
for key in [('Full', 'KMeans', 3), ('Full', 'KMeans', 5), ('Reduced', 'KMeans', 5)]:
    scaler, model = models[key]
    cols = sets[key[0]]
    original = model.predict(scaler.transform(inputs(val, cols)))
    for seed in [1, 2, 3]:
        subset = train.sample(frac=0.8, random_state=seed)
        new_scaler = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
        A = new_scaler.fit_transform(inputs(subset, cols))
        new_model = KMeans(n_clusters=key[2], random_state=seed, n_init=10).fit(A)
        predicted = new_model.predict(new_scaler.transform(inputs(val, cols)))
        checks.append([key[0], key[2], seed, adjusted_rand_score(original, predicted)])



# Notebook cell 67
stability = pd.DataFrame(checks, columns=['features', 'K', 'seed', 'ARI'])

# Notebook cell 68
stability.round(4)

# Notebook cell 69
stability.groupby(['features', 'K'])['ARI'].agg(['mean', 'min'])

# Notebook cell 71
chosen = ('Reduced', 'KMeans', 5)
cols = sets[chosen[0]]
scaler, model = models[chosen]
print('Selected:', chosen)


# Notebook cell 72
display(experiments[(experiments.features == chosen[0]) &
                    (experiments.model == chosen[1]) &
                    (experiments.K == chosen[2])].round(4))

# Notebook cell 73
# predict m14
hold['cluster'] = model.predict(scaler.transform(inputs(hold, cols)))


# Notebook cell 74
#Prepare common evaluation space
H = prep.transform(inputs(hold, features))

# Notebook cell 75
silhouette_score(H, hold.cluster, sample_size=2000, random_state=42)

# Notebook cell 76
davies_bouldin_score(H, hold.cluster)

# Notebook cell 77
early = train.copy()
early['cluster'] = model.predict(scaler.transform(inputs(train, cols)))

# Notebook cell 78
paired = early[['customer_id', 'cluster']].merge(
    hold[['customer_id', 'cluster']],
    on='customer_id',
    suffixes=('_early', '_late')
)

# Notebook cell 79
len(paired)

# Notebook cell 80
paired.head()

# Notebook cell 81
adjusted_rand_score(paired.cluster_early, paired.cluster_late)

# Notebook cell 83
Z = scaler.transform(inputs(march, cols))

# Notebook cell 84
march['cluster'] = model.predict(Z)

# Notebook cell 85
march['cluster'].value_counts().sort_index()

# Notebook cell 86
len(march)

# Notebook cell 87
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
pca.fit(scaler.transform(inputs(train, cols)))

# Notebook cell 88
#Convert March features into 2D
xy = pca.transform(Z)

# Notebook cell 89
sns.scatterplot(x=xy[:, 0], y=xy[:, 1],
                hue=march['cluster'].astype(str), s=12, alpha=0.5)
plt.title('March clusters (PCA projection)')
plt.show()

# Notebook cell 90
#Join customer details
march = march.merge(cs, on='customer_id', how='left', validate='one_to_one')

# Notebook cell 91
#Calculate cluster profiles
profile = march.groupby('cluster')[features + [
    'avg_rating', 'avg_delays', 'avg_pay_fails',
    'months_observed', 'household_size'
]].mean()

# Notebook cell 92
#Calculate cluster size
profile['customers'] = march['cluster'].value_counts()

# Notebook cell 93
#Calculate percentage share
profile['share_pct'] = 100 * profile['customers'] / len(march)

# Notebook cell 94
profile.round(2)

# Notebook cell 95
#Understand plan preferences
pd.crosstab(march['cluster'], march['plan_type'], normalize='index').round(2)

# Notebook cell 97
feb_labels = lt[lt['snapshot_month'] == 14][['customer_id', 'churned_next_month']]

# Notebook cell 98
#Join clusters with churn labels
feb = hold[['customer_id', 'cluster']].merge(
    feb_labels, on='customer_id', validate='one_to_one'
)

# Notebook cell 99
assert len(feb) == len(feb_labels)
feb.head()

# Notebook cell 100
#Calculate churn statistics
churn = feb.groupby('cluster')['churned_next_month'].agg(['size', 'sum', 'mean'])
churn

# Notebook cell 101
churn.columns = ['feb_customers', 'feb_churned', 'feb_churn_rate']
summary = profile.join(churn)
summary['feb_churn_pct'] = 100 * summary['feb_churn_rate']

# Notebook cell 102
summary.round(2)

# Notebook cell 104
assert summary['avg_skipped'].idxmax() == 0
assert summary['avg_tickets'].idxmax() == 1
assert summary['avg_sessions'].idxmax() == 2
assert summary['discount_share'].idxmax() == 3
assert summary['avg_spend'].idxmax() == 4

# Notebook cell 105
names = {0: 'Disengaged skippers',
         1: 'Service-friction customers',
         2: 'Highly engaged customers',
         3: 'Discount-focused customers',
         4: 'High-spend customers'}

# Notebook cell 106
actions = {0: 'Test flexible delivery reminders',
           1: 'Proactive support and service recovery',
           2: 'Test loyalty or referral rewards',
           3: 'Test capped targeted discounts',
           4: 'Recommend premium meal options'}

# Notebook cell 107
assert set(names) == set(summary.index) == set(actions)

# Notebook cell 108
#Assign names and actions
summary['persona'] = summary.index.map(names)
summary['marketing_action'] = summary.index.map(actions)
march['persona'] = march['cluster'].map(names)

# Notebook cell 109
#Display final persona summary
summary[['persona', 'customers', 'share_pct',
         'feb_churn_pct', 'marketing_action']].round(2)

# Notebook cell 111
out = Path('outputs/segmentation')
out.mkdir(parents=True, exist_ok=True)
assert len(march) == len(tf) and march.customer_id.is_unique
experiments.to_csv(out / 'experiment_log.csv', index=False)
stability.to_csv(out / 'stability.csv', index=False)


# Notebook cell 112
march[['customer_id', 'cluster', 'persona']].to_csv(out / 'customer_personas.csv', index=False)
summary.round(4).to_csv(out / 'persona_summary.csv')

# Notebook cell 113
# The persona sheet contains size, defining behaviour, churn and action.
sheet = summary[['persona', 'customers', 'avg_spend', 'discount_share',
                 'avg_skipped', 'avg_sessions', 'avg_tickets', 'feb_churn_pct', 'marketing_action']].copy()
sheet['discount_share'] *= 100


# Notebook cell 114
sheet.columns = ['Persona', 'March size', 'Spend/mo', 'Discount %', 'Skips/mo',
                 'Sessions/mo', 'Tickets/mo', 'Feb churn %', 'Suggested action']
text = '# FreshBox | March personas\n\n' + sheet.round(2).to_markdown(index=False)
text += '\n\nChurn: February members cancelling in March. April outcomes are hidden.\n'
(out / 'persona_sheet.md').write_text(text)

# Notebook cell 115
# Review this rationale before submitting.
rationale = ('K=3 separates groups better, but reduced K=5 identifies distinct ' 
             'support-heavy, high-spend and highly engaged groups, plus skippers ' 
             'and discount-focused customers. Resampling stability is high. ' 
             'The extra campaigns are hypotheses that need testing.')


# Notebook cell 116
report = f"""# Phase 2 strategy — draft
Selected: {chosen}. Three-month window; trained on month 8.
Reason: {rationale}
Validation comparison:
{experiments.sort_values('silhouette', ascending=False).head(8).round(4).to_markdown(index=False)}

Stability:
{stability.groupby(['features', 'K']).ARI.agg(['mean', 'min']).round(4).to_markdown()}

Temporal ARI: {adjusted_rand_score(paired.cluster_early, paired.cluster_late):.4f}

{text}
Limitations: fixed window, short customer histories, missing ratings,
no hidden April outcomes, and no causal evidence of marketing effectiveness.
Refresh personas and test actions with controlled campaigns.
"""


# Notebook cell 117
(out / 'phase2_strategy_report.md').write_text(report)
print('Saved:', sorted(p.name for p in out.iterdir()))

# Notebook cell 119
# Compare relative behaviour in each persona (not a second clustering model).
heat = summary.set_index('persona')[cols]
heat = (heat - heat.mean()) / heat.std(ddof=0).replace(0, 1)
heat = heat.rename(columns={'avg_spend': 'Spend', 'discount_share': 'Discount share',
                            'avg_skipped': 'Skips', 'avg_sessions': 'App sessions',
                            'avg_tickets': 'Tickets', 'avg_orders': 'Orders'})
plt.figure(figsize=(9, 3.5))
sns.heatmap(heat, cmap='RdBu_r', center=0, annot=True, fmt='.1f')
plt.title('Persona behaviour | Relative to the five persona means')
plt.xlabel('Feature (standardized persona mean)')
plt.ylabel('')
plt.tight_layout()
plt.show()

# Notebook cell 120
# Build a concise sheet from the actual current profiles.
import textwrap
visual = summary.sort_values('feb_churn_pct', ascending=False).copy()
colors = {0: '#C47A35', 1: '#B74E52', 2: '#278477', 3: '#8065A7', 4: '#3976A8'}
bar_colors = [colors[k] for k in visual.index]


# Notebook cell 121
traits = {
    0: '%.2f skips/mo; %.1f app sessions/mo' % (summary.loc[0, 'avg_skipped'], summary.loc[0, 'avg_sessions']),
    1: '%.2f tickets/mo; %.2f delays/mo' % (summary.loc[1, 'avg_tickets'], summary.loc[1, 'avg_delays']),
    2: '%.1f app sessions/mo; %.2f orders/mo' % (summary.loc[2, 'avg_sessions'], summary.loc[2, 'avg_orders']),
    3: '%.1f%% of gross spend discounted' % (100 * summary.loc[3, 'discount_share']),
    4: '%.1f people/household on average' % summary.loc[4, 'household_size'],
}


# Notebook cell 122
feb_baseline = 100 * feb.churned_next_month.mean()

# Notebook cell 124
# Two aligned charts: size today and observed historical churn.
fig = plt.figure(figsize=(11.7, 8.3), facecolor='white')
fig.text(.055, .955, 'FreshBox | Customer personas', fontsize=22, weight='bold', color='#17354A')
fig.text(.055, .918, f'March 2026  •  {len(march):,} customers  •  K-Means, K={model.n_clusters}  •  3-month behaviour window', fontsize=11, color='#465C6B')
ax1 = fig.add_axes([.245, .49, .30, .34])
ax2 = fig.add_axes([.65, .49, .29, .34])
ax1.barh(visual.persona, visual.share_pct, color=bar_colors, height=.62)
ax2.barh(visual.persona, visual.feb_churn_pct, color=bar_colors, height=.62)
ax1.set_title('March customer share (%)', loc='left', weight='bold', pad=12)
ax2.set_title('February cohort churn (%)', loc='left', weight='bold', pad=12)
ax1.bar_label(ax1.containers[0], fmt='%.1f%%', padding=4, fontsize=10)
ax2.bar_label(ax2.containers[0], fmt='%.1f%%', padding=4, fontsize=10,
              bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 0.6})
ax2.axvline(feb_baseline, color='#465C6B', ls='--', lw=1.2)
ax2.tick_params(axis='y', labelleft=False, left=False)
for ax, metric in [(ax1, 'share_pct'), (ax2, 'feb_churn_pct')]:
    ax.invert_yaxis()
    ax.set_xlim(0, visual[metric].max() * 1.25)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='both', length=0, labelsize=10)
fig.text(.65, .443, f'Dashed line: February cohort average {feb_baseline:.1f}%', fontsize=9, color='#465C6B')

# Notebook cell 125
# Complete the one-page marketing sheet and save both formats.
ax_table = fig.add_axes([.055, .093, .89, .30])
ax_table.axis('off')
rows = []
for k, row in visual.iterrows():
    rows.append([textwrap.fill(row.persona, 26), f'{row.customers:,.0f}',
                 f'INR {row.avg_spend:,.0f}', textwrap.fill(traits[k], 30),
                 textwrap.fill(row.marketing_action, 40)])
table = ax_table.table(cellText=rows, colLabels=['Persona', 'March size', 'Spend/mo', 'Defining behaviour', 'Suggested marketing test'],
                       colWidths=[.22, .105, .13, .255, .29], cellLoc='left', bbox=[0, 0, 1, 1])
table.auto_set_font_size(False)
table.set_fontsize(9.5)
for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor('white')
    cell.set_facecolor('#17354A' if r == 0 else ('#EAF0F3' if r % 2 else '#F5F7F8'))
    if r == 0:
        cell.set_text_props(color='white', weight='bold')
fig.text(.055, .055, 'Churn refers to February members cancelling in March; April outcomes are hidden. Actions are hypotheses to test.', fontsize=9, color='#465C6B')
fig.savefig(out / 'one_page_persona_sheet.pdf')
fig.savefig(out / 'one_page_persona_sheet.png', dpi=180)

from IPython.display import Image, display
display(Image(filename=str(out / "one_page_persona_sheet.png")))
