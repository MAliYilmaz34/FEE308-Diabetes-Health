# AhmetDemir_23040102028_DiabetesHealth_FEE308_1: script version of the notebook with the same name.
# Run it in the folder that holds data.csv. Tables are printed; figures are saved in figures_L1/.
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs('figures_L1', exist_ok=True)
_count = 0

def display(table):
    print(table.to_string())

def _save(*args, **kwargs):
    global _count
    _count += 1
    plt.savefig(f'figures_L1/figure_{_count:02d}.png', dpi=150, bbox_inches='tight')
    plt.close('all')

plt.show = _save

# %%
import platform, time, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             make_scorer, precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TARGET = 'Diabetes_binary'
DATA = 'data.csv'          # relative path: keep data.csv next to this notebook

BLUE, ORANGE, GREY = '#257de0', '#f47230', '#8a8a8a'
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 11, 'axes.titleweight': 'bold', 'font.size': 9})
pd.set_option('display.max_columns', None, 'display.max_colwidth', None, 'display.width', 200)
print('Python', platform.python_version(), '| pandas', pd.__version__, '| numpy', np.__version__,
      '| scikit-learn', sklearn.__version__, '| matplotlib', matplotlib.__version__)

# %%
raw = pd.read_csv(DATA)
assert raw.shape == (253680, 23) and raw['ID'].is_unique, 'Unexpected file: use the UCI 891 data.csv'
counts = raw[TARGET].value_counts().sort_index()
print(f'Rows: {len(raw):,} | columns: {raw.shape[1]} (1 ID, 1 target, 21 features)')
print(f'Missing cells: {raw.isna().sum().sum()}')
display(pd.DataFrame({'class': ['0 = no diabetes', '1 = prediabetes or diabetes'],
                      'rows': counts.to_numpy(),
                      'share_%': (100 * counts / len(raw)).round(2).to_numpy()}))

# %%
yes_no = '0 = no, 1 = yes'
DICTIONARY = [
 ('ID', 'Row identifier', 'numeric', 'integer', 'identifier (excluded)'),
 ('Diabetes_binary', 'Reported prediabetes or diabetes', 'categorical', '0 = neither, 1 = prediabetes or diabetes', 'target'),
 ('HighBP', 'High blood pressure', 'categorical', yes_no, 'feature'),
 ('HighChol', 'High cholesterol', 'categorical', yes_no, 'feature'),
 ('CholCheck', 'Cholesterol check in the past 5 years', 'categorical', yes_no, 'feature'),
 ('BMI', 'Body mass index', 'numeric', 'kg/m², rounded', 'feature'),
 ('Smoker', 'Smoked at least 100 cigarettes in lifetime', 'categorical', yes_no, 'feature'),
 ('Stroke', 'Ever told they had a stroke', 'categorical', yes_no, 'feature'),
 ('HeartDiseaseorAttack', 'Coronary heart disease or heart attack', 'categorical', yes_no, 'feature'),
 ('PhysActivity', 'Physical activity in the past 30 days, excluding job', 'categorical', yes_no, 'feature'),
 ('Fruits', 'Eats fruit at least once a day', 'categorical', yes_no, 'feature'),
 ('Veggies', 'Eats vegetables at least once a day', 'categorical', yes_no, 'feature'),
 ('HvyAlcoholConsump', 'Heavy drinking (men > 14, women > 7 drinks a week)', 'categorical', yes_no, 'feature'),
 ('AnyHealthcare', 'Has any health care coverage', 'categorical', yes_no, 'feature'),
 ('NoDocbcCost', 'Could not see a doctor because of cost, past 12 months', 'categorical', yes_no, 'feature'),
 ('GenHlth', 'Self-rated general health', 'ordinal', '1 = excellent ... 5 = poor', 'feature'),
 ('MentHlth', 'Days of poor mental health, past 30 days', 'numeric', 'days (0-30)', 'feature'),
 ('PhysHlth', 'Days of poor physical health, past 30 days', 'numeric', 'days (0-30)', 'feature'),
 ('DiffWalk', 'Serious difficulty walking or climbing stairs', 'categorical', yes_no, 'feature'),
 ('Sex', 'Sex', 'categorical', '0 = female, 1 = male', 'feature'),
 ('Age', 'Age group', 'ordinal', '1 = 18-24, 2 = 25-29, then 5-year steps, 13 = 80+', 'feature'),
 ('Education', 'Education level', 'ordinal', '1 = none/kindergarten ... 6 = college graduate', 'feature'),
 ('Income', 'Annual household income', 'ordinal', '1 = below $10,000 ... 8 = $75,000 or more', 'feature'),
]
dictionary = pd.DataFrame(DICTIONARY, columns=['name', 'description', 'type', 'unit / categories', 'role'])
assert list(dictionary['name']) == list(raw.columns)
dictionary.insert(4, '% missing', [100 * raw[c].isna().mean() for c in raw.columns])
display(dictionary)

# %%
features = [c for c in raw.columns if c not in ('ID', TARGET)]
y = raw[TARGET].to_numpy()
# People with identical answers form one group and always stay on the same side of a split.
groups = raw.groupby(features, sort=False).ngroup().to_numpy()

outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train, test = next(outer.split(raw, y, groups))
inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(inner.split(raw.iloc[train], y[train], groups[train]))

assert not set(groups[train]) & set(groups[test])
assert all(not set(groups[train][a]) & set(groups[train][b]) for a, b in folds)
print(f'Rows whose 21 answers match another row: {raw.duplicated(features, keep=False).sum():,}')
display(pd.DataFrame([dict(part=n, rows=len(i), positives=int(y[i].sum()), positive_pct=round(100 * y[i].mean(), 2))
                      for n, i in [('Training', train), ('Test', test)]]))
eda = raw.iloc[train].drop(columns='ID')     # EDA uses the training set only

# %%
share = eda[TARGET].value_counts(normalize=True).sort_index() * 100
fig, ax = plt.subplots(figsize=(6, 1.9))
bars = ax.barh(['No diabetes', 'Prediabetes or diabetes'], share, color=[GREY, ORANGE], height=.55)
ax.bar_label(bars, fmt='%.1f%%', padding=3)
ax.set(xlabel='Share of training respondents (%)', title='Class balance', xlim=(0, 100))
ax.invert_yaxis()
plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, col, bins, unit in [(axes[0], 'BMI', np.arange(12, 100, 2), 'BMI (kg/m²)'),
                            (axes[1], 'MentHlth', np.arange(-.5, 31), 'Poor mental health (days)'),
                            (axes[2], 'PhysHlth', np.arange(-.5, 31), 'Poor physical health (days)')]:
    ax.hist(eda[col], bins=bins, weights=np.full(len(eda), 100 / len(eda)), color=BLUE, edgecolor='white', linewidth=.5)
    ax.set(xlabel=unit, ylabel='Respondents (%)', title=f'Distribution of {col}')
fig.tight_layout()
plt.show()
q1, q3 = eda['BMI'].quantile([.25, .75])
fence = q3 + 1.5 * (q3 - q1)
print(f"BMI: median {eda['BMI'].median():.0f}, max {eda['BMI'].max()}, above the IQR fence ({fence:.1f}): "
      f"{100 * (eda['BMI'] > fence).mean():.1f}%, above 60: {(eda['BMI'] > 60).sum()} rows ({100 * (eda['BMI'] > 60).mean():.2f}%)")
print(f"Zero days: MentHlth {100 * (eda['MentHlth'] == 0).mean():.1f}%, PhysHlth {100 * (eda['PhysHlth'] == 0).mean():.1f}%")

# %%
base_rate = 100 * eda[TARGET].mean()
bmi_band = pd.cut(eda['BMI'], [0, 18.4, 24, 29, 34, 39, 200], labels=['<18.5', '18.5-24', '25-29', '30-34', '35-39', '40+'])
panels = [('GenHlth (1 = excellent, 5 = poor)', eda['GenHlth']), ('Age group (1 = 18-24, 13 = 80+)', eda['Age']),
          ('BMI band (kg/m²)', bmi_band), ('Income (1 = lowest, 8 = highest)', eda['Income'])]
fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharey=True)
for ax, (label, key) in zip(axes.flat, panels):
    rate = 100 * eda.groupby(key, observed=True)[TARGET].mean()
    ax.bar(rate.index.astype(str), rate, color=BLUE, width=.75)
    ax.axhline(base_rate, color=GREY, ls='--', lw=1)
    ax.set(xlabel=label, ylabel='Positive (%)', title='Positive rate by ' + label.split(' (')[0])
axes[0, 0].annotate(f'overall {base_rate:.1f}%', (0, base_rate), xytext=(-.4, base_rate + 1), color='#555555')
fig.tight_layout()
plt.show()

# %%
binary = [c for c in features if eda[c].nunique() == 2]
gap = pd.DataFrame({c: 100 * eda.groupby(c)[TARGET].mean() for c in binary}).T
gap = gap.assign(diff=gap[1] - gap[0]).sort_values('diff')
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.hlines(gap.index, gap[0], gap[1], color='#cccccc', lw=2)
ax.scatter(gap[0], gap.index, color=GREY, s=45, zorder=3, label='answer 0')
ax.scatter(gap[1], gap.index, color=ORANGE, s=45, zorder=3, label='answer 1')
ax.set(xlabel='Positive (%)', title='Positive rate by answer to each binary question', xlim=(0, None))
ax.legend(loc='lower right')
plt.show()

# %%
corr = eda[features + [TARGET]].corr(method='spearman')
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
ax.set_yticks(range(len(corr)), corr.columns)
ax.spines[:].set_visible(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        v = corr.iat[i, j]
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6.5, color='white' if abs(v) > .6 else 'black')
fig.colorbar(im, ax=ax, shrink=.75, label='Spearman correlation (no unit)')
ax.set_title('Correlation matrix (training set)')
plt.show()
pairs = corr.loc[features, features].where(np.triu(np.ones((21, 21), bool), 1)).stack()
print('Strongest feature pairs:', pairs.sort_values(key=abs, ascending=False).head(3).round(2).to_dict())
print('Strongest with the target:', corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).head(5).round(2).to_dict())

# %%
def prepare(frame):
    """Shared step. Works row by row and learns nothing from the data, so it cannot leak."""
    X = frame[features].astype(float).copy()
    X['BMI'] = X['BMI'].clip(upper=60)                                       # cap extreme values
    X['UnhealthyDays'] = (X['MentHlth'] + X['PhysHlth']).clip(upper=30)      # combined poor-health days
    X['Obese'] = (X['BMI'] >= 30).astype(float)                              # obesity cut-off
    return X

X = prepare(raw)
X_train, y_train = X.iloc[train], y[train]
print('Features after the shared step:', X.shape[1])

# %%
SCORING = {'PR_AUC': 'average_precision', 'ROC_AUC': 'roc_auc', 'Recall': 'recall', 'F1_macro': 'f1_macro'}
PRIMARY = 'PR_AUC'

def l1_selector(C):
    """L1 logistic regression sets weak coefficients to exactly zero; only non-zero features pass."""
    lasso = LogisticRegression(l1_ratio=1, C=C, solver='saga', class_weight='balanced',
                               tol=1e-3, max_iter=500, random_state=SEED)
    return SelectFromModel(lasso, threshold=1e-5)

def pipeline(model, C=None):
    steps = [('scale', StandardScaler())]
    if C is not None:
        steps.append(('select', l1_selector(C)))
    return Pipeline(steps + [('model', clone(model))])

probe = LogisticRegression(class_weight='balanced', max_iter=1000)
path = []
for C in [0.0002, 0.0003, 0.0005, 0.001, 0.002, 0.005, 0.02]:
    cv = cross_validate(pipeline(probe, C), X_train, y_train, cv=folds, scoring='average_precision', return_estimator=True)
    path.append(dict(C=C, features=np.mean([e['select'].get_support().sum() for e in cv['estimator']]),
                     mean=cv['test_score'].mean(), sd=cv['test_score'].std(ddof=1)))
path = pd.DataFrame(path)
full = cross_validate(pipeline(probe), X_train, y_train, cv=folds, scoring='average_precision')['test_score']
original = cross_validate(pipeline(probe), X_train[features], y_train, cv=folds, scoring='average_precision')['test_score']

# One-standard-error rule: smallest subset whose PR-AUC is within one standard error of the best.
top = path.loc[path['mean'].idxmax()]
C_L1 = path.loc[path['mean'] >= top['mean'] - top['sd'] / np.sqrt(5), 'C'].min()
display(path.round(4))
print(f'Chosen C: {C_L1}')
print(f'All 23 features: {full.mean():.4f} ± {full.std(ddof=1):.4f} | original 21 only: {original.mean():.4f} ± {original.std(ddof=1):.4f}')

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.errorbar(path['features'], path['mean'], yerr=path['sd'] / np.sqrt(5), color=BLUE, marker='o', ms=6, lw=2, capsize=3)
pick = path[path['C'] == C_L1].iloc[0]
ax.scatter(pick['features'], pick['mean'], s=150, facecolor='none', edgecolor=ORANGE, lw=2, zorder=4)
ax.annotate(f"chosen: {pick['features']:.0f} features", (pick['features'], pick['mean']), xytext=(10, -62), textcoords='offset points')
ax.axhline(full.mean(), color=GREY, ls='--', lw=1, label='all 23 features')
ax.set(xlabel='Number of selected features (mean over folds)', ylabel='CV PR-AUC (± standard error)', title='L1 selection path')
ax.legend(loc='lower right')
plt.show()

fitted = [pipeline(probe, C_L1).fit(X_train.iloc[a], y_train[a])['select'] for a, _ in folds]
chosen = pipeline(probe, C_L1).fit(X_train, y_train)['select']
table = pd.DataFrame({'coefficient': chosen.estimator_.coef_[0],
                      'folds selected (of 5)': np.sum([s.get_support() for s in fitted], axis=0),
                      'selected on full training set': chosen.get_support()}, index=X.columns)
display(table.sort_values('coefficient', key=abs, ascending=False).round(3))
subset = list(X.columns[chosen.get_support()])
print(len(subset), 'selected:', ', '.join(subset))
print('Removed:', ', '.join(c for c in X.columns if c not in subset))

# %%
class BalancedKNN(ClassifierMixin, BaseEstimator):
    """k-NN has no class_weight, so it draws the same number of rows from each class (training part only)."""
    def __init__(self, n_neighbors=101, per_class=10000):
        self.n_neighbors = n_neighbors
        self.per_class = per_class

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(SEED)
        self.classes_, n = np.unique(y, return_counts=True)
        size = min(self.per_class, n.min())
        rows = np.concatenate([rng.choice(np.flatnonzero(y == c), size, replace=False) for c in self.classes_])
        self.knn_ = KNeighborsClassifier(self.n_neighbors, algorithm='brute').fit(X[rows], y[rows])
        return self

    def predict_proba(self, X):
        return self.knn_.predict_proba(np.asarray(X))

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= .5).astype(int)]

MODELS = {   # name: (kind, estimator, hyper-parameter grid)
 'Dummy': ('dummy', DummyClassifier(strategy='most_frequent'), {}),
 'Logistic regression': ('base', LogisticRegression(class_weight='balanced', max_iter=1000),
                         {'model__C': [0.0001, 0.001, 0.01, 1]}),
 'k-NN': ('base', BalancedKNN(), {'model__n_neighbors': [101, 201, 401, 801]}),
 'Random forest': ('ensemble', RandomForestClassifier(n_estimators=150, max_samples=.5, class_weight='balanced',
                                                      n_jobs=-1, random_state=SEED),
                   {'model__min_samples_leaf': [10, 25, 50, 100]}),
 'Gradient boosting': ('ensemble', HistGradientBoostingClassifier(class_weight='balanced', max_iter=200,
                                                                  early_stopping=False, random_state=SEED),
                       {'model__learning_rate': [0.03, 0.06, 0.1], 'model__max_leaf_nodes': [8, 16, 31]}),
}
SUBSETS = {'All': None, 'L1': C_L1}
SUPPORT = {'Precision': make_scorer(precision_score, zero_division=0)}     # supporting metric, not used for any choice

# %%
rows, best, tuning, fold_scores = [], {}, [], {}
for name, (kind, estimator, grid) in MODELS.items():
    for label, C in SUBSETS.items():
        search = GridSearchCV(pipeline(estimator, C), grid, scoring='average_precision', cv=folds, refit=False)
        search.fit(X_train, y_train)
        for p, m, s in zip(search.cv_results_['params'], search.cv_results_['mean_test_score'], search.cv_results_['std_test_score']):
            tuning.append(dict(model=name, subset=label, params=str({k[7:]: v for k, v in p.items()}), PR_AUC=m, sd=s))
        final = pipeline(estimator, C).set_params(**search.best_params_)
        cv = cross_validate(final, X_train, y_train, cv=folds, scoring={**SCORING, **SUPPORT}, return_train_score=True)
        best[name, label] = final
        fold_scores[name, label] = cv['test_PR_AUC']
        row = dict(model=name, kind=kind, subset=label, n_features=X.shape[1] if C is None else len(subset),
                   params=str({k[7:]: v for k, v in search.best_params_.items()}))
        for m in [*SCORING, *SUPPORT]:
            row[m], row[m + '_sd'] = cv['test_' + m].mean(), cv['test_' + m].std(ddof=1)
        row['train_PR_AUC'] = cv['train_PR_AUC'].mean()
        row['gap'] = row['train_PR_AUC'] - row['PR_AUC']
        row['fit_s'] = cv['fit_time'].mean()
        rows.append(row)
cv_table = pd.DataFrame(rows)
tuning = pd.DataFrame(tuning)
with pd.option_context('display.max_rows', None):
    display(tuning.round(4))

# %%
show = cv_table[['model', 'kind', 'subset', 'n_features', 'params']].copy()
for m in SCORING:
    show[m] = [f'{a:.3f} ± {b:.3f}' for a, b in zip(cv_table[m], cv_table[m + '_sd'])]
display(show)

fig, ax = plt.subplots(figsize=(8, 3.6))
names = list(MODELS)
for k, (label, colour) in enumerate([('All', BLUE), ('L1', ORANGE)]):
    part = cv_table[cv_table['subset'] == label]
    ax.errorbar(part['PR_AUC'], np.arange(5) + (k - .5) * .25, xerr=part['PR_AUC_sd'], fmt='o', ms=7, capsize=3,
                color=colour, label=f"{label} ({part['n_features'].iloc[0]} features)")
ax.set_yticks(range(5), names)
ax.invert_yaxis()
ax.set(xlabel='CV PR-AUC (mean ± sd over 5 folds)', title='Cross-validated comparison')
ax.grid(axis='x', color='#e5e5e5')
ax.legend(loc='lower left')
plt.show()

winner = cv_table.loc[cv_table['PR_AUC'].idxmax()]
WIN = (winner['model'], winner['subset'])
print('Winner by CV PR-AUC:', WIN, round(winner['PR_AUC'], 4))
for name in names[1:]:
    d = fold_scores[name, 'All'] - fold_scores[name, 'L1']
    print(f'{name}: All minus L1 = {d.mean():+.4f} (per fold: {np.round(d, 4).tolist()})')

# %%
a, b = folds[0]
probe_fit = best[WIN].fit(X_train.iloc[a], y_train[a])
imp = permutation_importance(probe_fit, X_train.iloc[b], y_train[b], scoring='average_precision', n_repeats=5, random_state=SEED)
imp = pd.DataFrame({'mean': imp.importances_mean, 'sd': imp.importances_std}, index=X.columns).sort_values('mean').tail(12)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.barh(imp.index, imp['mean'], xerr=imp['sd'], color=BLUE, height=.65, error_kw=dict(ecolor='#555555', capsize=2))
ax.set(xlabel='Drop in PR-AUC when the feature is shuffled', title=f'Permutation importance: {WIN[0]} ({WIN[1]})')
plt.show()
display(imp[::-1].round(4))

# %%
oof = cross_val_predict(best[WIN], X_train, y_train, cv=folds, method='predict_proba')[:, 1]   # training data only
cuts = np.round(np.arange(.10, .91, .05), 2)
curve = pd.DataFrame([dict(threshold=c, recall=recall_score(y_train, oof >= c),
                           precision=precision_score(y_train, oof >= c, zero_division=0),
                           F1_macro=f1_score(y_train, oof >= c, average='macro'),
                           flagged_pct=100 * (oof >= c).mean()) for c in cuts])
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.plot(curve['threshold'], curve['recall'], color=BLUE, marker='o', ms=5, lw=2, label='Recall')
ax.plot(curve['threshold'], curve['precision'], color=ORANGE, marker='s', ms=5, lw=2, label='Precision')
ax.axvline(.5, color=GREY, ls='--', lw=1, label='Threshold used (0.5)')
ax.set(xlabel='Decision threshold', ylabel='Score', ylim=(0, 1), title=f'Effect of the threshold: {WIN[0]} ({WIN[1]}), out-of-fold training predictions')
ax.legend(loc='center left')
plt.show()
display(curve[curve['threshold'].isin([.3, .4, .5, .6, .7])].round(3))

# The rule planned in our proposal: highest precision while recall stays at 0.70 or above.
pr, rc, th = precision_recall_curve(y_train, oof)
old = np.flatnonzero(rc[:-1] >= .70)[-1]
print(f'Proposal rule would give threshold {th[old]:.3f}: recall {rc[old]:.3f}, precision {pr[old]:.3f}')

# %%
X_test, y_test = X.iloc[test], y[test]
proba, preds, test_rows = {}, {}, []
for key, est in best.items():
    est.fit(X_train, y_train)
    p, pred = est.predict_proba(X_test)[:, 1], est.predict(X_test)
    proba[key], preds[key] = p, pred
    test_rows.append(dict(model=key[0], subset=key[1], test_PR_AUC=average_precision_score(y_test, p),
                          test_ROC_AUC=roc_auc_score(y_test, p), test_Recall=recall_score(y_test, pred),
                          test_F1_macro=f1_score(y_test, pred, average='macro'),
                          test_Precision=precision_score(y_test, pred, zero_division=0)))
test_table = pd.DataFrame(test_rows)
display(test_table.round(3))

rng = np.random.default_rng(SEED)
boot = []
for _ in range(500):
    i = rng.integers(0, len(y_test), len(y_test))
    boot.append(average_precision_score(y_test[i], proba[WIN][i]))
print(f'{WIN}: test PR-AUC 95% bootstrap interval {np.percentile(boot, 2.5):.3f} to {np.percentile(boot, 97.5):.3f}')

# %%
win_pred = preds[WIN]
tn, fp, fn, tp = confusion_matrix(y_test, win_pred).ravel()
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
for key, colour in [(WIN, BLUE), (('Logistic regression', 'L1'), ORANGE)]:
    pr, rc, _ = precision_recall_curve(y_test, proba[key])
    ax.plot(rc[:-1], pr[:-1], color=colour, lw=2, label=f'{key[0]} ({key[1]})')
ax.axhline(y_test.mean(), color=GREY, ls='--', lw=1, label='Dummy')
ax.set(xlabel='Recall', ylabel='Precision', title='Precision-recall curve (test set)', xlim=(0, 1), ylim=(0, 1))
ax.legend()
ax = axes[1]
m = np.array([[tn, fp], [fn, tp]])
ax.imshow(m / m.sum(axis=1, keepdims=True), cmap='Blues', vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        s = m[i, j] / m[i].sum()
        ax.text(j, i, f'{m[i, j]:,}\n{100 * s:.1f}%', ha='center', va='center', color='white' if s > .5 else 'black')
ax.set_xticks([0, 1], ['Predicted 0', 'Predicted 1'])
ax.set_yticks([0, 1], ['Actual 0', 'Actual 1'])
ax.set_title(f'Confusion matrix: {WIN[0]} ({WIN[1]})')
fig.tight_layout()
plt.show()

kinds = np.select([(y_test == 1) & (win_pred == 1), (y_test == 1) & (win_pred == 0), (y_test == 0) & (win_pred == 1)],
                  ['Found positives (TP)', 'Missed positives (FN)', 'False alarms (FP)'], 'Correct negatives (TN)')
cols = ['GenHlth', 'HighBP', 'HighChol', 'BMI', 'Age', 'DiffWalk', 'Income']
display(X_test[cols].groupby(kinds).mean().round(2).assign(rows=pd.Series(kinds).value_counts()))

# %%
fig, axes = plt.subplots(1, 5, figsize=(14, 3.1))
for ax, name in zip(axes, MODELS):
    m = confusion_matrix(y_test, preds[name, 'L1'])
    share = m / m.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{m[i, j]:,}\n{100 * share[i, j]:.1f}%', ha='center', va='center', fontsize=8.5,
                    color='white' if share[i, j] > .5 else 'black')
    ax.set_xticks([0, 1], ['Pred. 0', 'Pred. 1'])
    ax.set_yticks([0, 1], ['Actual 0', 'Actual 1'] if name == 'Dummy' else ['', ''])
    ax.set_title(name)
fig.suptitle('Confusion matrices on the test set, L1 features', fontweight='bold')
fig.tight_layout()
plt.show()

# %%
age_band = pd.cut(X_test['Age'], [0, 5, 9, 13], labels=['18-44', '45-64', '65+'])
income_band = pd.cut(X_test['Income'], [0, 4, 6, 8], labels=['< $25k', '$25k-50k', '>= $50k'])
sex = X_test['Sex'].map({0: 'Female', 1: 'Male'})
rows = []
for field, key in [('Sex', sex), ('Age', age_band), ('Income', income_band)]:
    for value in (['Female', 'Male'] if field == 'Sex' else key.cat.categories):
        k = (key == value).to_numpy()
        rows.append(dict(attribute=field, group=value, n=k.sum(), positives=y_test[k].sum(),
                         recall=recall_score(y_test[k], win_pred[k]), precision=precision_score(y_test[k], win_pred[k]),
                         false_alarm_rate=win_pred[k][y_test[k] == 0].mean()))
fair = pd.DataFrame(rows)
display(fair.round(3))
fig, ax = plt.subplots(figsize=(7, 3.2))
bars = ax.barh(fair['attribute'] + ': ' + fair['group'].astype(str), fair['recall'], color=BLUE, height=.65)
ax.bar_label(bars, fmt='%.2f', padding=-26, color='white')
ax.axvline(recall_score(y_test, win_pred), color=GREY, ls='--', lw=1)
ax.invert_yaxis()
ax.set(xlabel='Recall (dashed line: all test respondents)', title=f'Recall by group: {WIN[0]} ({WIN[1]})', xlim=(0, 1.08))
plt.show()

# %%
merged = cv_table.merge(test_table, on=['model', 'subset'])
final = merged[['model', 'subset', 'n_features']].copy()
for m in SCORING:
    top = merged[m].max()
    final[m + ' (CV)'] = [f"{a:.3f} ± {s:.3f}{' ★' if a == top else ''}" for a, s in zip(merged[m], merged[m + '_sd'])]
    final[m + ' (test)'] = merged['test_' + m].map('{:.3f}'.format)
final['Precision, supporting (CV)'] = [f'{a:.3f} ± {s:.3f}' for a, s in zip(merged['Precision'], merged['Precision_sd'])]
final['Precision, supporting (test)'] = merged['test_Precision'].map('{:.3f}'.format)
final['PR-AUC gap (train - CV)'] = merged['gap'].map('{:+.3f}'.format)
final['training time (s)'] = merged['fit_s'].map('{:.1f}'.format)
display(final)
final.to_csv('comparison_table.csv', index=False)
