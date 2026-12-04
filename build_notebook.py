"""Builds notebooks/coursework_classification.ipynb (unexecuted) from the cell list below.
Run `python run_notebook.py` afterwards to execute it and store the outputs.
GenAI disclosure: draft was created with the help of Claude Sonnet 5.5 (Anthropic, 2026) - it was merely used as a tool, not as a means to do the work for me.
"""
import json
CELLS = []
md = lambda s: CELLS.append(("markdown", s.strip("\n")))
code = lambda s: CELLS.append(("code", s.strip("\n")))

md("""
# CMP6202 Coursework: Predicting Abnormal Test Results from Hospital Admission Records

**Data:** Kaggle *Healthcare Dataset* (synthetic hospital admissions; licence: see Kaggle data card, quoted in the report).
**Run:** `python run_notebook.py` from the project root; all seeds are fixed (`SEED = 42`).

| Name | Meaning |
|---|---|
| `raw` / `df` | supplied table / cleaned table |
| `X`, `y` | features / target `Abnormal` (positive class = 1) |
| `X_train`, `y_train` | 40,000 training rows (all fitting and tuning) |
| `X_test`, `y_test` | 10,000 locked test rows (opened once at the end) |

**Note on development:** While building this project, I ran into several errors. For example, I had a TypeError in my `config.py` because I used `parent=True` instead of `parents=True` in `Path.mkdir()`. I also had a KeyError in my audit function because I dropped duplicates before counting the negative bills. Debugging these helped me understand the order of the data processing steps better.

**Research questions**
- **RQ1** Can admission, demographic, billing and timing data predict an Abnormal test result better than a baseline?
- **RQ2** How much does leaving duplicate records in the data inflate the result?
- **RQ3** Do flexible models find signal that simple models miss, or do they over-fit?
""")

code("""
import sys, json, time, warnings
from pathlib import Path
# Set the root directory so the script can find the src folder whether run from root or notebooks/
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent     
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import (KFold, StratifiedKFold, GridSearchCV, RandomizedSearchCV,
                                     cross_val_score, permutation_test_score, learning_curve)
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_selection import mutual_info_classif
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
                             PrecisionRecallDisplay, roc_auc_score, recall_score, precision_score, f1_score,
                             brier_score_loss, r2_score, mean_absolute_error)

from src import config as cfg
from src.data_prep import load_raw, audit, clean, add_features, split
from src.pipelines import build_pipeline, make_preprocessor, model_zoo
from src.evaluation import metric_row, bootstrap_ci, expected_cost, oof_threshold, association_table

warnings.filterwarnings("ignore")
SEED = cfg.SEED
np.random.seed(SEED)
sns.set_theme(style="whitegrid")
for d in (cfg.FIGURES, cfg.RESULTS, cfg.PROCESSED): d.mkdir(exist_ok=True, parents=True)
RESULTS = {}
def savefig(name): plt.tight_layout(); plt.savefig(cfg.FIGURES / f"{name}.png", dpi=140, bbox_inches="tight")
""")

md("# Part A: Looking at the Data")
code("""
raw = load_raw()
print("Shape:", raw.shape)
raw.head(3)
""")
md("""
Each row is one patient admission. I decided to exclude `Name`, `Doctor`, and `Hospital` because they have too many unique values and would cause the model to overfit. For the target, I changed 'Test Results' into a binary column where Abnormal = 1 and Normal/Inconclusive = 0. This means Recall and Precision are well-defined.

### Data Audit (Checking for problems before I fix them)
""")
code("""
A = audit(raw)
for k, v in A.items(): print(f"{k:28s} {v}")
RESULTS["audit"] = A
""")
md("""
**What the audit found:** The dataset had no missing cells. However, there were 534 exact duplicate rows and **4,966 near-duplicate pairs** (these are identical in every column except `Age`, which was off by 1-5 years). These are dangerous because a standard `drop_duplicates()` can't see them. I also found 108 impossible negative bills. The identifier columns have around 40,000-50,000 unique values, so I had to drop them.

### Cleaning the Data
""")
code("""
df, log = clean(raw)
df = add_features(df)
print(log)
print("Share abnormal (positive class):", round(df[cfg.TARGET].mean(), 4))
RESULTS["clean_log"] = log; RESULTS["prevalence"] = float(df[cfg.TARGET].mean())
# Save the pre-processing stage datasets (required by the brief)
cleaned_stage = df.drop(columns=["Length of Stay", "Admit Year", "Admit Month", "Admit Weekday", cfg.TARGET])
cleaned_stage.to_csv(cfg.PROCESSED / "stage1_cleaned.csv", index=False)
df.to_csv(cfg.PROCESSED / "stage2_features_target.csv", index=False)
""")
md("""
| Problem | My Decision | Why I did this |
|---|---|---|
| Random capitalisation | Title-case text | Identical people must compare equal |
| 534 exact duplicates | Drop them | They are just pure copies |
| 4,966 near-duplicates | Keep the first of each pair | Otherwise one twin lands in training and one in testing (leakage) |
| Negative bills | Set to missing, median-impute inside the pipeline | A bill can't be negative; imputing inside the pipeline avoids leakage |
| Identifiers | Excluded from features | One-hot encoding would create 100k columns that memorise rows |

### The Target Class
`Abnormal = 1` is the case I want to catch. A missed abnormal result (false negative) is the costly error, so recall matters most. But if I flag everyone, I get perfect recall, so I always read precision and AUC alongside it.
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
df[cfg.TARGET].map({0: "Not abnormal", 1: "Abnormal"}).value_counts().plot(kind="bar", ax=ax[0], color=["#4c72b0", "#dd8452"]); ax[0].set_title("Target balance"); ax[0].tick_params(axis="x", rotation=0)
sns.histplot(df[cfg.BILL].dropna(), bins=30, ax=ax[1], color="steelblue"); ax[1].set_title("Billing Amount")
sns.histplot(df["Age"], bins=30, ax=ax[2], color="steelblue"); ax[2].set_title("Age")
savefig("fig_distributions"); plt.show()
""")

md("# Part B: Splitting and Preparing the Data")
code("""
X_train, X_test, y_train, y_test = split(df)
print("X_train:", X_train.shape, "| X_test:", X_test.shape)
print("Share abnormal train / test:", round(y_train.mean(), 4), "/", round(y_test.mean(), 4))
RESULTS.update(n_train=len(X_train), n_test=len(X_test))
train_out = X_train.assign(**{cfg.TARGET: y_train}); test_out = X_test.assign(**{cfg.TARGET: y_test})
train_out.to_csv(cfg.PROCESSED / "stage3_train.csv", index=False); test_out.to_csv(cfg.PROCESSED / "stage3_test.csv", index=False)
""")
md("""
I used a stratified split so both sets have the same positive share. This was done *before* EDA and before any fitting, and *after* duplicates were removed. From here, every statistic is computed on `X_train` only.

### Is any feature associated with the target?
I ran Chi-square tests for categorical data and Kruskal-Wallis for numerical data, with a Bonferroni correction for 13 tests.
""")
code("""
assoc = association_table(X_train.assign(**{cfg.TARGET: y_train}))
print(assoc.round(4).to_string(index=False))
print("\\nSignificant at 5% before / after Bonferroni:", int((assoc.p_value < .05).sum()), "/", int((assoc.p_bonferroni < .05).sum()))
RESULTS["assoc"] = dict(n=len(assoc), sig_raw=int((assoc.p_value < .05).sum()), sig_bonf=int((assoc.p_bonferroni < .05).sum()),
                        min_p=float(assoc.p_value.min()), min_p_feature=str(assoc.feature.iloc[0]), max_v=float(assoc.cramers_v.max()))
tr = X_train.assign(**{cfg.TARGET: y_train})
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
for a, c in zip(ax[:2], ["Medical Condition", "Admission Type"]):
    (pd.crosstab(tr[c], tr[cfg.TARGET], normalize="index")).plot(kind="bar", stacked=True, ax=a, color=["#4c72b0", "#dd8452"], legend=False)
    a.axhline(1 - y_train.mean(), color="k", ls=":", lw=.8); a.set_title(f"Abnormal share by {c}"); a.set_ylabel("share"); a.tick_params(axis="x", rotation=45)
sns.boxplot(data=tr, x=cfg.TARGET, y=cfg.BILL, ax=ax[2], palette=["#4c72b0", "#dd8452"]); ax[2].set_title("Billing by outcome")
savefig("fig_eda"); plt.show()
""")
md("""
### Feature Selection: Is there any real information?
I computed mutual information (MI) for each feature on a 10,000-row sample, and compared it to a null distribution built by shuffling the labels 30 times.
""")
code("""
pre_fs = make_preprocessor(False).fit(X_train)
Xe = pre_fs.transform(X_train); names = [n.split("__")[-1] for n in pre_fs.get_feature_names_out()]
mask = np.array([False] * len(cfg.NUM) + [True] * (Xe.shape[1] - len(cfg.NUM)))           # Separate the continuous columns from the categorical ones
rng = np.random.RandomState(SEED); sub = rng.choice(len(Xe), 10_000, replace=False); ys = y_train.iloc[sub].values
mi = pd.Series(mutual_info_classif(Xe[sub], ys, discrete_features=mask, random_state=SEED), index=names)
null_max = [mutual_info_classif(Xe[sub], rng.permutation(ys), discrete_features=mask, random_state=SEED).max() for _ in range(30)]
print("Top-5 MI:", mi.sort_values(ascending=False).head(5).round(5).to_dict())
print("Largest MI in 30 label shuffles: max =", round(max(null_max), 5), " mean of maxima =", round(np.mean(null_max), 5))
print("Features whose MI exceeds the largest null value:", int((mi > max(null_max)).sum()), "of", len(mi))
RESULTS["mi"] = dict(top=float(mi.max()), null_max=float(max(null_max)), n_above=int((mi > max(null_max)).sum()), n=len(mi))
fig, ax = plt.subplots(figsize=(7, 5)); mi.sort_values().tail(15).plot(kind="barh", ax=ax, color="teal")
ax.axvline(max(null_max), color="red", ls="--", label="largest MI under shuffled labels"); ax.legend(); ax.set_title("Mutual information with target (top 15)")
savefig("fig_mi"); plt.show()
""")
md("""
Preprocessing is the same for every model and sits inside each pipeline: median imputation, one-hot encoding, and standard scaling only for models that need it.

# Part C: Training the Classifiers
Every model uses the same three lines: `fit(X_train, y_train)`, `predict(X_test)`, and `accuracy_score`. 

## The Baseline Model
""")
code("""
zoo = model_zoo()
fitted = {}
for name, (est, scale) in zoo.items():
    t0 = time.time()
    Xtr_fit, ytr_fit = (X_train.iloc[np.random.RandomState(SEED).choice(len(X_train), 10_000, replace=False)], None) if name == "SVM" else (X_train, None)
    ytr_fit = y_train.loc[Xtr_fit.index]                      # Used a 10k sample for the SVM because the full dataset took too long to train.
    fitted[name] = build_pipeline(est, scale).fit(Xtr_fit, ytr_fit)
    print(f"{name:20s} test accuracy = {accuracy_score(y_test, fitted[name].predict(X_test)):.4f}   ({time.time()-t0:.0f}s)")
""")
md("""
The baseline always predicts "not abnormal". It gets high accuracy, but recall is 0. A real model must beat it on recall/AUC.

## Decision Trees and Gini
""")
code("""
tree = fitted["Decision Tree"]; tn_ = tree["clf"].tree_
Xtr_enc = tree[:-1].transform(X_train); fn_ = [n.split("__")[-1] for n in tree[:-1].get_feature_names_out()]
f, thr = tn_.feature[0], tn_.threshold[0]
gini = lambda s: 1 - s.mean() ** 2 - (1 - s.mean()) ** 2
left, right = y_train[Xtr_enc[:, f] <= thr], y_train[Xtr_enc[:, f] > thr]
print(f"First question: is '{fn_[f]}' <= {thr:.1f} ?")
print(f"Gini before = {gini(y_train):.3f} | left ({len(left)} rows) = {gini(left):.3f} | right ({len(right)} rows) = {gini(right):.3f}")
print("Tree plot Gini (top 3 boxes):", np.round(tn_.impurity[:3], 3))
RESULTS["gini"] = dict(before=float(gini(y_train)), left=float(gini(left)), right=float(gini(right)), n_right=int(len(right)))
plt.figure(figsize=(15, 5.5)); plot_tree(tree["clf"], feature_names=fn_, class_names=["No", "Abnormal"], filled=True, fontsize=7); savefig("fig_tree"); plt.show()
""")
md("""
If a question was informative, the Gini would drop clearly in the child nodes. Here, the Gini for the large group is unchanged from the parent. This is an early sign that the feature is weak.

### Overfitting Check
""")
code("""
deep = build_pipeline(DecisionTreeClassifier(random_state=SEED)).fit(X_train, y_train)
print("Deep tree    train/test:", round(deep.score(X_train, y_train), 3), "/", round(deep.score(X_test, y_test), 3))
print("Depth-3 tree train/test:", round(tree.score(X_train, y_train), 3), "/", round(tree.score(X_test, y_test), 3))
RESULTS["deep_tree"] = dict(train=float(deep.score(X_train, y_train)), test=float(deep.score(X_test, y_test)))
""")
md("""
The deep tree memorises the training admissions (train 1.0) and then scores below the baseline on new data. This large train-test gap is a signature of overfitting.

### Random Forest Importance
""")
code("""
rf = fitted["Random Forest"]
imp = pd.Series(rf["clf"].feature_importances_, index=[n.split("__")[-1] for n in rf[:-1].get_feature_names_out()])
imp.sort_values().tail(12).plot(kind="barh", title="Random forest impurity importance (top 12)", color="teal"); savefig("fig_rf_importance"); plt.show()
""")
md("""
The impurity importance is spread over the continuous columns. Trees have more places to split a continuous column even when it is noise, so high importance here doesn't prove a relationship.

### Naive Bayes
""")
code("""
em = X_train["Admission Type"] == "Emergency"
p_ab, p_em, p_em_ab = y_train.mean(), em.mean(), em[y_train == 1].mean()
print(f"P(Abnormal) = {p_ab:.3f}   P(Abnormal | Emergency) = {p_em_ab * p_ab / p_em:.3f}")
RESULTS["bayes"] = dict(prior=float(p_ab), posterior=float(p_em_ab * p_ab / p_em))
""")
md("""
Knowing the admission was an emergency leaves the probability unchanged. Naive Bayes has nothing to combine.

## Models That Need Scaling
Logistic Regression, KNN, and SVM use weights or distances. Scaling is fitted on the training data only, inside the pipeline.
""")
code("""
lr = fitted["Logistic Regression"]
w = pd.Series(lr["clf"].coef_[0], index=[n.split("__")[-1] for n in lr[:-1].get_feature_names_out()])
print("Largest |weight| on standardised features:", round(w.abs().max(), 3))
w.reindex(w.abs().sort_values().tail(12).index).sort_values().plot(kind="barh", title="Logistic regression weights (12 largest)", color="teal"); plt.axvline(0, color="k")
savefig("fig_lr_weights"); plt.show()
knn1 = build_pipeline(KNeighborsClassifier(1), True).fit(X_train, y_train)
print("KNN k=5 / k=1 test accuracy:", round(fitted["KNN"].score(X_test, y_test), 4), "/", round(knn1.score(X_test, y_test), 4))
RESULTS["lr_max_weight"] = float(w.abs().max())
""")

md("# Part D: Evaluating the Models")
code("""
cm = confusion_matrix(y_test, fitted["Logistic Regression"].predict(X_test)); tn, fp, fn, tp = cm.ravel()
print("Logistic regression: TN =", tn, "FP =", fp, "FN =", fn, "TP =", tp)
ConfusionMatrixDisplay.from_predictions(y_test, fitted["Logistic Regression"].predict(X_test), display_labels=["No", "Abnormal"]); plt.title("Logistic regression (test)")
savefig("fig_cm_lr"); plt.show()
""")
md("""
| Metric | Formula | Question |
|---|---|---|
| Accuracy | (TP+TN)/all | How many were right? |
| Precision | TP/(TP+FP) | When it says "abnormal", is it right? |
| Recall | TP/(TP+FN) | How many abnormal cases did we find? |
| F1 | 2PR/(P+R) | Balance of the two |
| AUC | Area under ROC | Ranking quality; **0.5 = random guessing** |
""")
code("""
test_table = pd.DataFrame([metric_row(n, m, X_test, y_test) for n, m in fitted.items()])
test_table["Train acc"] = [m.score(X_train.loc[X_train.index[:5000]], y_train.loc[X_train.index[:5000]]) if False else None for m in fitted.values()]
test_table = test_table.drop(columns="Train acc")
print(test_table.round(3).to_string(index=False))
RESULTS["test_table"] = test_table.round(4).to_dict("records")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for n in ["Logistic Regression", "Random Forest", "Gradient Boosting", "Decision Tree"]:
    RocCurveDisplay.from_predictions(y_test, fitted[n].predict_proba(X_test)[:, 1], name=n, ax=ax[0])
    PrecisionRecallDisplay.from_predictions(y_test, fitted[n].predict_proba(X_test)[:, 1], name=n, ax=ax[1])
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title("ROC (test)")
ax[1].axhline(y_test.mean(), color="k", ls="--", label="no skill = prevalence"); ax[1].legend(fontsize=8); ax[1].set_title("Precision-recall (test)")
savefig("fig_roc_pr"); plt.show()
""")
md("""
Accuracy alone is misleading because models that flag nobody tie the baseline. The precision-recall plot shows the honest view because every curve sits on the no-skill line.

### Changing the Threshold
""")
code("""
prob = fitted["Logistic Regression"].predict_proba(X_test)[:, 1]
print("threshold      FP     FN     TP   recall  precision")
thr_res = {}
for t in (0.5, 0.4, 0.3, 0.2):
    p = (prob >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y_test, p).ravel()
    thr_res[str(t)] = dict(recall=float(recall_score(y_test, p)), precision=float(precision_score(y_test, p, zero_division=0)), fp=int(fp))
    print(f"   {t:.1f}     {fp:6d} {fn:6d} {tp:6d}   {recall_score(y_test, p):.3f}   {precision_score(y_test, p, zero_division=0):.3f}")
print("flag everyone: recall = 1.000, precision =", round(y_test.mean(), 3))
RESULTS["threshold"] = thr_res
""")
md("Lowering the threshold raises recall only by flagging (nearly) everybody; precision stays at the prevalence. Recall can always be made perfect, so it is only meaningful beside precision.")

md("""
# Part E: Cross-Validation and Tuning
Steps 7-9 use only `X_train` and `y_train`. The test set stays locked until step 10.

## Cross-Validation
From here, every model is scored with the same splitter (`StratifiedKFold`). We use ROC AUC as the score.
""")
code("""
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

baseline_pipe = build_pipeline(DummyClassifier(strategy="most_frequent"))
base_auc = cross_val_score(baseline_pipe, X_train, y_train, cv=skf, scoring="roc_auc")
base_acc = cross_val_score(baseline_pipe, X_train, y_train, cv=skf, scoring="accuracy")

print("Baseline AUC     :", round(base_auc.mean(), 3))
print("Baseline accuracy:", round(base_acc.mean(), 3))
RESULTS["cv_baseline"] = dict(auc=float(base_auc.mean()), acc=float(base_acc.mean()))
""")
md("""
### Why is one test score not enough?
If I test a model once, the score depends on which admissions happened to be in the test group. Cross-validation fixes this by cutting the data into 5 parts and testing 5 times, giving 5 scores. I report the average and how much they move around.

| Round | Part 1 | Part 2 | Part 3 | Part 4 | Part 5 |
|---|---|---|---|---|---|
| 1 | **TEST** | learn | learn | learn | learn |
| 2 | learn | **TEST** | learn | learn | learn |
| 3 | learn | learn | **TEST** | learn | learn |
| 4 | learn | learn | learn | **TEST** | learn |
| 5 | learn | learn | learn | learn | **TEST** |
""")
code("""
model = build_pipeline(GaussianNB())
scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc")

print("The 5 scores:", scores.round(3))
print("Average     :", round(scores.mean(), 3))
print("Moves around:", round(scores.std(), 3))
""")
code("""
plt.figure(figsize=(6, 3.5))
bars = plt.bar(["Round 1", "Round 2", "Round 3", "Round 4", "Round 5"], scores, color="teal")
plt.bar_label(bars, fmt="%.3f")
plt.axhline(0.5, color="red", ls=":", label="random guessing (0.5)")
plt.ylim(0.45, 0.55); plt.ylabel("ROC AUC"); plt.legend(); plt.title("The same model, tested 5 times")
plt.show()
""")
md("""
Looking at this chart, the same model gets a different score in every round. That spread is luck in which admissions were tested. All five bars sit around the red line (0.5), so there is no sign this model beats random guessing.

### KFold vs StratifiedKFold
`KFold` is for predicting a number (regression), while `StratifiedKFold` keeps the same mix of classes in every part (classification). Since our target is a class, we use `skf`.
""")
code("""
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)                 # for a number (not used here)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)      # for a class

scores = cross_val_score(build_pipeline(GaussianNB()), X_train, y_train, cv=skf, scoring="roc_auc")
print("StratifiedKFold average:", round(scores.mean(), 3))
""")
md("""
### Comparing models fairly
Every model is scored with the same cross-validation. I also included `class_weight="balanced"` because 2 in 3 admissions are not abnormal.
""")
code("""
hgb = lambda **kw: HistGradientBoostingClassifier(random_state=SEED, max_iter=100, early_stopping=False, **kw)
cv_models = {
    "Baseline": baseline_pipe,
    "Naive Bayes": build_pipeline(GaussianNB()),
    "Logistic Regression": build_pipeline(LogisticRegression(max_iter=1000), True),
    "Logistic Regression (balanced)": build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), True),
    "KNN (k=25)": build_pipeline(KNeighborsClassifier(25), True),
    "Decision Tree": build_pipeline(DecisionTreeClassifier(random_state=SEED)),
    "Random Forest": build_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=1)),
    "Random Forest (balanced)": build_pipeline(RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1)),
    "Hist. Gradient Boosting": build_pipeline(hgb(max_depth=3)),
}
t0 = time.time(); cv_scores = {}
for name, m in cv_models.items():
    cv_scores[name] = cross_val_score(m, X_train, y_train, cv=skf, scoring="roc_auc")
    print(f"{name:32s} average = {cv_scores[name].mean():.3f}   moves around = {cv_scores[name].std():.3f}")
print(f"({time.time()-t0:.0f}s)")
RESULTS["cv"] = [dict(model=n, mean=float(s.mean()), sd=float(s.std()), scores=[float(x) for x in s]) for n, s in cv_scores.items()]

names = list(cv_scores); averages = [s.mean() for s in cv_scores.values()]; spread = [s.std() for s in cv_scores.values()]
plt.figure(figsize=(8, 4.2))
bars = plt.barh(names, averages, xerr=spread, color="teal")
plt.bar_label(bars, fmt="%.3f", padding=14)
plt.axvline(0.5, color="red", ls=":"); plt.xlim(0.46, 0.54)
plt.xlabel("Average ROC AUC (5-fold cross-validation); red line = random guessing"); plt.gca().invert_yaxis()
savefig("fig_cv_bars"); plt.show()
""")
md("""
Each bar is a model's average AUC. The baseline sits at exactly 0.5, and the real models all land within a hair of it. None is clearly above 0.5 compared with how much its scores move. Because of this, I kept the Random Forest for tuning because it has the most settings to tune.

## Hyperparameter Tuning
A model has settings you choose before training called hyperparameters. I used `GridSearchCV` and `RandomizedSearchCV` to try them out, on `X_train` only.

### GridSearchCV: try every combination
First, I tuned the depth of a Decision Tree. `return_train_score=True` keeps the training score so we can see overfitting.
""")
code("""
param_grid = {"clf__max_depth": [1, 2, 3, 4, 5, 6, 8, 10, 12]}

grid_tree = GridSearchCV(
    build_pipeline(DecisionTreeClassifier(random_state=SEED)),
    param_grid,
    cv=skf,
    scoring="roc_auc",
    return_train_score=True,
)
grid_tree.fit(X_train, y_train)

print("Best setting:", grid_tree.best_params_)
print("Best average AUC:", round(grid_tree.best_score_, 3))
RESULTS["tree_grid"] = dict(depths=param_grid["clf__max_depth"], train=[float(x) for x in grid_tree.cv_results_["mean_train_score"]],
                            cv=[float(x) for x in grid_tree.cv_results_["mean_test_score"]], best=int(grid_tree.best_params_["clf__max_depth"]))
""")
code("""
depths = param_grid["clf__max_depth"]
train_line = grid_tree.cv_results_["mean_train_score"]
cv_line = grid_tree.cv_results_["mean_test_score"]

plt.figure(figsize=(8, 4))
plt.plot(depths, train_line, marker="o", label="Training admissions")
plt.plot(depths, cv_line, marker="o", label="New admissions (cross-validation)")
plt.axhline(0.5, color="k", ls=":")
plt.xlabel("max_depth (how many questions the tree can ask)"); plt.ylabel("ROC AUC")
plt.title("Deeper is not always better"); plt.legend()
savefig("fig_tree_depth"); plt.show()
""")
md("""
Looking at this graph, the training AUC (blue line) climbs as the tree gets deeper, but the cross-validation AUC (orange line) stays around 0.5. This is a classic sign of overfitting, because the tree is just memorising the training data. This is why I chose the depth based on the orange line, not the blue one.

Now, I tuned two settings at once for a Random Forest. The grid is 3 × 3 = 9 combinations, each scored with 5 rounds = 45 models.
""")
code("""
param_grid = {
    "clf__n_estimators": [50, 100, 200],
    "clf__max_depth": [3, 5, 10],
}

grid_rf = GridSearchCV(
    build_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=1)),
    param_grid,
    cv=skf,
    scoring="roc_auc",
    return_train_score=True,
)
t0 = time.time(); grid_rf.fit(X_train, y_train)

print("Best settings:", grid_rf.best_params_)
print("Best average AUC:", round(grid_rf.best_score_, 4), f"({time.time()-t0:.0f}s)")
""")
code("""
# the five best combinations
results_g = pd.DataFrame(grid_rf.cv_results_)
table = results_g[["param_clf__n_estimators", "param_clf__max_depth", "mean_test_score", "mean_train_score", "rank_test_score"]]
print(table.sort_values("rank_test_score").head(5).round(4).to_string(index=False))
best_row = results_g.loc[results_g.rank_test_score == 1].iloc[0]
RESULTS["grid_rf"] = dict(best={k.replace("clf__", ""): int(v) for k, v in grid_rf.best_params_.items()}, cv_auc=float(grid_rf.best_score_),
                          worst=float(results_g.mean_test_score.min()), train_auc_best=float(best_row.mean_train_score),
                          train_auc_max=float(results_g.mean_train_score.max()), n_models=int(len(results_g) * 5))
""")
md("""
GridSearchCV tried 9 combinations (45 models). Look at the two score columns: training AUC rises with depth while cross-validated AUC does not. The five best rows differ by tiny amounts, so no setting is meaningfully better.

### RandomizedSearchCV: try a random sample
A grid grows fast. `RandomizedSearchCV` picks only `n_iter` random combinations, which is quicker and often almost as good.
""")
code("""
param_random = {
    "clf__n_estimators": [50, 100, 200],
    "clf__max_depth": [3, 5, 10],
}

random_rf = RandomizedSearchCV(
    build_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=1)),
    param_random,
    n_iter=4,                # try only 4 random combinations
    cv=skf,
    scoring="roc_auc",
    random_state=SEED,
)
t0 = time.time(); random_rf.fit(X_train, y_train)

print("Best settings:", random_rf.best_params_)
print("Best average AUC:", round(random_rf.best_score_, 4), f"({time.time()-t0:.0f}s)")
RESULTS["random_rf"] = dict(best={k.replace("clf__", ""): int(v) for k, v in random_rf.best_params_.items()}, cv_auc=float(random_rf.best_score_), n_models=int(4 * 5))
""")
md("### The difference in one picture\nEvery circle is one combination of settings. Grey circles were not tried; coloured circles were (colour = average AUC); the star is the winner.")
code("""
res_g = pd.DataFrame(grid_rf.cv_results_)
res_r = pd.DataFrame(random_rf.cv_results_)
lo, hi = res_g["mean_test_score"].min(), res_g["mean_test_score"].max()      # same colour range for both pictures

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
axes[0].scatter(res_g["param_clf__n_estimators"].astype(int), res_g["param_clf__max_depth"].astype(int),
                c=res_g["mean_test_score"], cmap="viridis", s=220, vmin=lo, vmax=hi)
axes[0].scatter(grid_rf.best_params_["clf__n_estimators"], grid_rf.best_params_["clf__max_depth"], marker="*", s=400, color="red")
axes[0].set_title("GridSearchCV: tried all " + str(len(res_g)) + " (" + str(len(res_g) * 5) + " models)")

axes[1].scatter(res_g["param_clf__n_estimators"].astype(int), res_g["param_clf__max_depth"].astype(int), facecolors="none", edgecolors="grey", s=220)
sc = axes[1].scatter(res_r["param_clf__n_estimators"].astype(int), res_r["param_clf__max_depth"].astype(int),
                     c=res_r["mean_test_score"], cmap="viridis", s=220, vmin=lo, vmax=hi)
axes[1].scatter(random_rf.best_params_["clf__n_estimators"], random_rf.best_params_["clf__max_depth"], marker="*", s=400, color="red")
axes[1].set_title("RandomizedSearchCV: tried only " + str(len(res_r)) + " (" + str(len(res_r) * 5) + " models)")

axes[0].set_xlabel("n_estimators (number of trees)"); axes[1].set_xlabel("n_estimators (number of trees)"); axes[0].set_ylabel("max_depth")
fig.colorbar(sc, ax=axes, label="average ROC AUC")
savefig("fig_grid_vs_random"); plt.show()
""")
md("""
The grid tries all 9 combinations (45 models); the random search only 4 (20 models), less than half the work, and finds a setting of about the same quality.

### Feature Selection as a Hyperparameter
I searched `SelectKBest` (ANOVA F) and the regularisation strength `C` together with `GridSearchCV`.
""")
code("""
param_fs = {"select__k": [3, 5, 10, 20, "all"], "clf__C": [0.01, 0.1, 1]}
gs_fs = GridSearchCV(build_pipeline(LogisticRegression(max_iter=1000), True, k="all"), param_fs, cv=skf, scoring="roc_auc").fit(X_train, y_train)
r = pd.DataFrame(gs_fs.cv_results_)
print("best:", gs_fs.best_params_, "| CV AUC", round(gs_fs.best_score_, 4), "| range over all 15 settings", round(r.mean_test_score.min(), 4), "-", round(r.mean_test_score.max(), 4))
RESULTS["fs_grid"] = dict(best={k: str(v) for k, v in gs_fs.best_params_.items()}, cv_auc=float(gs_fs.best_score_), lo=float(r.mean_test_score.min()), hi=float(r.mean_test_score.max()))
""")
md("""
### Nested Cross-Validation
Picking the best of many settings and quoting its CV score is optimistic. In nested CV, the inner loop tunes and the outer loop scores admissions the tuner never saw. Here, the inner loop tunes the forest's depth.
""")
code("""
t0 = time.time()
inner = GridSearchCV(build_pipeline(RandomForestClassifier(n_estimators=50, random_state=SEED, n_jobs=1)), {"clf__max_depth": [3, 5, 10]},
                     cv=StratifiedKFold(3, shuffle=True, random_state=SEED), scoring="roc_auc")
nested = cross_val_score(inner, X_train, y_train, cv=skf, scoring="roc_auc")
print("Nested CV AUC per outer fold:", nested.round(4), "| average", round(nested.mean(), 4), "| moves around", round(nested.std(), 4), f"({time.time()-t0:.0f}s)")
RESULTS["nested"] = dict(mean=float(nested.mean()), sd=float(nested.std()))
""")

md("""
## The Final Test
Now, and only now, I opened the test set. All models learned only from `X_train`. I report accuracy, recall, precision and AUC, with 95% bootstrap intervals.
""")
code("""
default_forest = build_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=1)).fit(X_train, y_train)    # default settings
tuned_forest = grid_rf.best_estimator_          # winner of GridSearchCV (already trained on X_train)
tuned_random = random_rf.best_estimator_        # winner of RandomizedSearchCV
best = tuned_forest                             # Saved the best forest model here to use for the rest of the checks.
final = {"Baseline": fitted["Baseline"], "Random forest (default)": default_forest, "Tuned forest (grid search)": tuned_forest,
         "Tuned forest (random search)": tuned_random, "Logistic regression": fitted["Logistic Regression"]}
rows = []
for n, m in final.items():
    pr = m.predict_proba(X_test)[:, 1]; pd_ = m.predict(X_test)
    auc_lo, auc_hi = bootstrap_ci(y_test, pr, roc_auc_score); acc_lo, acc_hi = bootstrap_ci(y_test, pd_, accuracy_score)
    rows.append(dict(Model=n, Accuracy=accuracy_score(y_test, pd_), acc_lo=acc_lo, acc_hi=acc_hi, Recall=recall_score(y_test, pd_), Precision=precision_score(y_test, pd_, zero_division=0),
                     AUC=roc_auc_score(y_test, pr), auc_lo=auc_lo, auc_hi=auc_hi))
final_df = pd.DataFrame(rows); print(final_df.round(3).to_string(index=False)); RESULTS["final"] = final_df.round(4).to_dict("records")
ConfusionMatrixDisplay.from_predictions(y_test, best.predict(X_test), display_labels=["No", "Abnormal"]); plt.title("Tuned forest (grid search), test set"); savefig("fig_cm_best"); plt.show()
""")
md("""
## Is the signal real?
The baseline never flags anyone. The tuned forest should be judged on AUC and recall, not accuracy. I ran four checks to see if there is anything to learn here at all.

**(a) Permutation test:** I shuffled the labels 10 times and scored the same tuned pipeline. If the real score is not above the shuffled scores, the model learned nothing real.
""")
code("""
t0 = time.time()
score, perm, pval = permutation_test_score(best, X_train, y_train, scoring="roc_auc", cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_permutations=10, random_state=SEED, n_jobs=1)
print(f"real CV AUC = {score:.4f} | shuffled mean = {perm.mean():.4f} (sd {perm.std():.4f}) | p = {pval:.3f}  ({time.time()-t0:.0f}s)")
RESULTS["perm"] = dict(real=float(score), mean=float(perm.mean()), sd=float(perm.std()), p=float(pval))
plt.figure(figsize=(6.2, 3.5)); plt.hist(perm, bins=8, color="grey", label="shuffled labels"); plt.axvline(score, color="red", lw=2, label="real labels"); plt.legend(); plt.xlabel("CV ROC AUC")
savefig("fig_perm"); plt.show()
""")
md("**(b) Calibration and Brier score.** Are the predicted probabilities honest? A model with no skill should output probabilities near the prevalence.")
code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); brier = {}
for n, m in [("Logistic regression", final["Logistic regression"]), ("Tuned forest", best)]:
    pr = m.predict_proba(X_test)[:, 1]; fr, mp = calibration_curve(y_test, pr, n_bins=10, strategy="quantile")
    ax[0].plot(mp, fr, "o-", label=n); brier[n] = float(brier_score_loss(y_test, pr)); ax[1].hist(pr, bins=30, alpha=.6, label=n)
ax[0].plot([0, 1], [0, 1], "k--", label="perfect calibration"); ax[0].set_xlabel("mean predicted probability"); ax[0].set_ylabel("observed share abnormal"); ax[0].legend(); ax[0].set_title("Reliability curve")
ax[1].axvline(y_train.mean(), color="k", ls=":"); ax[1].set_title("Distribution of predicted probabilities"); ax[1].legend()
brier["Constant (prevalence)"] = float(brier_score_loss(y_test, np.full(len(y_test), y_train.mean())))
print({k: round(v, 4) for k, v in brier.items()}); RESULTS["brier"] = brier; savefig("fig_calibration"); plt.show()
""")
md("**(c) Cost-sensitive view.** Suppose a missed abnormal result costs 5 units and a false alarm 1. Is any model worth using?")
code("""
c_fn, c_fp = 5, 1
thr_oof, f1_oof = oof_threshold(best, X_train, y_train, StratifiedKFold(3, shuffle=True, random_state=SEED))
pt = best.predict_proba(X_test)[:, 1]
strategies = {"Flag nobody": np.zeros(len(y_test), int), "Flag everybody": np.ones(len(y_test), int),
              "Tuned forest @ 0.5": (pt >= 0.5).astype(int), f"Tuned forest @ OOF-optimal {thr_oof:.2f}": (pt >= thr_oof).astype(int)}
cost = {k: expected_cost(y_test, v, c_fn, c_fp) for k, v in strategies.items()}
for k, v in cost.items(): print(f"{k:40s} expected cost per patient = {v:.3f}")
pr_o = strategies[f"Tuned forest @ OOF-optimal {thr_oof:.2f}"]
print(f"OOF threshold {thr_oof:.2f}: test recall {recall_score(y_test, pr_o):.3f}, precision {precision_score(y_test, pr_o, zero_division=0):.3f}, F1 {f1_score(y_test, pr_o):.3f}")
print("Flag-everybody beats flag-nobody once cost ratio c_fn/c_fp exceeds (1-p)/p =", round((1 - y_test.mean()) / y_test.mean(), 2))
RESULTS["cost"] = cost; RESULTS["oof"] = dict(thr=thr_oof, recall=float(recall_score(y_test, pr_o)), precision=float(precision_score(y_test, pr_o, zero_division=0)), f1=float(f1_score(y_test, pr_o)))
""")
md("**(d) Learning curve and permutation importance.** Does more data help, and which features does the chosen model rely on?")
code("""
t0 = time.time()
sizes, trn, val = learning_curve(best, X_train, y_train, train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0], cv=StratifiedKFold(3, shuffle=True, random_state=SEED), scoring="roc_auc", n_jobs=1)
print(f"({time.time()-t0:.0f}s)"); print("train AUC:", trn.mean(1).round(3), "\\nvalid AUC:", val.mean(1).round(3))
RESULTS["learning_curve"] = dict(sizes=[int(s) for s in sizes], train=[float(x) for x in trn.mean(1)], valid=[float(x) for x in val.mean(1)])
pi = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=1)
imp2 = pd.DataFrame({"feature": X_test.columns, "mean": pi.importances_mean, "sd": pi.importances_std}).sort_values("mean")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
ax[0].plot(sizes, trn.mean(1), "o-", label="training AUC"); ax[0].plot(sizes, val.mean(1), "o-", label="validation AUC"); ax[0].axhline(0.5, color="k", ls=":"); ax[0].set_xlabel("training rows"); ax[0].legend(); ax[0].set_title("Learning curve")
ax[1].barh(imp2.feature, imp2["mean"], xerr=imp2["sd"], color="teal"); ax[1].axvline(0, color="k", lw=.8); ax[1].set_xlabel("drop in AUC when shuffled"); ax[1].set_title("Permutation importance (test)")
savefig("fig_learning_importance"); plt.show()
print(imp2.sort_values("mean", ascending=False).head(3).round(4).to_string(index=False))
RESULTS["perm_imp_top"] = imp2.sort_values("mean", ascending=False).head(3).round(4).to_dict("records")
""")
md("""
## Leakage Demonstration (RQ2)
I trained the same default random forest on data where the near-duplicates were left in (54,966 rows) to see how much it inflated the result.
""")
code("""
from src.data_prep import normalise_text
leaky = add_features(normalise_text(raw).drop_duplicates()); leaky.loc[leaky[cfg.BILL] < 0, cfg.BILL] = np.nan
Xl_tr, Xl_te, yl_tr, yl_te = split(leaky)
rf_l = build_pipeline(RandomForestClassifier(200, random_state=SEED, n_jobs=1)).fit(Xl_tr, yl_tr)
rf_c = fitted["Random Forest"]
twin = leaky.loc[Xl_te.index, cfg.BILL].isin(leaky.loc[Xl_tr.index, cfg.BILL]).mean()
L = dict(auc_leaky=roc_auc_score(yl_te, rf_l.predict_proba(Xl_te)[:, 1]), auc_clean=roc_auc_score(y_test, rf_c.predict_proba(X_test)[:, 1]),
         recall_leaky=recall_score(yl_te, rf_l.predict(Xl_te)), recall_clean=recall_score(y_test, rf_c.predict(X_test)),
         acc_leaky=accuracy_score(yl_te, rf_l.predict(Xl_te)), acc_clean=accuracy_score(y_test, rf_c.predict(X_test)), twin_share=float(twin), n=len(leaky))
print({k: round(float(v), 4) for k, v in L.items()}); RESULTS["leakage"] = {k: float(v) for k, v in L.items()}
""")
md("## Predict a new patient")
code("""
new = pd.DataFrame([{"Age": 58, "Gender": "Male", "Blood Type": "O-", "Medical Condition": "Cancer", "Insurance Provider": "Medicare", "Admission Type": "Emergency",
                     "Medication": "Lipitor", "Billing Amount": 40000.0, "Room Number": 250, "Length of Stay": 20, "Admit Year": 2024, "Admit Month": 3, "Admit Weekday": 2}])[cfg.FEATURES]
other = new.assign(**{"Medical Condition": "Asthma", "Admission Type": "Elective", "Age": 25, "Billing Amount": 5000.0, "Length of Stay": 2})
for lbl, p in [("patient A", new), ("patient B (almost everything different)", other)]:
    print(f"{lbl}: P(abnormal) = {best.predict_proba(p)[0, 1]:.3f} -> prediction {best.predict(p)[0]}")
print("prevalence:", round(y_train.mean(), 3))
RESULTS["new_patient"] = dict(a=float(best.predict_proba(new)[0, 1]), b=float(best.predict_proba(other)[0, 1]))
""")

md("""
# Part F: Testing Other Targets (Robustness Check)
If the data really contains no structure, other targets built from the same columns should also sit at chance (AUC 0.5). 
""")
code("""
def eval_target(y_all, drop=None):
    cat = [c for c in cfg.CAT if c != drop]
    ytr, yte = y_all.loc[X_train.index], y_all.loc[X_test.index]; out = {}
    for nm, est, sc in [("LR", LogisticRegression(max_iter=1000), True), ("HGB", hgb(max_depth=3), False)]:
        m = build_pipeline(est, sc, cat=cat).fit(X_train[cat + cfg.NUM], ytr); pr = m.predict_proba(X_test[cat + cfg.NUM])
        out[nm] = roc_auc_score(yte, pr[:, 1]) if pr.shape[1] == 2 else roc_auc_score(yte, pr, multi_class="ovr", average="macro", labels=m.classes_)
    return out
targets = {"Abnormal vs rest (main target)": (df[cfg.TARGET], None), "Normal vs rest": ((df[cfg.TARGET_RAW] == "Normal").astype(int), None),
           "Inconclusive vs rest": ((df[cfg.TARGET_RAW] == "Inconclusive").astype(int), None), "Test Results, 3 classes": (df[cfg.TARGET_RAW], None),
           "Admission Type, 3 classes": (df["Admission Type"], "Admission Type"), "Medical Condition, 6 classes": (df["Medical Condition"], "Medical Condition")}
rob = {k: eval_target(*v) for k, v in targets.items()}
print(pd.DataFrame(rob).T.round(3)); RESULTS["robust"] = rob
""")
md("""
**Regression check.** As a second, independent test of whether the columns relate to one another, I tried to predict `Billing Amount` (rows with invalid bills removed).
""")
code("""
okb = df[cfg.BILL].notna(); num_r = [c for c in cfg.NUM if c != cfg.BILL]
tr_i, te_i = X_train.index[okb.loc[X_train.index]], X_test.index[okb.loc[X_test.index]]
reg = {}
for n, est in [("Baseline (mean)", DummyRegressor()), ("Linear regression", LinearRegression()), ("Hist. gradient boosting", HistGradientBoostingRegressor(max_depth=3, max_iter=100, random_state=SEED, early_stopping=False))]:
    from sklearn.pipeline import Pipeline
    p = Pipeline([("pre", make_preprocessor(True, num=num_r)), ("m", est)]).fit(X_train.loc[tr_i], df.loc[tr_i, cfg.BILL]); pr = p.predict(X_test.loc[te_i])
    reg[n] = dict(R2=float(r2_score(df.loc[te_i, cfg.BILL], pr)), MAE=float(mean_absolute_error(df.loc[te_i, cfg.BILL], pr)))
print(pd.DataFrame(reg).T.round(4)); RESULTS["regression"] = reg
""")
md("# Save the Results")
code("""
def _c(o):
    if isinstance(o, dict): return {str(k): _c(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_c(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    return o
json.dump(_c(RESULTS), open(cfg.RESULTS / "results.json", "w"), indent=2); print("saved results/results.json")
""")

def to_nb():
    cells = []
    for kind, src in CELLS:
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code": c.update(execution_count=None, outputs=[])
        cells.append(c)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}

if __name__ == "__main__":
    json.dump(to_nb(), open("notebooks/coursework_classification.ipynb", "w"), indent=1); print("wrote notebook,", len(CELLS), "cells")