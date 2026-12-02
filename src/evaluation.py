#imports 

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import cross_val_predict
from . import config as cfg

# Calculates accuracy, recall, precision, F1, and AUC for a model
def metric_row(name: str, model, X, y) -> dict:
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None
    return {
        "Model": name,
        "Accuracy": accuracy_score(y, pred),
        "Recall": recall_score(y, pred, zero_division=0),
        "Precision": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "AUC": roc_auc_score(y, prob) if prob is not None else np.nan,
    }

# Calculates a 95% confidence interval (how much the score might change if we used different data)
def bootstrap_ci(y_true, y_pred_or_prob, metric_fn, n_boot: int = 1000, alpha: float = 0.05, seed: int = cfg.SEED):
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_pred_or_prob = np.asarray(y_pred_or_prob)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        try:
            vals.append(metric_fn(y_true[idx], y_pred_or_prob[idx]))
        except ValueError:
            continue
    vals = np.array(vals)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))

# Calculates how much a mistake costs the hospital
def expected_cost(y_true, y_pred, c_fn: float = 5.0, c_fp: float = 1.0) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return (c_fn * fn + c_fp * fp) / len(y_true)

# Finds the best probability threshold for predicting "Abnormal" test results, based on F1 score or recall. This is useful for imbalanced datasets where the default threshold of 0.5 may not be optimal.
def oof_threshold(model, X, y, cv, metric: str = "f1") -> tuple[float, float]:
    prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    best_t, best_v = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        pred = (prob >= t).astype(int)
        v = f1_score(y, pred, zero_division=0) if metric == "f1" else recall_score(y, pred, zero_division=0)
        if v > best_v:
            best_t, best_v = float(t), float(v)
    return best_t, best_v

# Runs the statistical tests (Chi-square and Kruskal-Wallis) to see if features matter (feature selection). 
def association_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in cfg.NUM:
        if c not in df.columns: continue
        a = df.loc[df[cfg.TARGET] == 0, c].dropna()
        b = df.loc[df[cfg.TARGET] == 1, c].dropna()
        if len(a) > 0 and len(b) > 0:
            stat, p = kruskal(a, b)
            rows.append({"feature": c, "type": "numeric", "statistic": stat, "p_value": p, "cramers_v": np.nan})
    for c in cfg.CAT:
        if c not in df.columns: continue
        ct = pd.crosstab(df[c], df[cfg.TARGET])
        if ct.shape[0] < 2 or ct.shape[1] < 2: continue
        stat, p, dof, _ = chi2_contingency(ct)
        n = ct.values.sum()
        v = np.sqrt(stat / (n * (min(ct.shape) - 1))) if min(ct.shape) > 1 else np.nan
        rows.append({"feature": c, "type": "categorical", "statistic": stat, "p_value": p, "cramers_v": v})
    out = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    out["p_bonferroni"] = np.minimum(out["p_value"] * len(out), 1.0)
    return out