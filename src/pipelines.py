from __future__ import annotations
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from . import config as cfg

def make_preprocessor(scale: bool = False, cat: list | None = None, num: list | None = None) -> ColumnTransformer:
    #Wraps preprocessing steps so all data is handled safely.
    cat = cfg.CAT if cat is None else cat
    num = cfg.NUM if num is None else num
    
    # Preprocessing for numeric columns (fill missing with median, scale if needed)
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale: 
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    # Preprocessing for categorical columns (fill missing, then One-Hot Encode)
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]
    cat_pipe = Pipeline(cat_steps)

    # Combine both pipelines together
    return ColumnTransformer(
        [("num", num_pipe, num), ("cat", cat_pipe, cat)],
        remainder="drop",
    )

def build_pipeline(model, scale: bool = False, k=None, cat=None, num=None) -> Pipeline:
    #Wraps a model with the preprocessing steps.
    steps = [("pre", make_preprocessor(scale, cat=cat, num=num))]
    if k:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps.append(("clf", model))
    return Pipeline(steps)

def model_zoo() -> dict:
    #List of all the models used for testing and training the data.
    return {
        "Baseline": (DummyClassifier(strategy="most_frequent"), False),
        "Naive Bayes": (GaussianNB(), False),
        "Logistic Regression": (LogisticRegression(max_iter=1000), True),
        "KNN": (KNeighborsClassifier(25), True),
        "Decision Tree": (DecisionTreeClassifier(max_depth=3, random_state=cfg.SEED), False),
        "Random Forest": (RandomForestClassifier(random_state=cfg.SEED, n_jobs=1), False),
        "Gradient Boosting": (HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=cfg.SEED), False),
        "SVM": (__import__("sklearn.svm", fromlist=["SVC"]).SVC(probability=True, random_state=cfg.SEED), True),
    }