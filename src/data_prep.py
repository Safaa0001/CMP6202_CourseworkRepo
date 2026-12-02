#data loading, auditing, cleaning and feature engineering (prep = preprocessign)


from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .import config as cfg

RAW_FILE = cfg.RAW / "healthcare_dataset.csv"
TEXT_COLS = ["Name", "Doctor", "Gender", "Hospital","Blood Type", "Medical Condition", "Insurance Provider", "Admission Type", "Medication", "Test Results"]

#loads the raw data from the csv file and returns a pandas dataframe
def load_raw() -> pd.DataFrame:
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Raw data file not found at {RAW_FILE}, "
                                "Download from Kaggle and place it in the data/raw folder" )
    return pd.read_csv(RAW_FILE)

#fixed capitalisation of text columns
def normalise_text(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in TEXT_COLS:
        if c in out.columns:
            out[c] = out[c].astype(str).str.strip().str.title()
    return out


#scans the datase tot find duplicates, missing values and outliers
def audit(raw:pd.DataFrame) -> pd.DataFrame:
    n=len(raw)
    exact_duplicates=int(raw.duplicated().sum())
    cols_ex_age=[c for c in raw.columns if c !="Age"]

    near_dup_pairs=int(raw.duplicated(subset=cols_ex_age, keep=False).sum()//2)

    negative_bills = int((raw[cfg.BILL]<0).sum())
    missing = int(raw.isna().sum().sum())

    id_distinct={c:raw[c].nunique() for c in cfg.ID_COLS if c in raw.columns}

    if "Date of Admission" in raw.columns and "Discharge Date" in raw.columns:
        # los is length of stay  
        los = (pd.to_datetime(raw["Discharge Date"], errors="coerce") - pd.to_datetime(raw["Date of Admission"], errors="coerce")).dt.days
        los_range =(int(los.min()), int(los.max()))
    else:
        los_range = (None, None)    

    return{
        "n_ rows": n,
        "n_columns": raw.shape[1],
        "missing_cells": missing,
        "exact_duplicates": exact_duplicates,
        "near_duplicate_pairs": near_dup_pairs,
        "negative_bills": negative_bills,
        "id_distinct_values": id_distinct,
        "length_of_stay_range": los_range
    }

def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Applies the fixes based on what we found in the audit."""
    log = {}
    
    # First, fix the weird capitalisation using the function above
    df = normalise_text(raw)
    
    # FIX 1: Fix negative bills FIRST (before dropping duplicates)
    # Find how many there are
    neg = int((df[cfg.BILL] < 0).sum())
    # Replace the negative numbers with NaN (Not a Number / missing value).
    df.loc[df[cfg.BILL] < 0, cfg.BILL] = np.nan
    log["negative_bills_set_missing"] = neg
    
    # FIX 2: Drop exact duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log["exact_duplicates_removed"] = before - len(df)
    
    # FIX 3: Drop near-duplicates (ignoring Age)
    cols_ex_age = [c for c in df.columns if c != "Age"]
    before = len(df)
    # keep="first" means we keep the first occurrence and delete the rest
    df = df.drop_duplicates(subset=cols_ex_age, keep="first").reset_index(drop=True)
    log["near_duplicates_removed"] = before - len(df)
    
    log["rows_after_cleaning"] = len(df)
    return df, log


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "Date of Admission" in out.columns and "Discharge Date" in out.columns:
        adm = pd.to_datetime(out["Date of Admission"])
        dis = pd.to_datetime(out["Discharge Date"])

        out["Length of Stay"] = (dis - adm).dt.days
        out["Admit Year"] = adm.dt.year
        out["Admit Month"] = adm.dt.month  
        out["Admit Weekday"] = adm.dt.weekday

    if cfg.TARGET_RAW in out.columns:
        out[cfg.TARGET] = (out[cfg.TARGET_RAW].astype(str).str.strip().str.title() == "Abnormal").astype(int)

        return out

# splittingthe data into train, validation and test sets (x, y)
def split(df: pd.DataFrame):
    x = df[cfg.FEATURES].copy()

    y = df[cfg.TARGET].copy()

    return train_test_split(x, y, test_size=0.2, stratify=y, random_state=cfg.SEED)
# stratify y ensures 33.5% abnormal rate is identical in both  training and testing sets. 
# 80:20 split
# random state of 42ensures reproducibility of the split 