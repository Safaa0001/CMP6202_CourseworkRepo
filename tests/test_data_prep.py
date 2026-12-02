import numpy as np
import pandas as pd
import pytest
from src.data_prep import normalise_text, audit, clean, add_features
from src import config as cfg

def _toy():
    return pd.DataFrame({
        "Name": ["a", "A", "a", "b", "c", "d"],
        "Age": [30, 30, 32, 40, 50, 60],
        "Gender": ["Male", "Male", "Male", "Female", "Female", "Female"],
        "Blood Type": ["A+", "A+", "A+", "B-", "O+", "AB+"],
        "Medical Condition": ["Flu"] * 6,
        "Date of Admission": pd.to_datetime(["2024-01-01"] * 6),
        "Doctor": ["d1"] * 6,
        "Hospital": ["h1"] * 6,
        "Insurance Provider": ["X"] * 6,
        "Billing Amount": [1000.0, 1000.0, 1000.0, -50.0, 2000.0, 3000.0],
        "Room Number": [101, 101, 102, 103, 104, 105],
        "Admission Type": ["Emergency"] * 6,
        "Discharge Date": pd.to_datetime(["2024-01-03"] * 6),
        "Medication": ["m1"] * 6,
        "Test Results": ["Normal", "Normal", "Abnormal", "Inconclusive", "Normal", "Normal"],
    })

def test_normalise_text_title_cases():
    df = normalise_text(_toy())
    assert df["Name"].iloc[0] == "A"
    assert df["Name"].iloc[1] == "A"

    
def test_audit_counts_problems():
    df = normalise_text(_toy())
    a = audit(df)
    assert a["exact_duplicates"] >= 1
    assert a["negative_bills"] == 1
    assert a["missing_cells"] == 0

def test_clean_removes_duplicates_and_negatives():
    df, log = clean(_toy())
    assert log["exact_duplicates_removed"] >= 1
    assert log["negative_bills_set_missing"] == 1
    assert (df[cfg.BILL].dropna() >= 0).all()

def test_add_features_binary_target():
    df = add_features(_toy())
    assert set(df[cfg.TARGET].unique()).issubset({0, 1})
    assert (df.loc[df[cfg.TARGET_RAW] == "Abnormal", cfg.TARGET] == 1).all()
    assert (df.loc[df[cfg.TARGET_RAW] != "Abnormal", cfg.TARGET] == 0).all()

def test_length_of_stay():
    df = add_features(_toy())
    assert (df["Length of Stay"] == 2).all()