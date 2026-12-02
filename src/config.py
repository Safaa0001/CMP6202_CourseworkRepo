from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"

PROCESSED = DATA / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
NOTEBOOKS = ROOT / "notebooks"

for _p in (RAW, PROCESSED, FIGURES, RESULTS, NOTEBOOKS):
    _p.mkdir(parents=True, exist_ok=True)

# ---- REPRODUCIBILITY ----
SEED = 42

# ---- COLUMN NAMES  ----
TARGET = "Abnormal"
TARGET_RAW = "Test Results"
BILL = "Billing Amount"

ID_COLS = ["Name", "Doctor", "Hospital"]
DATE_COLS = ["Date of Admission", "Discharge Date"]
#numerical
NUM = ["Age", "Billing Amount", "Room Number", "Length of Stay",
       "Admit Year", "Admit Month", "Admit Weekday"]
#categorical
CAT = ["Gender", "Blood Type", "Medical Condition",
       "Insurance Provider", "Admission Type", "Medication"]

FEATURES = NUM + CAT


