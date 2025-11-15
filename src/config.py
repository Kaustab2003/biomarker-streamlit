import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "data", "patient_lab_results.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "output")
SAMPLE_DATA_AVAILABLE = True

os.makedirs(OUTPUT_PATH, exist_ok=True)
