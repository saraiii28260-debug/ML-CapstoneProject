"""Download the raw California Housing CSV into data/ if it is not there yet.

Used when the repo is opened in a fresh environment (e.g. Google Colab) that does not
already contain data/housing_raw.csv.
"""
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "housing_raw.csv"

if TARGET.exists():
    print(f"Already present: {TARGET}")
else:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading to {TARGET} ...")
    urlretrieve(URL, TARGET)
    print("Done.")
