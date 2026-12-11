"""Validate and clean the bundled De Cock Ames Housing records."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ames_housing.csv"
REQUIRED = ["Gr Liv Area", "SalePrice", "Neighborhood", "Overall Qual", "Year Built"]

def load_and_clean_data(path=DATA_PATH):
    """Load tab-separated Ames records and remove duplicates/invalid targets.

    Missing predictor values are retained and imputed by the training pipeline.
    High prices are retained for review rather than discarded as outliers.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("Ames dataset missing. Run data/download_dataset.py first.")
    df = pd.read_csv(path, sep="\t")
    missing = [column for column in REQUIRED if column not in df.columns]
    if missing:
        raise ValueError(f"Expected the De Cock Ames tab-separated dataset; missing columns: {missing}")
    df = df.drop(columns=["Order", "PID"], errors="ignore").drop_duplicates()
    for column in ("Gr Liv Area", "SalePrice"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["Gr Liv Area", "SalePrice"])
    df = df[(df["Gr Liv Area"] > 0) & (df["SalePrice"] > 0)].copy()
    return df.reset_index(drop=True)

if __name__ == "__main__":
    cleaned = load_and_clean_data()
    output = ROOT / "data" / "cleaned_housing.csv"
    cleaned.to_csv(output, index=False)
    print(f"Rows after basic validation: {len(cleaned):,}")
    print(f"Saved: {output}")
