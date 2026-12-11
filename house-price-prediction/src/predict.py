"""Predict a historical Ames sale price using the trained Random Forest model."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ames_housing.csv"
MODEL_PATH = ROOT / "outputs" / "best_house_price_model.pkl"

def predict_price(area, quality, year, basement, garage, bedrooms, bathrooms, neighborhood):
    if not DATA_PATH.exists():
        raise FileNotFoundError("Ames data missing. Run data/download_dataset.py first.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model missing. Run src/train_model.py first.")
    df = pd.read_csv(DATA_PATH, sep="\t")
    numeric = {"area": float(area), "quality": int(quality), "year": int(year),
               "basement": float(basement), "garage": int(garage),
               "bedrooms": int(bedrooms), "bathrooms": int(bathrooms)}
    if not 300 <= numeric["area"] <= 6000: raise ValueError("Living area must be between 300 and 6000 sq ft.")
    if not 1 <= numeric["quality"] <= 10: raise ValueError("Quality must be between 1 and 10.")
    if not int(df["Year Built"].min()) <= numeric["year"] <= int(df["Year Built"].max()):
        raise ValueError(f"Year must be between {int(df['Year Built'].min())} and {int(df['Year Built'].max())} for this dataset.")
    if not 0 <= numeric["basement"] <= 3000: raise ValueError("Basement area must be between 0 and 3000.")
    if not 0 <= numeric["garage"] <= 5: raise ValueError("Garage capacity must be between 0 and 5.")
    if not 0 <= numeric["bedrooms"] <= 8: raise ValueError("Bedrooms must be between 0 and 8.")
    if not 0 <= numeric["bathrooms"] <= 5: raise ValueError("Bathrooms must be between 0 and 5.")
    allowed = set(df["Neighborhood"].dropna().astype(str))
    if neighborhood not in allowed: raise ValueError("Select a neighborhood present in the Ames dataset.")
    features = df.drop(columns=["Order", "PID", "SalePrice"], errors="ignore")
    house = features.iloc[[0]].copy()
    house["Gr Liv Area"] = numeric["area"]
    house["Overall Qual"] = numeric["quality"]
    house["Year Built"] = numeric["year"]
    house["Total Bsmt SF"] = numeric["basement"]
    house["Garage Cars"] = numeric["garage"]
    house["Bedroom AbvGr"] = numeric["bedrooms"]
    house["Full Bath"] = numeric["bathrooms"]
    house["Neighborhood"] = neighborhood
    return float(joblib.load(MODEL_PATH).predict(house)[0])

if __name__ == "__main__":
    print(f"Example estimate: ${predict_price(1200, 6, 2000, 700, 2, 2, 2, 'NAmes'):,.0f} (historical USD)")
