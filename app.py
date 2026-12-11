import os
import json
import joblib
import pandas as pd
from pathlib import Path
from flask import send_from_directory, abort
from datetime import datetime
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

ROOT = Path(__file__).resolve().parent
PROJECT_DIR = ROOT / "house-price-prediction"
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "best_house_price_model.pkl"
DATA_PATH = PROJECT_DIR / "data" / "ames_housing.csv"
HISTORY_PATH = ROOT / "outputs" / "prediction_history.json"

if not DATA_PATH.exists():
    raise FileNotFoundError("Ames data missing. Run python house-price-prediction/data/download_dataset.py.")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
df = pd.read_csv(DATA_PATH, sep="\t")
comparison = pd.read_csv(OUTPUT_DIR / "model_comparison.csv", index_col=0)
best_name = str(comparison["R2 Score"].idxmax())
model_metrics = comparison.loc[best_name].to_dict()
ALLOWED_CHARTS = {"price_distribution.png", "area_vs_price.png", "quality_vs_price.png",
                  "correlation_heatmap.png", "actual_vs_predicted.png", "feature_importance.png"}

X = df.drop(columns=["Order", "PID", "SalePrice"], errors="ignore")
neighborhoods = sorted(df["Neighborhood"].dropna().unique().tolist())

def get_history():
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return []
    return []

@app.route("/")
@app.route("/home")
def home():
    return render_template("home.html", page="home", stats={"total": len(df), "r2": float(model_metrics["R2 Score"])})

@app.route("/dashboard")
def dashboard():
    stats = {
        "total": len(df),
        "average": round(df["SalePrice"].mean()),
        "median": round(df["SalePrice"].median()),
        "highest": round(df["SalePrice"].max()),
        "lowest": round(df["SalePrice"].min()),
        "model_name": best_name,
        "mae": float(model_metrics["MAE"]),
        "rmse": float(model_metrics["RMSE"]),
        "r2": float(model_metrics["R2 Score"])
    }
    return render_template("dashboard.html", page="dashboard", stats=stats)

@app.route("/predict", methods=["GET"])
def predict_page():
    return render_template("predict.html", page="predict",
                           neighborhoods=neighborhoods)

@app.route("/predict", methods=["POST"])
def make_prediction():
    try:
        if model is None:
            return jsonify({"success": False, "error": "Trained model is missing. Run python house-price-prediction/src/train_model.py."}), 503
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValueError("Send property details as a JSON object.")

        area = float(data["area"])
        quality = int(data["quality"])
        year = int(data["year"])
        basement = float(data["basement"])
        garage = int(data["garage"])
        bedrooms = int(data["bedrooms"])
        bathrooms = int(data["bathrooms"])
        neighborhood = data["neighborhood"]

        if not 300 <= area <= 6000:
            raise ValueError("Living area must be between 300 and 6000.")
        if not 1 <= quality <= 10:
            raise ValueError("Quality must be between 1 and 10.")
        if not 1872 <= year <= int(df["Year Built"].max()):
            raise ValueError(f"Enter a construction year between 1872 and {int(df['Year Built'].max())} for this historical dataset.")
        if not 0 <= basement <= 3000:
            raise ValueError("Basement area must be between 0 and 3000.")
        if not 0 <= garage <= 5:
            raise ValueError("Garage capacity must be between 0 and 5.")
        if not 0 <= bedrooms <= 8:
            raise ValueError("Bedrooms must be between 0 and 8.")
        if not 0 <= bathrooms <= 5:
            raise ValueError("Bathrooms must be between 0 and 5.")
        if neighborhood not in neighborhoods:
            raise ValueError("Select a valid neighborhood.")

        # Use a real dataset row as a baseline for remaining features.
        house = X.iloc[[0]].copy()
        house["Gr Liv Area"] = area
        house["Overall Qual"] = quality
        house["Year Built"] = year
        house["Total Bsmt SF"] = basement
        house["Garage Cars"] = garage
        house["Bedroom AbvGr"] = bedrooms
        house["Full Bath"] = bathrooms
        house["Neighborhood"] = neighborhood

        prediction = float(model.predict(house)[0])

        record = {
            "date": datetime.now().strftime("%d-%m-%Y %H:%M"),
            "neighborhood": neighborhood,
            "area": area,
            "quality": quality,
            "prediction": round(prediction, 2)
        }

        records = get_history()
        records.insert(0, record)

        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(records[:100], f, indent=4)

        return jsonify({"success": True, "prediction": round(prediction, 2)})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route("/analytics")
def analytics():
    qualities = sorted(df["Overall Qual"].dropna().unique().tolist())
    neighborhood_prices = df.groupby("Neighborhood")["SalePrice"].median().sort_values(ascending=False).head(12)
    importance_path = OUTPUT_DIR / "feature_importance.csv"
    importances = pd.read_csv(importance_path).sort_values("importance", ascending=False).head(10).to_dict("records") if importance_path.exists() else []
    return render_template(
        "analytics.html",
        page="analytics",
        prices=df["SalePrice"].tolist(),
        areas=df["Gr Liv Area"].tolist(),
        qualities=qualities,
        quality_prices=[
            round(df.loc[df["Overall Qual"] == q, "SalePrice"].mean())
            for q in qualities
        ],
        neighborhood_labels=neighborhood_prices.index.tolist(),
        neighborhood_medians=neighborhood_prices.round().astype(int).tolist(),
        importances=importances,
        model_metrics=model_metrics,
        model_name=best_name
    )


@app.route("/charts/<path:filename>")
def chart_file(filename):
    if filename not in ALLOWED_CHARTS:
        abort(404)
    return send_from_directory(OUTPUT_DIR, filename)

@app.route("/properties")
def properties():
    records = df.sample(min(100, len(df)), random_state=42)
    return render_template(
        "properties.html",
        page="properties",
        properties=records[
            ["Neighborhood", "Gr Liv Area", "Bedroom AbvGr",
             "Overall Qual", "Year Built", "SalePrice"]
        ].to_dict("records")
    )

@app.route("/history")
def history_page():
    return render_template(
        "history.html",
        page="history",
        records=get_history()
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
