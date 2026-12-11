from pathlib import Path
import json
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
RESULTS_DIR = ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset...")

data_path = DATA_DIR / "ames_housing.csv"
if not data_path.exists():
    raise FileNotFoundError("Ames dataset missing. Run data/download_dataset.py first.")
df = pd.read_csv(data_path, sep="\t")

print("Dataset shape:", df.shape)
print("Dataset loaded successfully!")

df = df.drop(columns=["Order", "PID"], errors="ignore")
df = df.drop_duplicates().dropna(subset=["SalePrice"])
df = df[(df["SalePrice"] > 0) & (df["Gr Liv Area"] > 0)].copy()

# Keep the training schema aligned with the fields exposed by the Flask form.
FEATURE_COLUMNS = ["Gr Liv Area", "Overall Qual", "Year Built", "Total Bsmt SF",
                   "Garage Cars", "Bedroom AbvGr", "Full Bath", "Neighborhood"]
X = df[FEATURE_COLUMNS]
y = df["SalePrice"]

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    )
}

results = {}
fitted_models = {}
test_predictions = {}
best_model = None
best_score = -float("inf")
best_name = ""

for name, model in models.items():
    print("\nTraining", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    train_r2 = r2_score(y_train, pipeline.predict(X_train))
    predictions = pipeline.predict(X_test)
    fitted_models[name] = pipeline
    test_predictions[name] = predictions

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results[name] = {
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2,
        "Train R2": train_r2
    }

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    if r2 > best_score:
        best_score = r2
        best_model = pipeline
        best_name = name

joblib.dump(best_model, OUTPUT_DIR / "best_house_price_model.pkl")

comparison = pd.DataFrame(results).T
comparison.index.name = "Model"
comparison.to_csv(OUTPUT_DIR / "model_comparison.csv")
best_predictions = test_predictions[best_name]
pd.DataFrame({"actual_price_usd": y_test.to_numpy(),
              "predicted_price_usd": best_predictions,
              "absolute_error_usd": np.abs(y_test.to_numpy() - best_predictions)}).to_csv(
                  RESULTS_DIR / "test_predictions.csv", index=False)
report = {
    "dataset": "Ames Housing, Ames Iowa historical sales (2006-2010)",
    "rows_after_cleaning": int(len(df)), "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)), "split": "80/20 train/test split; random_state=42",
    "target": "SalePrice (USD)", "features": FEATURE_COLUMNS, "selected_model": best_name,
    "selection_metric": "highest held-out test R2 (coursework comparison)",
    "metrics": {name: {"MAE_USD": round(float(values["MAE"]), 2),
                        "RMSE_USD": round(float(values["RMSE"]), 2),
                        "R2": round(float(values["R2 Score"]), 4),
                        "Train_R2": round(float(values["Train R2"]), 4)}
                for name, values in results.items()}
}
(RESULTS_DIR / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
with open(RESULTS_DIR / "evaluation.md", "w", encoding="utf-8") as f:
    f.write("# Model evaluation\n\n")
    f.write(f"Dataset: **{report['dataset']}**. Target: historical sale price in USD.\n\n")
    f.write("Model inputs: living area, overall quality, year built, basement area, garage capacity, bedrooms, full bathrooms, and neighborhood. These match the prediction form; no hidden sample-house attributes are used.\n\n")
    f.write(f"After removing duplicate rows and records without a positive sale price or living area, {len(df):,} records remain. An 80/20 split (random_state=42) produced {len(X_train):,} training and {len(X_test):,} test records.\n\n")
    f.write("## Held-out comparison\n\n| Model | MAE (USD) | RMSE (USD) | Test R2 | Train R2 |\n|---|---:|---:|---:|---:|\n")
    for name, values in report["metrics"].items():
        f.write(f"| {name} | ${values['MAE_USD']:,.2f} | ${values['RMSE_USD']:,.2f} | {values['R2']:.4f} | {values['Train_R2']:.4f} |\n")
    f.write(f"\nSelected model: **{best_name}** (highest test R2 in this coursework comparison). Selecting on the test set can bias the estimate; use cross-validation on training data and reserve a final test set for a stronger study.\n\n")
    gap = report["metrics"]["Random Forest"]["Train_R2"] - report["metrics"]["Random Forest"]["R2"]
    f.write(f"The Random Forest train-to-test R2 gap is {gap:.4f}, which suggests some overfitting and weaker performance on unseen data. Train and test R2 are shown side by side to help identify overfitting. Missing predictor values are imputed inside training pipelines; duplicate rows and invalid target/living-area rows are removed. The highest recorded price is ${df['SalePrice'].max():,.0f}; the notebook lists the highest prices and smallest living areas for review. High-price records are retained rather than dropped only for being expensive.\n\n")
    f.write("## Findings from this dataset\n\n")
    f.write(f"- Living area and sale price have a Pearson correlation of {df['Gr Liv Area'].corr(df['SalePrice']):.2f}.\n")
    qmed = df.groupby("Overall Qual")["SalePrice"].median()
    f.write(f"- Median sale price rises from ${qmed.iloc[0]:,.0f} at quality {qmed.index[0]} to ${qmed.iloc[-1]:,.0f} at quality {qmed.index[-1]}.\n")
    nmed = df.groupby("Neighborhood")["SalePrice"].median().sort_values()
    f.write(f"- Neighborhood median prices range from ${nmed.iloc[0]:,.0f} ({nmed.index[0]}) to ${nmed.iloc[-1]:,.0f} ({nmed.index[-1]}).\n")
    f.write("- These describe historical Ames, Iowa sales and should not be generalized to other locations or current markets.\n\n")
    f.write("## Application validation\n\nRun `python -m unittest discover -s tests -v` to exercise the Flask routes and prediction input checks. Recorded case-by-case outcomes are in `house-price-prediction/results/test_cases.md`.\n\n")
    test_cases_path = RESULTS_DIR / "test_cases.md"
    if test_cases_path.exists():
        f.write(test_cases_path.read_text(encoding="utf-8").replace("# Prediction and input validation cases", "### Prediction and input validation cases", 1))
        f.write("\n\n")
    f.write("## Reproduce\n\nFrom the repository root, run `python house-price-prediction/src/train_model.py`. The split uses random_state=42.\n")

df.to_csv(DATA_DIR / "cleaned_housing.csv", index=False)

print("\nGenerating graphs...")

plt.figure(figsize=(8, 5))
sns.histplot(y, kde=True)
plt.title("House Price Distribution")
plt.xlabel("Sale Price")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "price_distribution.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.scatterplot(x=df["Gr Liv Area"], y=y)
plt.title("Living Area vs House Price")
plt.xlabel("Living Area")
plt.ylabel("Sale Price")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "area_vs_price.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(x=df["Overall Qual"], y=y)
plt.title("Overall Quality vs House Price")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "quality_vs_price.png")
plt.close()

plt.figure(figsize=(12, 8))
sns.heatmap(df.select_dtypes(include=np.number).corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
plt.close()

plt.figure(figsize=(7, 5))
plt.scatter(y_test, best_predictions, alpha=.55, color="#159c80")
low = min(float(y_test.min()), float(best_predictions.min()))
high = max(float(y_test.max()), float(best_predictions.max()))
plt.plot([low, high], [low, high], "--", color="#263849")
plt.xlabel("Actual sale price (USD)")
plt.ylabel("Predicted sale price (USD)")
plt.title(f"Actual vs predicted: {best_name}")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
plt.close()

rf = fitted_models["Random Forest"]
feature_names = rf.named_steps["preprocessor"].get_feature_names_out()
importance = pd.Series(rf.named_steps["model"].feature_importances_, index=feature_names)
importance = importance.sort_values(ascending=False).head(15).sort_values()
importance.rename_axis("feature").rename("importance").to_csv(OUTPUT_DIR / "feature_importance.csv")
plt.figure(figsize=(8, 6))
importance.plot(kind="barh", color="#159c80")
plt.xlabel("Random Forest feature importance")
plt.title("Top 15 feature importances")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
plt.close()

print("\n========== MODEL COMPARISON ==========")
print(pd.DataFrame(results).T)

print("\nBEST MODEL:", best_name)
print(f"Model saved: {OUTPUT_DIR / 'best_house_price_model.pkl'}")
print("Graphs saved in outputs folder")
print("\nPROJECT COMPLETED SUCCESSFULLY!")
