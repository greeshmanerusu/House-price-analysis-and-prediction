# House Price Analysis and Prediction

A Flask dashboard and regression project built from the Ames Housing dataset. The data contains Ames, Iowa residential sale records from 2006 through 2010. Target values and predictions are historical US dollars; this project is not a current appraisal and does not model Indian housing markets. See [data source and limitations](house-price-prediction/data/DATA_SOURCE.md).

## Features

- Dashboard summaries and a working property estimate form.
- Exploratory charts for price distribution, living area, quality, neighborhood, and numeric correlations.
- Linear Regression and Random Forest evaluation using a fixed 80/20 split (random_state=42).
- MAE, RMSE, R2, actual-vs-predicted plot, test predictions, and Random Forest feature importance.
- Prediction history and input validation, including safe rejection of unknown neighborhoods.
- A step-by-step notebook at `house-price-prediction/notebooks/house_price_analysis.ipynb`.

## Run in VS Code on Windows

From the repository root:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python house-price-prediction/src/train_model.py
python app.py
```

Open `http://127.0.0.1:5000`. The data is bundled at `house-price-prediction/data/ames_housing.csv`. If it is missing, download it with `python house-price-prediction/data/download_dataset.py`, then rerun the training command. The training script writes the model, comparison CSV, and EDA charts to `house-price-prediction/outputs/`; evaluation notes, test predictions, and test cases are in `house-price-prediction/results/`.

To run the notebook, open it in VS Code/Jupyter after installing the packages in `house-price-prediction/requirements.txt`.

## Evaluation and limitations

The current fixed split reports the measured scores in `house-price-prediction/results/evaluation.md`; training regenerates them from the bundled data rather than relying on dashboard constants. MAE is the average absolute error in dollars. RMSE penalizes larger misses. R2 is a unitless score. The training script compares models on the held-out split for this classroom demonstration; repeated selection on the test set can bias the estimate, so stronger studies should use cross-validation on training data and reserve a final test set.

Run `python -m unittest discover -s tests -v` from the repository root for page, chart, prediction, and validation checks. Results and manual scenarios are in `house-price-prediction/results/test_cases.md`.
