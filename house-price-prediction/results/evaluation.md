# Model evaluation

Dataset: **Ames Housing, Ames Iowa historical sales (2006-2010)**. Target: historical sale price in USD.

Model inputs: living area, overall quality, year built, basement area, garage capacity, bedrooms, full bathrooms, and neighborhood. These match the prediction form; no hidden sample-house attributes are used.

After removing duplicate rows and records without a positive sale price or living area, 2,930 records remain. An 80/20 split (random_state=42) produced 2,344 training and 586 test records.

## Held-out comparison

| Model | MAE (USD) | RMSE (USD) | Test R2 | Train R2 |
|---|---:|---:|---:|---:|
| Linear Regression | $21,900.01 | $35,961.93 | 0.8387 | 0.8221 |
| Random Forest | $18,030.02 | $29,829.12 | 0.8890 | 0.9812 |

Selected model: **Random Forest** (highest test R2 in this coursework comparison). Selecting on the test set can bias the estimate; use cross-validation on training data and reserve a final test set for a stronger study.

The Random Forest train-to-test R2 gap is 0.0922, which suggests some overfitting and weaker performance on unseen data. Train and test R2 are shown side by side to help identify overfitting. Missing predictor values are imputed inside training pipelines; duplicate rows and invalid target/living-area rows are removed. The highest recorded price is $755,000; the notebook lists the highest prices and smallest living areas for review. High-price records are retained rather than dropped only for being expensive.

## Findings from this dataset

- Living area and sale price have a Pearson correlation of 0.71.
- Median sale price rises from $50,150 at quality 1 to $451,950 at quality 10.
- Neighborhood median prices range from $88,250 (MeadowV) to $319,000 (StoneBr).
- These describe historical Ames, Iowa sales and should not be generalized to other locations or current markets.

## Application validation

Run `python -m unittest discover -s tests -v` to exercise the Flask routes and prediction input checks. Recorded case-by-case outcomes are in `house-price-prediction/results/test_cases.md`.

### Prediction and input validation cases

These checks exercise the Flask `POST /predict` endpoint and training artifacts. Results below were checked against the current bundled Ames model in the Flask test client. Prices are historical USD estimates.

| ID | Input or scenario | Expected behavior | Result |
|---|---|---|---|
| TC_01 | 1,200 sq ft, 2 bedrooms, 2 bathrooms, quality 6, year 2000, 2-car garage, NAmes | Return a finite numeric price estimate | Pass |
| TC_02 | Negative living area | HTTP 400 with a clear validation message; no estimate | Pass |
| TC_03 | Quality 11 | HTTP 400 with a clear validation message; no estimate | Pass |
| TC_04 | Neighborhood not in the dataset | HTTP 400 with a clear validation message; app remains available | Pass |
| TC_05 | Trained model file missing | HTTP 503 with `python house-price-prediction/src/train_model.py` training guidance | Pass |
| TC_06 | Ames dataset missing | App startup explains the dataset download command | Not simulated (file present) |
| TC_07 | Construction year after the dataset range | HTTP 400 explaining the supported historical year range | Pass |
| TC_08 | Text instead of a numeric area | HTTP 400 with a clear numeric input error; no estimate | Pass |
| TC_09 | Extreme living area (100,000 sq ft) | HTTP 400 with the supported area range; no estimate | Pass |

Re-run training with `python house-price-prediction/src/train_model.py`. It regenerates `outputs/model_comparison.csv`, `results/test_predictions.csv`, EDA charts, the actual-vs-predicted chart, and feature importance. The fixed 80/20 split uses random_state=42.


## Reproduce

From the repository root, run `python house-price-prediction/src/train_model.py`. The split uses random_state=42.
