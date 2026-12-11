# Prediction and input validation cases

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
