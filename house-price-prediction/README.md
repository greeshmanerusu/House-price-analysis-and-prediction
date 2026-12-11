# Ames Housing data and model workspace

This folder contains the data, model training workflow, notebook, and generated evaluation artifacts used by the House Price Analysis and Prediction Flask dashboard in the parent folder. The bundled source is the original 82-column, tab-separated Ames Housing dataset: historical Ames, Iowa residential sales from 2006-2010. Prices are USD and are not current appraisals.

## Train the models

From the repository root:

```powershell
python house-price-prediction/src/preprocess.py
python house-price-prediction/src/train_model.py
python app.py
```

The training command can also be run from this folder as `python src/train_model.py`. It fits Linear Regression and Random Forest pipelines using training-only imputers and one-hot encoding, compares them on a fixed 80/20 split (random_state=42), and saves the Random Forest model and metrics. The dashboard reads the generated comparison rather than hard-coded scores.

## Project contents

- `data/ames_housing.csv`: bundled real historical sales data.
- `data/download_dataset.py`: downloads the matching original tab-separated data if missing.
- `src/preprocess.py`: basic validation and cleaning.
- `src/train_model.py`: documented training entry point.
- `src/predict.py`: validated command-line prediction example.
- `complete_project.py`: training, evaluation, and chart generation implementation.
- `notebooks/house_price_analysis.ipynb`: step-by-step EDA and model comparison.
- `outputs/`: trained model, model comparison, EDA charts, feature importance, prediction history.
- `results/`: evaluation report, held-out predictions, and manual test cases.

See `data/DATA_SOURCE.md` and the parent `README.md` for citation, setup, and limitations. Run `python -m unittest discover -s tests -v` from the repository root to check the dashboard.
