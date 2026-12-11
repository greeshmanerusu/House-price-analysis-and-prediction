# Dataset source and limitations

## Dataset

This project uses the De Cock Ames Housing dataset: 2,930 residential sale records from Ames, Iowa, collected between 2006 and 2010. The bundled `ames_housing.csv` is the original tab-delimited, 82-column style, including `Gr Liv Area` and `SalePrice` fields.

## Citation

De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3). https://doi.org/10.1080/10691898.2011.11889627

The download helper retrieves the original file from the paper's hosting site: https://jse.amstat.org/v19n3/decock/AmesHousing.txt

## Limitations

- The geography is Ames, Iowa; results do not represent Chennai, Bangalore, Hyderabad, or other markets.
- Sales occurred from 2006 to 2010, so prices and predictions are historical USD values, not current estimates.
- The target is recorded sale price, not assessed value or a current listing price.
- The project is for learning data analysis and regression; predictions are not property appraisals.
- Missing predictor values are imputed in the training pipeline. Duplicate and invalid-target/living-area records are removed. High-price sales are retained.
- Verify the source terms and cite De Cock (2011) when redistributing the raw data.
