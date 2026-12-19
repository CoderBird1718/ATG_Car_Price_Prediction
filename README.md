# ATG_Car_Price_Prediction

Predicts a car's price from its specifications (engine size, weight, brand and more) and shows which features drive price. Built for the AI Tech Gen Technologies Data Science internship (Task 3).

## Dataset
Kaggle "Car Price Prediction" (`CarPrice_Assignment.csv`, 205 cars, 26 columns, price range about 5,100 to 45,400, average about 13,300). Included in `data/`.

## Approach
1. Cleaning: drop the ID column and duplicates, check missing values (none found).
2. Feature engineering: extract `brand` from the car name (fixing typos such as maxda to mazda), add `power_to_weight` and `avg_mpg`.
3. Preprocessing in a pipeline: scale numeric columns, one-hot encode categorical columns.
4. Models compared with 5-fold cross-validation on the training set, then scored once on a 20% test set: Linear Regression, Ridge, Random Forest, Gradient Boosting.
5. Metrics: R2, MAE, RMSE. Explainability: permutation importance.

## Results

| Model | CV R2 | Test R2 | MAE | RMSE |
|---|---|---|---|---|
| Ridge | 0.8961 | 0.8957 | 1966.5 | 2868.9 |
| Random Forest | 0.8871 | 0.9591 | 1267.2 | 1796.5 |
| Gradient Boosting | 0.8771 | 0.9373 | 1617.6 | 2224.7 |
| Linear Regression | 0.8526 | 0.9060 | 1818.8 | 2724.6 |

Ridge has the best cross-validation score, which is what the script uses to pick the model. Random Forest scores highest on this one 41-car test split. With only 205 cars the test score is noisy, so the cross-validation column is the more reliable guide, and all four models are within a similar range.

![EDA](reports/eda.png)
![Actual vs predicted](reports/actual_vs_predicted.png)
![Feature importance](reports/feature_importance.png)

## Insights
- Engine size is by far the strongest price driver (permutation importance 0.32, about five times the next feature).
- Brand is second (0.064), then curb weight (0.058) and car length (0.031): the make of the car matters beyond its raw specifications.
- Horsepower does not appear on its own because it moves together with engine size, so the model gets the same information from engine size.
- Models are off by roughly 1,300 to 2,000 in price on average (MAE), about 10-15% of the average price.

## Limitations
Only 205 cars, so results vary with the train/test split; a larger dataset would give more stable estimates.

## Run it
```bash
pip install -r requirements.txt
python src/train.py
```
Outputs (metrics, charts, saved model) are written to `reports/`.

## Tech
Python, pandas, NumPy, scikit-learn, matplotlib.
