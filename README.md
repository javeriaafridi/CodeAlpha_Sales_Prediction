# CodeAlpha_Sales_Prediction

**CodeAlpha Data Science Internship — Task 4**

## Objective
Predict product sales based on advertising spend across TV, Radio, and Newspaper channels, and analyze which channel drives sales the most.

## Dataset
`Advertising.csv` — 200 records with columns: `TV`, `Radio`, `Newspaper` (advertising spend), `Sales` (target).

## Approach
1. **EDA** — regression plots of each channel's spend against sales, and a correlation heatmap.
2. **Preprocessing** — standardized the three numeric features.
3. **Modeling** — trained and compared 3 regressors:
   - Linear Regression
   - Ridge Regression
   - Random Forest
4. **Evaluation** — MAE, RMSE, R².
5. **Channel impact analysis** — used Linear Regression coefficients (on standardized features) to rank channel effectiveness.

## Results
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 1.461 | 1.782 | 0.899 |
| Ridge Regression | 1.464 | 1.787 | 0.899 |
| **Random Forest** | **0.630** | **0.758** | **0.982** |

**Random Forest** gave the best fit. Correlation with `Sales`: **TV (0.78)** > **Radio (0.58)** > **Newspaper (0.23)** — TV advertising has by far the strongest relationship with sales, followed by radio; newspaper spend has a comparatively weak effect.

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python sales_prediction.py
```
Plots are saved to `outputs/`.

## Files
- `sales_prediction.py` — full pipeline (EDA, preprocessing, training, evaluation, channel impact analysis)
- `Advertising.csv` — dataset
- `outputs/` — generated plots (spend vs sales, correlation heatmap, actual vs predicted, channel impact)

---
*Submitted as part of the CodeAlpha Data Science Internship.*
