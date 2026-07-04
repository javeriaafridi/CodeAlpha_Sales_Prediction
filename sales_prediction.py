"""
CodeAlpha - Data Science Internship
Task 4: Sales Prediction using Python

Predicts product sales from advertising spend across TV, Radio and
Newspaper channels, and analyzes which channel drives sales the most.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
OUT_DIR = "outputs"

# ---------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------
df = pd.read_csv("Advertising.csv")
df = df.rename(columns={"Unnamed: 0": "Id"}).drop(columns=["Id"])
print("Dataset shape:", df.shape)
print(df.head())
print("\nSummary stats:\n", df.describe())

# ---------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------
sns.pairplot(df, x_vars=["TV", "Radio", "Newspaper"], y_vars="Sales",
             kind="reg", height=4)
plt.savefig(f"{OUT_DIR}/spend_vs_sales.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig(f"{OUT_DIR}/correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nCorrelation with Sales:\n", df.corr()["Sales"].sort_values(ascending=False))

# ---------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------
X = df.drop(columns=["Sales"])
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. Train & compare models
# ---------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    print(f"\n=== {name} ===")
    print(f"MAE:  {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R2:   {r2:.4f}")

# ---------------------------------------------------------
# 5. Best model diagnostics
# ---------------------------------------------------------
best_name = max(results, key=lambda k: results[k]["R2"])
best_model = models[best_name]
print(f"\nBest model: {best_name} (R2={results[best_name]['R2']:.4f})")

preds = best_model.predict(X_test_scaled)

plt.figure(figsize=(6, 6))
plt.scatter(y_test, preds, alpha=0.7, color="darkorange")
plt.plot([y.min(), y.max()], [y.min(), y.max()], "k--")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title(f"Actual vs Predicted - {best_name}")
plt.savefig(f"{OUT_DIR}/actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.close()

# Linear regression coefficients tell us channel impact directly
lin_model = models["Linear Regression"]
coefs = pd.Series(lin_model.coef_, index=X.columns).sort_values()
plt.figure(figsize=(6, 4))
coefs.plot(kind="barh", color="purple")
plt.title("Advertising Channel Impact on Sales\n(Linear Regression coefficients, standardized)")
plt.savefig(f"{OUT_DIR}/channel_impact.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nAll plots saved to outputs/")
