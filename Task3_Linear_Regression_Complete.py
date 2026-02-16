
# ===============================================
# Task 3: Linear Regression (Simple + Multiple)
# Dataset: Housing.csv
# Tools Used: Pandas, Scikit-learn, Matplotlib
# ===============================================

# Importing required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------
# 1. Load the Dataset
# ------------------------------------------------
# Make sure Housing.csv is in the same folder as this script
df = pd.read_csv("Housing.csv")

# ------------------------------------------------
# 2. Data Preprocessing
# ------------------------------------------------
# Convert categorical columns into numerical using one-hot encoding
df = pd.get_dummies(df, drop_first=True)

# Define target variable (Price)
y = df["price"]

# ------------------------------------------------
# 3. SIMPLE LINEAR REGRESSION
# ------------------------------------------------
# Using only one feature: area
X_simple = df[["area"]]

# Splitting dataset into training and testing sets
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_simple, y, test_size=0.2, random_state=42
)

# Create and train model
model_simple = LinearRegression()
model_simple.fit(X_train_s, y_train_s)

# Predictions
y_pred_s = model_simple.predict(X_test_s)

# Evaluation Metrics
mae_s = mean_absolute_error(y_test_s, y_pred_s)
mse_s = mean_squared_error(y_test_s, y_pred_s)
r2_s = r2_score(y_test_s, y_pred_s)

print("----- Simple Linear Regression -----")
print("MAE:", mae_s)
print("MSE:", mse_s)
print("R2 Score:", r2_s)

# Plot regression line
plt.scatter(X_test_s, y_test_s)
plt.plot(X_test_s, y_pred_s)
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Simple Linear Regression (Area vs Price)")
plt.show()

# ------------------------------------------------
# 4. MULTIPLE LINEAR REGRESSION
# ------------------------------------------------
# Using all features except price
X_multiple = df.drop("price", axis=1)

# Train-test split
X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_multiple, y, test_size=0.2, random_state=42
)

# Create and train model
model_multiple = LinearRegression()
model_multiple.fit(X_train_m, y_train_m)

# Predictions
y_pred_m = model_multiple.predict(X_test_m)

# Evaluation Metrics
mae_m = mean_absolute_error(y_test_m, y_pred_m)
mse_m = mean_squared_error(y_test_m, y_pred_m)
r2_m = r2_score(y_test_m, y_pred_m)

print("\n----- Multiple Linear Regression -----")
print("MAE:", mae_m)
print("MSE:", mse_m)
print("R2 Score:", r2_m)

# ------------------------------------------------
# 5. Coefficient Interpretation
# ------------------------------------------------
# Intercept
print("\nIntercept:", model_multiple.intercept_)

# Coefficients
coefficients = pd.DataFrame({
    "Feature": X_multiple.columns,
    "Coefficient": model_multiple.coef_
})

print("\nFeature Coefficients:")
print(coefficients)

print("\nTask 3 Completed Successfully!")
