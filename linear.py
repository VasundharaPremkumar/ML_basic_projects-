'''from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import pandas as pd

# Input dataset
df = pd.DataFrame({'Quantity':[10,20,30,40,50],
                   'Profit':[15,25,36,45,55]})
print(df)

x = df[['Quantity']].values
y = df[['Profit']].values

# Train-test split (80% train, 20% test)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.20, random_state=40
)

# Train model
data = LinearRegression()
data.fit(x_train, y_train)

# Predictions
y_predict = data.predict(x_test)
print("Test Data (X):", x_test)
print("Predicted Profit:", y_predict)

# Evaluation (regression metrics)
print("R² Score:", r2_score(y_test, y_predict))
print("MSE:", mean_squared_error(y_test, y_predict))
print("MAE:", mean_absolute_error(y_test, y_predict))

# Model paramet2ers
print("Slope (coefficient):", data.coef_)
print("Intercept:", data.intercept_)

# Plot
plt.scatter(x, y, color="blue", label="Actual Data")
plt.plot(x, data.predict(x), color="red", label="Regression Line")
plt.xlabel("Quantity")
plt.ylabel("Profit")
plt.legend()
plt.show()
'''
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ------------------------------
# STEP 1: Create a dataset
# ------------------------------
# Earlier you had only 5 rows -> too small for regression accuracy metrics
# Added more rows (10) so that both train and test sets have enough samples
df = pd.DataFrame({
    'Quantity':[5,10,15,20,25,30,35,40,45,50],
    'Profit'  :[8,15,22,25,30,36,42,45,50,55]
})
print("Dataset:\n", df)

# Features (X) and Target (Y)
x = df[['Quantity']].values   # independent variable
y = df[['Profit']].values     # dependent variable

# ------------------------------
# STEP 2: Train-Test Split
# ------------------------------
# test_size=0.3 means 30% test, 70% train
# This ensures we have more than 1 test sample -> avoids NaN R²
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=40
)

# ------------------------------
# STEP 3: Train the Model
# ------------------------------
model = LinearRegression()
model.fit(x_train, y_train)

# ------------------------------
# STEP 4: Predictions
# ------------------------------
y_predict_test = model.predict(x_test)   # predictions on test data
y_predict_full = model.predict(x)        # predictions on full dataset

# ------------------------------
# STEP 5: Evaluation Metrics
# ------------------------------
# R² Score (on test data) - should now work since >1 sample
print("\n--- Accuracy Metrics ---")
print("R² Score (Test Data):", r2_score(y_test, y_predict_test))

# R² Score (on full dataset) - better if dataset is small
print("R² Score (Full Data):", r2_score(y, y_predict_full))

# Error Metrics
print("MSE (Test Data):", mean_squared_error(y_test, y_predict_test))
print("MAE (Test Data):", mean_absolute_error(y_test, y_predict_test))

# ------------------------------
# STEP 6: Model Parameters
# ------------------------------
print("\nSlope (Coefficient):", model.coef_)
print("Intercept:", model.intercept_)

# ------------------------------
# STEP 7: Visualization
# ------------------------------
plt.scatter(x_train, y_train, color='blue', label='Train Data')
plt.scatter(x_test, y_test, color='green', label='Test Data')
plt.plot(x, y_predict_full, color='red', linewidth=2, label='Best Fit Line')
plt.xlabel("Quantity")
plt.ylabel("Profit")
plt.title("Linear Regression Example")
plt.legend()
plt.show()
