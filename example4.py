"""
BOOTSTRAP & BAGGING EXPLANATION DEMO - Part 2
---------------------------------------------
- Bagging: Combine multiple decision trees trained on bootstrap samples
- Demonstrates variance reduction compared to a single tree
"""

import numpy as np  # Numerical operations
import matplotlib.pyplot as plt  # Plotting
from sklearn.tree import DecisionTreeRegressor  # Decision tree regressor
from sklearn.metrics import mean_squared_error  # Compute error of regression

# ---------------------------
# Part 2 — Bagging (Bootstrap Aggregating)
# ---------------------------
print("\n=== BAGGING DEMO ===")  # Header for bagging demo

# Create a noisy dataset: y = x^2 + noise
np.random.seed(42)  # For reproducibility
X = np.linspace(-3, 3, 80).reshape(-1, 1)  # 80 points between -3 and 3 as features
y = X[:, 0] ** 2 + np.random.normal(0, 1, size=80)  # Quadratic function with Gaussian noise

# ---------------------------
# Train a single decision tree (high variance)
# ---------------------------
tree = DecisionTreeRegressor(max_depth=3)  # Single tree with max depth 3
tree.fit(X, y)  # Fit tree to full dataset
y_pred_tree = tree.predict(X)  # Predict on full dataset
mse_tree = mean_squared_error(y, y_pred_tree)  # Compute MSE of single tree

# ---------------------------
# Bagging: Train multiple trees on bootstrap samples
# ---------------------------
n_estimators = 30  # Number of trees in ensemble
trees = []  # To store trained trees
preds = []  # To store predictions from each tree

for _ in range(n_estimators):  # Loop over number of trees
    indices = np.random.choice(range(len(X)), size=len(X), replace=True)  # Bootstrap sample indices
    X_sample = X[indices]  # Sample features
    y_sample = y[indices]  # Sample targets
    model = DecisionTreeRegressor(max_depth=3)  # New decision tree
    model.fit(X_sample, y_sample)  # Train tree on bootstrap sample
    trees.append(model)  # Store trained tree
    preds.append(model.predict(X))  # Store predictions on full dataset

# ---------------------------
# Aggregate predictions (bagging)
# ---------------------------
y_pred_bagging = np.mean(preds, axis=0)  # Average predictions from all trees
mse_bagging = mean_squared_error(y, y_pred_bagging)  # Compute MSE of bagged prediction

# ---------------------------
# Print results
# ---------------------------
print(f"Single Tree MSE: {mse_tree:.3f}")  # MSE for single tree
print(f"Bagging (30 trees) MSE: {mse_bagging:.3f}")  # MSE for bagged ensemble

# ---------------------------
# Plot predictions
# ---------------------------
plt.figure(figsize=(7,4))  # Figure size
plt.scatter(X, y, color='gray', alpha=0.6, label='Data')  # Original data
plt.plot(X, y_pred_tree, color='red', label='Single Tree')  # Single tree prediction
plt.plot(X, y_pred_bagging, color='blue', label='Bagging (Avg 30 Trees)')  # Bagged prediction
plt.title("Bagging reduces variance of Decision Tree")  # Plot title
plt.xlabel("X")  # X-axis label
plt.ylabel("y")  # Y-axis label
plt.legend()  # Show legend
plt.show()  # Display plot
