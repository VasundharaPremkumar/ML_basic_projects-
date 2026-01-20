"""
BOOTSTRAP & BAGGING EXPLANATION DEMO
------------------------------------
- Part 1: Bootstrapping - resample data to estimate mean & CI
- Part 2: Bagging - combine weak learners (Decision Trees) trained on bootstrap samples
"""

import numpy as np  # Import NumPy for numerical operations
import matplotlib.pyplot as plt  # Import Matplotlib for plotting
from sklearn.tree import DecisionTreeRegressor  # Decision tree regressor for bagging (part 2)
from sklearn.metrics import mean_squared_error  # To evaluate regression error (part 2)

# ---------------------------
# Part 1 — Bootstrapping
# ---------------------------
np.random.seed(42)  # Set random seed for reproducibility

# Original dataset: 30 samples from Normal distribution (mean=50, std=10)
original_data = np.random.normal(loc=50, scale=10, size=30)

n = len(original_data)  # Number of samples in original dataset
n_bootstrap = 1000  # Number of bootstrap samples to generate

bootstrap_means = []  # Initialize list to store bootstrap sample means
for _ in range(n_bootstrap):
    sample = np.random.choice(original_data, size=n, replace=True)  # Sample with replacement
    bootstrap_means.append(np.mean(sample))  # Compute mean of sample and store

bootstrap_means = np.array(bootstrap_means)  # Convert list to NumPy array for calculations
mean_estimate = np.mean(bootstrap_means)  # Mean of all bootstrap sample means
std_error = np.std(bootstrap_means)  # Standard deviation of bootstrap means (standard error)
conf_interval = np.percentile(bootstrap_means, [2.5, 97.5])  # 95% confidence interval

# Print results
print("=== BOOTSTRAP DEMO ===")
print(f"Original Mean: {np.mean(original_data):.2f}")  # Mean of original data
print(f"Bootstrap Mean Estimate: {mean_estimate:.2f}")  # Mean estimate from bootstrap
print(f"Standard Error: {std_error:.2f}")  # Standard error of mean estimate
print(f"95% Confidence Interval: {conf_interval[0]:.2f} to {conf_interval[1]:.2f}")  # 95% CI

# Plot bootstrap distribution
plt.figure(figsize=(7,4))  # Set figure size
plt.hist(bootstrap_means, bins=30, color='skyblue', edgecolor='black')  # Histogram of bootstrap means
plt.axvline(mean_estimate, color='red', linestyle='--', label='Bootstrap Mean')  # Bootstrap mean line
plt.axvline(conf_interval[0], color='green', linestyle=':', label='95% CI Lower')  # Lower CI line
plt.axvline(conf_interval[1], color='green', linestyle=':', label='95% CI Upper')  # Upper CI line
plt.title("Bootstrap Sampling Distribution of the Mean")  # Plot title
plt.xlabel("Mean")  # X-axis label
plt.ylabel("Frequency")  # Y-axis label
plt.legend()  # Show legend
plt.show()  # Display plot
