# Example 2
"""
BOOTSTRAP & BAGGING CLASSIFICATION DEMO
---------------------------------------
- Part 1: Bootstrapping - show sampling with replacement
- Part 2: Bagging - ensemble of decision trees for classification
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ---------------------------
# Part 1 — Bootstrapping Example
# ---------------------------
np.random.seed(42)
data = np.arange(1, 11)  # pretend this is our dataset: [1,2,...,10]
print("Original dataset:", data)

# Bootstrap sample (with replacement)
sample = np.random.choice(data, size=len(data), replace=True)
print("One bootstrap sample:", sample)

# Generate many bootstrap means
n_bootstrap = 1000
bootstrap_means = [np.mean(np.random.choice(data, size=len(data), replace=True))
                   for _ in range(n_bootstrap)]
print(f"Bootstrap mean estimate: {np.mean(bootstrap_means):.2f}")
print(f"Standard error: {np.std(bootstrap_means):.2f}")

plt.hist(bootstrap_means, bins=30, color="skyblue", edgecolor="black")
plt.title("Bootstrap Sampling Distribution of the Mean")
plt.xlabel("Mean")
plt.ylabel("Frequency")
plt.show()







