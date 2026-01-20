import numpy as np  # Import NumPy for numerical operations and random sampling
import matplotlib.pyplot as plt  # Import Matplotlib for plotting graphs

# ---------------------------
# 1. Create an original dataset
# ---------------------------
np.random.seed(42)  # Set random seed for reproducibility so results are same every run
original_data = np.random.normal(loc=50, scale=10, size=30)  # Generate 30 samples from normal distribution with mean=50 and std=10
print("Original data mean:", np.mean(original_data))  # Print mean of the original dataset

# ---------------------------
# 2. Bootstrap Sampling
# ---------------------------
n_bootstrap = 1000  # Number of bootstrap samples we want to generate
n = len(original_data)  # Number of data points in the original dataset
bootstrap_means = []  # Initialize empty list to store mean of each bootstrap sample

for _ in range(n_bootstrap):  # Repeat the following steps 1000 times
    sample = np.random.choice(original_data, size=n, replace=True)  # Sample with replacement from original data
    bootstrap_means.append(np.mean(sample))  # Calculate mean of the bootstrap sample and append to list

bootstrap_means = np.array(bootstrap_means)  # Convert list of bootstrap means to NumPy array for easier computation

# ---------------------------
# 3. Calculate standard error & confidence interval
# ---------------------------
mean_estimate = np.mean(bootstrap_means)  # Compute mean of all bootstrap means (estimate of population mean)
std_error = np.std(bootstrap_means)  # Compute standard deviation of bootstrap means (standard error of mean)
conf_interval = np.percentile(bootstrap_means, [2.5, 97.5])  # Compute 95% confidence interval using percentiles

print("\nBootstrap Results:")  # Print a header
print(f"Estimated Mean       : {mean_estimate:.2f}")  # Print estimated mean
print(f"Standard Error       : {std_error:.2f}")  # Print standard error
print(f"95% Confidence Interval: {conf_interval[0]:.2f} to {conf_interval[1]:.2f}")  # Print 95% CI range

# ---------------------------
# 4. Plot the bootstrap distribution
# ---------------------------
plt.hist(bootstrap_means, bins=30, color="skyblue", edgecolor="black")  # Plot histogram of bootstrap means
plt.axvline(mean_estimate, color="red", linestyle="--", label="Bootstrap Mean")  # Add vertical line for bootstrap mean
plt.axvline(conf_interval[0], color="green", linestyle=":", label="95% CI Lower")  # Add vertical line for lower 95% CI
plt.axvline(conf_interval[1], color="green", linestyle=":", label="95% CI Upper")  # Add vertical line for upper 95% CI
plt.title("Bootstrap Sampling Distribution of the Mean")  # Add title to plot
plt.xlabel("Mean")  # Add x-axis label
plt.ylabel("Frequency")  # Add y-axis label
plt.legend()  # Show legend for lines
plt.show()  # Display the plot
