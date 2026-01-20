import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt 
# Input data
X = np.array([[1],[2],[3],[4],[5]])
Y = np.array([2.2, 4.1, 6.0, 8.2, 10.1])

# Train Random Forest Regressor
rf = RandomForestRegressor(n_estimators=50, random_state=42)
rf.fit(X, Y)

# Predict
print("Prediction for 6:", rf.predict([[6]]))
# R² score for just X=5
y_true = np.array([10.1])         # actual value
y_pred_single = rf.predict([[5]]) # predicted value
print("R² score for X=5:", r2_score(y_true, y_pred_single))

plt.plot(X,Y)
plt.scatter(X,Y,color='red',marker='s')
plt.legend()
plt.show()
