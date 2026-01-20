import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
data=pd.read_excel('Vasundhara.xlsx')
X = data[['PFCE', 'GFCE', 'TFCE', 'Time']]

# Target (Y) – convert GDP to binary: 1 = High GDP, 0 = Low GDP
threshold = data['GDP'].median()
Y = (data['GDP'] > threshold).astype(int)

print(f"The description and info of the files are \n",data.describe())
data.info()
x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=40)

model=SVC(kernel='rbf',C=1)
model.fit(x_train,y_train)

y_predict=model.predict(x_test)

print("The rate of accuracy",accuracy_score(y_test,y_predict))

# Define features to plot
features = ['PFCE', 'GFCE', 'TFCE', 'Time']

# Define markers and colors for each feature
markers = ['o', 's', '^', 'D']  # circle, square, triangle, diamond
colors = ['r', 'g', 'b', 'm']

plt.figure(figsize=(10,6))

# Plot each feature against GDP class (Y)
for i, feature in enumerate(features):
    plt.scatter(data[feature], Y, marker=markers[i], color=colors[i], label=feature, s=70)

plt.xlabel('Feature Value')
plt.ylabel('GDP Class (0=Low, 1=High)')
plt.title('SVC Features vs GDP Class')
plt.legend()
plt.grid(True)
plt.show()