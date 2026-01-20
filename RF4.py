from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
import seaborn as sns

digit=load_digits()
x,y=digit.data,digit.target

# slit the data 
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20,random_state=42)

#train the system
digit_model=RandomForestClassifier(n_estimators=200,random_state=42)
digit_model.fit(x_train,y_train)

# do the prediction
y_predict=digit_model.predict(x_test)

print("The accuracy rate of this is ",accuracy_score(y_test,y_predict))

# ---------------- PCA Scatter Plot ---------------- #
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(x_train)

plt.figure(figsize=(10,7))
sns.scatterplot(
    x=X_reduced[:,0], 
    y=X_reduced[:,1], 
    hue=y_train, 
    palette="tab10",
    legend="full",#about all the digits
    s=70,
    alpha=0.8 #transparency deciding 
)
plt.title("Digits Dataset PCA Scatter Plot (2D)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Digit")
plt.grid(True)
plt.show()