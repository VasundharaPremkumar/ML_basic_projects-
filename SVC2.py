'''
#Implemention of HyperPlane 
from sklearn import datasets
from sklearn.metrics import accuracy_score,r2_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.svm import SVC

Create a data set with two class features
X,y=datasets.make_classification(
    n_samples=50,        # 50 data points
    n_features=2,        # 2 features so we can visualize later
    n_informative=2,     # both features are useful
    n_redundant=0,       # no redundant feature
    n_clusters_per_class=1, # one cluster per class
    random_state=42      # for reproducible results
)

#step3 split the data
x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.30,random_state=42)
model=SVC(kernel='rbf')

#predictions has to be done
model.predict(x_test)
model.fit(x_train,y_train)
y_predict_data=model.predict(x_test)

#step4 print the accuracies and also check if y_test and y_predict are same
print("The x samples taken for detecting are:",x_test)
print("The y samples taken for detecting properties of corresponding :",y_test)
print("The y prediction taken for detecting are:",y_predict_data)

#step5 visualization
plt.scatter(x_train,y_train,color='black')
plt.show()
'''
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2,random_state=40)
svc = SVC(kernel='linear', C=1)
svc.fit(X_train, y_train)
predictions = svc.predict(X_test)
print("The x test values choosen are",X_test)
print("The values of y test and y predict values are ",y_test,predictions)  
print(accuracy_score(y_test, predictions))  # Often >95% accuracy

#visualization of the graph
scatter = plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='bwr', edgecolors='k', alpha=0.7)
'''
Here the first and the second parameters are the values and c=y_train is going to set the colours and 
cmap is going to add blue white and red colors to create a visualization and edgecolors='k' will 
create a black border to help in the differentiation and aplha=0.7 sets the transparency 
'''
plt.xlabel('data')
plt.ylabel('target')
plt.title("Breast Cancer data and target")
plt.legend()
plt.show()