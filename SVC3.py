#performing the SVC on Iris dataset which is already built in datasets
from sklearn import datasets
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report,accuracy_score

#import the datasets
data=datasets.load_iris()
X=data.data
y=data.target

#train the machine
x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)

#fit the model
model=SVC(kernel='linear',C=1.0)
model.fit(x_train,y_train)

#do the predictions
y_predict_test=model.predict(x_test)
y_predict_full=model.predict(X)

# check the accuracy and r2_score
print("The levels of accuracy using accuracy models",accuracy_score(y_test,y_predict_test))
print("The classification rate is ",classification_report(y_test,y_predict_test,target_names=data.target_names))
