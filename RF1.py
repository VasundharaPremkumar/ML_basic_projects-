from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

iris=load_iris()
x,y=iris.data,iris.target

# split the data 
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42)

# random forest classifier 
rf=RandomForestClassifier(n_estimators=100,random_state=42)

#train the model
rf.fit(x_train,y_train)
# predictions
y_pred=rf.predict(x_test)

# check the level of accuracy
print("The level of accuracy is ",accuracy_score(y_test,y_pred))

#visualization
# complex code as it is for a complex data hence ignored
# coping the visualization snippet directly to analyse

