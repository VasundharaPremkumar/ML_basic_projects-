from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine

wine=load_wine()
x,y=wine.data,wine.target

# slit the data 
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20,random_state=42)

#train the system
wine_model=RandomForestClassifier(n_estimators=200,random_state=42)
wine_model.fit(x_train,y_train)

# do the prediction
y_predict=wine_model.predict(x_test)

print("The accuracy rate of this is ",accuracy_score(y_test,y_predict))