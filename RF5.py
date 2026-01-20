from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.metrics import accuracy_score
#Create the data frame
Data_Set={'WT':[220,300,500,450,700,100,1000,1250],
          'Colour':[11,22,22,11,11,22,11,22],
          'shape':[1,0,0,1,1,0,1,0],'Fruit':['Apple','WaterMelon','WaterMelon','Apple','Apple','WaterMelon','Apple','WaterMelon']}
#11-red #22-green #1-circle #0-oval

#x always represents the independent variable 
#y always represents the dependent variable
df=pd.DataFrame(Data_Set)
x=df[['WT','Colour','shape']]
y=df['Fruit']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=4)
print(x_train)
print(y_train)
print(x_test)
print(y_test)
#creating an object
rf=RandomForestClassifier(n_estimators=5,random_state=40)
rf.fit(x_train,y_train)
y_predict=rf.predict(x_test)
print(y_predict)
predict_fruit=rf.predict([[270,11,1]])
predict_fruit1=rf.predict([[770,11,1]])
predict_fruit2=rf.predict([[770,22,0]])
predict_fruit3=rf.predict([[770,11,0]])
predict_fruit4=rf.predict([[7770,33,5]])
print(predict_fruit)
print(predict_fruit1)
print(predict_fruit2)
print(predict_fruit3)
print(predict_fruit4)
print(accuracy_score(y_test,y_predict))

# if the output of this is given as input to some model then that becomes reinforced