from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.metrics import r2_score
#Create the data frame
Data_Set={'attendance':[75,76,34,50,84,96,100,20],
          'marks':[49,32,20,32,45,48,50,10],'Grade':[5,4,2,3,5,5,5,1]}
#11-red #22-green #1-circle #0-oval

#x always represents the independent variable 
#y always represents the dependent variable
df=pd.DataFrame(Data_Set)
x=df[['attendance','marks']]
y=df['Grade']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=4)
print(x_train)
print(y_train)
print(x_test)
print(y_test)
#creating an object
rf=RandomForestRegressor(n_estimators=5,random_state=40)
rf.fit(x_train,y_train)
y_predict=rf.predict(x_test)
print(y_predict)
predict_fruit=rf.predict([[65,50]])

print(predict_fruit)

print(r2_score(y_test,y_predict))
plt.subplot(1,2,1)
# plt.scatter(x_train,y_train)
plt.subplot(1,2,2)
plt.scatter(x['marks'],y,color='red')
plt.show()
# if the output of this is given as input to some model then that becomes reinforced
#