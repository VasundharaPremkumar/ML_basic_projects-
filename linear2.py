import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
df1=pd.read_excel('WorldCupMatches.xlsx')
df=df1.head(20)
# i am reading the values 
x=df.iloc[:,[9]].values
y=df.iloc[:,10].values
#splitting to check on test and train
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.30,random_state=40)
print(x_test)
#fitting the model
model=LinearRegression()
model.fit(x_train,y_train)
#model predictions
y_predict_test=model.predict(x_test)
y_predict_full=model.predict(x)
#predict the level of accuracy
print("Accuracy of the metrics is",r2_score(y_test,y_predict_test))
#to  plot the graphs next to each other
plt.subplot(1,2,1)
plt.plot(x_train,y_train)
plt.subplot(1,2,2)
plt.plot(x,y)
plt.show()