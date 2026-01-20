# Example program 1 based on SVC
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score,accuracy_score
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
x=[1,2,3,4,5,6,7,8,9]
y=[1,0,1,0,1,0,1,0,1]#0=even and 1=odd
X=np.array(x).reshape(-1,1)
Y=np.array(y)
x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.20,random_state=40)
# train support classifier
model=SVC(kernel='rbf')
model.fit(x_train,y_train)
#predicttions
y_predict=model.predict(x_test)

#check for the level of accuracy 
print("The predicted y value label is",y_predict)
print("True value of y is",y_test)
print("The level of accuracy is ",accuracy_score(y_predict,y_test))
print("The level of accuracy using r2_score is ",r2_score(y_predict,y_test))
print("The test values that were choosen are ",x_test)

#now plot the graph to visualize and analise it
plt.plot(X,model.predict(X),color='red')
plt.scatter(x_train,y_train,color='Yellow')
plt.scatter(x_test,y_test,color="black")
plt.xlabel('X values')
plt.ylabel("Labels given are 0-even and 1-odd")
plt.title("SVC example")
plt.legend()
plt.show()

