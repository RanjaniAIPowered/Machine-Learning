import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
dataset = pd.read_csv("salary_caluculation_dataset.csv")
print(dataset)
independent =dataset[["YearsExperience"]]
print(independent)
dependent =dataset[["Salary"]]
print(dependent)
# plt.scatter(independent,dependent)
# plt.xlabel("YearsExperience")
# plt.ylabel("Salary")
# plt.show()
X_train, X_test, Y_train, Y_test =train_test_split(independent,dependent,test_size= 0.2,random_state=0)
regressor= LinearRegression()
regressor.fit(X_train,Y_train)
weight= regressor.coef_
bias=regressor.intercept_
print("The Weight is: ", weight)
print("The Bias is :", bias)
y_pred= regressor.predict(X_test)
r_score=r2_score(Y_test,y_pred)
print("r_score:", r_score)
import pickle
filename="finalized_model_SLR.sav"
pickle.dump(regressor,open(filename,"wb"))
loaded_model=pickle.load(open("finalized_model_SLR.sav",'rb'))
Salary_Precit= float(input("Enter the experience: "))
result=loaded_model.predict([[Salary_Precit]])
print("Result_Predicted= ", result)


