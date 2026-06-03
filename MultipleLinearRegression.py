import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
dataset = pd.read_csv("car_price_prediction_dataset.csv")
print(dataset)
dataset=pd.get_dummies(dataset,drop_first=True)
print(dataset.columns)
independent =dataset[['AgeOfCar', 'KilometersDriven', 'FuelType_Petrol',
       'Transmission_Manual', 'Brand_Hyundai', 'Brand_Mahindra',
       'Brand_Maruti', 'Brand_Toyota']]
print(independent)
dependent =dataset[["Price"]]
print(dependent)
# plt.scatter(independent,dependent)
# plt.xlabel("YearsExperience")
# plt.ylabel("Salary")
# plt.show()
X_train, X_test, Y_train, Y_test =train_test_split(independent,dependent,test_size= 1/3,random_state=0)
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
filename="finalized_model_MLR.sav"
pickle.dump(regressor,open(filename,"wb"))



