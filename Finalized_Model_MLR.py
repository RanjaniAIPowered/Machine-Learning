import pickle

loaded_model = pickle.load(
    open("finalized_model_MLR.sav", "rb")
)

AgeOfCar = int(input("Enter Car Age: "))
KilometersDriven = int(input("Enter Kilometers Driven: "))

fuel = input("Fuel Type (Petrol/Diesel): ")

if fuel == "Petrol":
    FuelType_Petrol = 1
else:
    FuelType_Petrol = 0

transmission = input(
    "Transmission (Manual/Automatic): "
)

if transmission == "Manual":
    Transmission_Manual = 1
else:
    Transmission_Manual = 0

brand = input(
    "Brand (Honda/Hyundai/Mahindra/Maruti/Toyota): "
)

Brand_Hyundai = 0
Brand_Mahindra = 0
Brand_Maruti = 0
Brand_Toyota = 0

if brand == "Hyundai":
    Brand_Hyundai = 1

elif brand == "Mahindra":
    Brand_Mahindra = 1

elif brand == "Maruti":
    Brand_Maruti = 1

elif brand == "Toyota":
    Brand_Toyota = 1

result = loaded_model.predict([[
    AgeOfCar,
    KilometersDriven,
    FuelType_Petrol,
    Transmission_Manual,
    Brand_Hyundai,
    Brand_Mahindra,
    Brand_Maruti,
    Brand_Toyota
]])

print("Predicted Price =", result)