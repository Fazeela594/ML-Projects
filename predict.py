import joblib
import pandas as pd

model = joblib.load("churn_pipeline.pkl")


sample = pd.DataFrame([{
    "gender": "Female",
    "SeniorCitizen": 0,
    "tenure": 5,
    "MonthlyCharges": 70.5,
    "TotalCharges": 350.0,
    "InternetService": "DSL",
    "Contract": "Month-to-month",
    "PaymentMethod": "Electronic check"
}])

prediction = model.predict(sample)

print("Churn Prediction:", "Yes" if prediction[0] == 1 else "No")