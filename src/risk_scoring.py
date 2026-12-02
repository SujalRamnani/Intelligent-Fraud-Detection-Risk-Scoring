
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Load test dataset for demonstration
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").squeeze()

# Select one transaction
transaction = X_test.iloc[[0]]

# Get fraud risk score
fraud_score = model.predict_proba(transaction)[0][1]

# Convert score into percentage
risk_percentage = fraud_score * 100

# Assign risk category
if risk_percentage < 30:
    risk_level = "LOW RISK"
elif risk_percentage < 70:
    risk_level = "MEDIUM RISK"
else:
    risk_level = "HIGH RISK"

# Model prediction
prediction = model.predict(transaction)[0]

print("\n========== FRAUD RISK REPORT ==========")

print(f"Fraud Risk Score: {risk_percentage:.2f}%")
print(f"Risk Level: {risk_level}")

if prediction == 1:
    print("Model Prediction: FRAUD")
else:
    print("Model Prediction: GENUINE")

print("Actual Transaction:",
      "FRAUD" if y_test.iloc[0] == 1 else "GENUINE")

print("======================================")
