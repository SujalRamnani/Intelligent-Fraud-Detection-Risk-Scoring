
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import pandas as pd
import joblib
import math

# =====================================
# 1. LOAD MODEL AND SCALER
# =====================================

BASE_DIR = Path(__file__).resolve().parents[1]

model = joblib.load(
    BASE_DIR / "models" / "random_forest_model.pkl"
)

scaler = joblib.load(
    BASE_DIR / "models" / "scaler.pkl"
)

FEATURES = list(model.feature_names_in_)

# =====================================
# 2. CREATE FASTAPI APPLICATION
# =====================================

app = FastAPI(
    title="Fraud Detection API",
    description="AI-powered Fraud Detection and Risk Scoring API",
    version="1.0"
)

# Allow frontend to communicate with API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================
# 3. PREPROCESS TRANSACTION
# =====================================

def preprocess_transaction(data):

    missing = [
        feature for feature in FEATURES
        if feature not in data
    ]

    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing features: {missing}"
        )

    try:
        transaction = pd.DataFrame(
            [[data[feature] for feature in FEATURES]],
            columns=FEATURES
        )

        transaction = transaction.astype(float)

    except (ValueError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="All transaction features must be numeric."
        )

    if not transaction.map(lambda x: math.isfinite(x)).all().all():
        raise HTTPException(
            status_code=400,
            detail="Transaction contains invalid numeric values."
        )

    # Scale raw Time and Amount
    transaction[["Amount", "Time"]] = scaler.transform(
        transaction[["Amount", "Time"]]
    )

    return transaction

# =====================================
# 4. HOME ROUTE
# =====================================

@app.get("/")
def home():

    return {
        "message": "Fraud Detection API is running!",
        "status": "Active"
    }

# =====================================
# 5. HEALTH CHECK
# =====================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "Random Forest"
    }

# =====================================
# 6. SINGLE TRANSACTION PREDICTION
# =====================================

@app.post("/predict")
def predict(data: dict):

    transaction = preprocess_transaction(data)

    prediction = int(model.predict(transaction)[0])

    fraud_score = float(
        model.predict_proba(transaction)[0][1] * 100
    )

    if fraud_score < 30:
        risk_level = "LOW RISK"
    elif fraud_score < 70:
        risk_level = "MEDIUM RISK"
    else:
        risk_level = "HIGH RISK"

    return {
        "prediction": "FRAUD" if prediction == 1 else "GENUINE",
        "fraud_risk_score": round(fraud_score, 2),
        "risk_level": risk_level
    }

# =====================================
# 7. BATCH TRANSACTION PREDICTION
# =====================================

@app.post("/predict-batch")
def predict_batch(transactions: list[dict]):

    if not transactions:
        raise HTTPException(
            status_code=400,
            detail="Transaction list cannot be empty."
        )

    processed = [
        preprocess_transaction(item)
        for item in transactions
    ]

    X = pd.concat(processed, ignore_index=True)

    predictions = model.predict(X)
    scores = model.predict_proba(X)[:, 1] * 100

    results = []

    for prediction, score in zip(predictions, scores):

        if score < 30:
            risk = "LOW RISK"
        elif score < 70:
            risk = "MEDIUM RISK"
        else:
            risk = "HIGH RISK"

        results.append({
            "prediction": "FRAUD" if prediction == 1 else "GENUINE",
            "fraud_risk_score": round(float(score), 2),
            "risk_level": risk
        })

    return {
        "total_transactions": len(results),
        "results": results
    }
