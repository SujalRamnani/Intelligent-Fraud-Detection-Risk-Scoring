
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# Load test data
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").values.ravel()

# Load trained models
models = {
    "Logistic Regression": joblib.load("models/logistic_model.pkl"),
    "Random Forest": joblib.load("models/random_forest_model.pkl"),
    "XGBoost": joblib.load("models/xgboost_model.pkl")
}

results = []

# Evaluate each model
for name, model in models.items():

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob)
    })

# Create comparison DataFrame
comparison = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========\n")
print(comparison.round(4).to_string(index=False))

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Save comparison results
comparison.to_csv("reports/model_comparison.csv", index=False)

# Plot comparison
metrics = ["Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC"]

comparison.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.xlabel("Models")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig("reports/model_comparison.png", dpi=300)
plt.show()

print("\nComparison saved successfully!")
print("CSV: reports/model_comparison.csv")
print("Graph: reports/model_comparison.png")
