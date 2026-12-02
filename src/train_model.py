
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

# Load balanced training data
X_train = pd.read_csv("data/X_train_balanced.csv")
y_train = pd.read_csv("data/y_train_balanced.csv").squeeze()

# Load original test data
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").squeeze()

# Create model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluation
print("Classification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC Score:")
print(roc_auc_score(y_test, y_prob))

print("\nPR-AUC Score:")
print(average_precision_score(y_test, y_prob))

# Save model
joblib.dump(model, "models/logistic_model.pkl")

print("\nLogistic Regression Model Saved!")
