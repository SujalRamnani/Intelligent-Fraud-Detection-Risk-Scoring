import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load trained Random Forest model
model = joblib.load("models/random_forest_model.pkl")

# Get feature names
X_train = pd.read_csv("data/X_train.csv")

# Extract feature importance
importance = model.feature_importances_

feature_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance
})

# Sort by importance
feature_df = feature_df.sort_values(
    by="Importance",
    ascending=False
)

print("Top 10 Important Features:")
print(feature_df.head(10))

# Visualize top 10 features
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_df.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Features for Fraud Detection")
plt.tight_layout()
plt.show()