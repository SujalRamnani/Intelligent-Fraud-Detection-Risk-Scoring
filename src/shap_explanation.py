
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load model
model = joblib.load("models/random_forest_model.pkl")

# Load test data
X_test = pd.read_csv("data/X_test.csv")

# Select sample
sample = X_test.sample(n=100, random_state=42)

print("Calculating SHAP values...")

# Create explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(sample)

# Extract fraud class SHAP values
if isinstance(shap_values, list):
    fraud_shap_values = shap_values[1]
else:
    fraud_shap_values = shap_values[:, :, 1]

# Summary plot
shap.summary_plot(
    fraud_shap_values,
    sample,
    show=False
)

plt.title("SHAP Summary Plot - Fraud Detection")
plt.tight_layout()
plt.show()

# Waterfall plot for one transaction
explanation = shap.Explanation(
    values=fraud_shap_values[0],
    base_values=explainer.expected_value[1],
    data=sample.iloc[0].values,
    feature_names=sample.columns.tolist()
)

shap.plots.waterfall(
    explanation,
    max_display=10,
    show=False
)

plt.title("SHAP Waterfall - Single Transaction")
plt.tight_layout()
plt.show()

print("SHAP Explanation Completed!")
