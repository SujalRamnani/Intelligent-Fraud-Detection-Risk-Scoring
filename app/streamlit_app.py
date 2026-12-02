
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]

@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "models" / "random_forest_model.pkl")
    scaler = joblib.load(BASE_DIR / "models" / "scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

st.title("🛡️ Fraud Detection & Risk Scoring System")
st.write("AI-powered transaction monitoring and risk analysis.")

st.divider()

# ==========================================
# 2. CSV UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload Transaction Dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")
    st.dataframe(df.head(), use_container_width=True)

    required_features = list(model.feature_names_in_)
    has_actual_labels = "Class" in df.columns

    missing_columns = [
        col for col in required_features
        if col not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing required columns: {missing_columns}")
        st.stop()

    X = df[required_features].copy()

    if X.isnull().any().any():
        st.error("Dataset contains missing values.")
        st.stop()

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X.dtypes
    ):
        st.error("All transaction features must be numeric.")
        st.stop()

    # Preprocess original Kaggle dataset
    if has_actual_labels:
        X[["Amount", "Time"]] = scaler.transform(
            X[["Amount", "Time"]]
        )

        st.info("Original Kaggle dataset detected. Scaling applied.")

    else:
        st.info("Processed dataset detected. Using provided feature values.")

    # ==========================================
    # 3. ANALYZE TRANSACTIONS
    # ==========================================

    if st.button("Analyze Transactions", type="primary"):

        with st.spinner("Analyzing transactions..."):

            predictions = model.predict(X)
            scores = model.predict_proba(X)[:, 1] * 100

            results = df.copy()

            results["Fraud Risk Score"] = scores.round(2)

            results["Prediction"] = [
                "FRAUD" if p == 1 else "GENUINE"
                for p in predictions
            ]

            results["Risk Level"] = [
                "LOW RISK" if s < 30
                else "MEDIUM RISK" if s < 70
                else "HIGH RISK"
                for s in scores
            ]

            if has_actual_labels:
                results["Actual"] = [
                    "FRAUD" if value == 1 else "GENUINE"
                    for value in df["Class"]
                ]

            # Store results so they survive Streamlit reruns
            st.session_state["results"] = results
            st.session_state["X"] = X
            st.session_state["predictions"] = predictions
            st.session_state["scores"] = scores
            st.session_state["has_labels"] = has_actual_labels

    # ==========================================
    # 4. DISPLAY ANALYSIS
    # ==========================================

    if "results" in st.session_state:

        results = st.session_state["results"]
        X = st.session_state["X"]
        predictions = st.session_state["predictions"]
        scores = st.session_state["scores"]
        has_actual_labels = st.session_state["has_labels"]

        total = len(results)
        fraud_count = int((predictions == 1).sum())
        genuine_count = total - fraud_count

        st.divider()
        st.subheader("Fraud Detection Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Transactions", f"{total:,}")
        col2.metric("Fraud Detected", f"{fraud_count:,}")
        col3.metric("Genuine Transactions", f"{genuine_count:,}")
        col4.metric(
            "Fraud Detection Rate",
            f"{(fraud_count / total) * 100:.2f}%"
        )

        # ==========================================
        # 5. RISK DISTRIBUTION
        # ==========================================

        st.divider()
        st.subheader("Transaction Risk Distribution")

        risk_order = ["LOW RISK", "MEDIUM RISK", "HIGH RISK"]

        risk_counts = (
            results["Risk Level"]
            .value_counts()
            .reindex(risk_order, fill_value=0)
        )

        fig, ax = plt.subplots(figsize=(9, 4))

        bars = ax.bar(
            risk_counts.index,
            risk_counts.values
        )

        ax.set_xlabel("Risk Level")
        ax.set_ylabel("Number of Transactions")
        ax.set_title("Transaction Risk Distribution")

        ax.bar_label(bars, fmt="%.0f", padding=3)

        st.pyplot(fig)
        plt.close(fig)

        st.write("Risk category counts:")
        st.dataframe(
            risk_counts.rename("Transactions"),
            use_container_width=True
        )

        # ==========================================
        # 6. PREDICTION DISTRIBUTION
        # ==========================================

        st.subheader("Fraud vs Genuine Predictions")

        prediction_order = ["GENUINE", "FRAUD"]

        prediction_counts = (
            results["Prediction"]
            .value_counts()
            .reindex(prediction_order, fill_value=0)
        )

        fig, ax = plt.subplots(figsize=(9, 4))

        bars = ax.bar(
            prediction_counts.index,
            prediction_counts.values
        )

        ax.set_xlabel("Prediction")
        ax.set_ylabel("Number of Transactions")
        ax.set_title("Model Prediction Distribution")

        ax.bar_label(bars, fmt="%.0f", padding=3)

        st.pyplot(fig)
        plt.close(fig)

        # ==========================================
        # 7. MODEL EVALUATION
        # ==========================================

        if has_actual_labels:

            st.divider()
            st.subheader("Model Evaluation")

            actual = df["Class"].astype(int)

            precision = precision_score(
                actual, predictions, zero_division=0
            )

            recall = recall_score(
                actual, predictions, zero_division=0
            )

            f1 = f1_score(
                actual, predictions, zero_division=0
            )

            col1, col2, col3 = st.columns(3)

            col1.metric("Precision", f"{precision:.3f}")
            col2.metric("Recall", f"{recall:.3f}")
            col3.metric("F1 Score", f"{f1:.3f}")

            cm = confusion_matrix(
                actual,
                predictions,
                labels=[0, 1]
            )

            st.write("Confusion Matrix")

            st.dataframe(
                pd.DataFrame(
                    cm,
                    index=["Actual Genuine", "Actual Fraud"],
                    columns=["Predicted Genuine", "Predicted Fraud"]
                ),
                use_container_width=True
            )

            st.caption(
                "Evaluation on an uploaded labelled dataset. "
                "For unbiased final reporting, use a held-out test set."
            )

        # ==========================================
        # 8. TRANSACTION RESULTS
        # ==========================================

        st.divider()
        st.subheader("Transaction Analysis")

        st.dataframe(
            results,
            use_container_width=True
        )

        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Analysis Report",
            data=csv,
            file_name="fraud_analysis_report.csv",
            mime="text/csv"
        )

        # ==========================================
        # 9. SHAP EXPLANATION
        # ==========================================

        st.divider()
        st.subheader("Explain Individual Transaction")

        selected_index = st.number_input(
            "Select transaction row number",
            min_value=0,
            max_value=len(X) - 1,
            value=0,
            step=1
        )

        if st.button("Explain Prediction"):

            with st.spinner("Generating SHAP explanation..."):

                explainer = shap.TreeExplainer(model)

                transaction = X.iloc[[int(selected_index)]]

                shap_values = explainer.shap_values(transaction)

                if isinstance(shap_values, list):
                    fraud_values = shap_values[1][0]
                else:
                    fraud_values = shap_values[0, :, 1]

                expected_value = explainer.expected_value

                if hasattr(expected_value, "__len__"):
                    base_value = expected_value[1]
                else:
                    base_value = expected_value

                explanation = shap.Explanation(
                    values=fraud_values,
                    base_values=base_value,
                    data=transaction.iloc[0].values,
                    feature_names=transaction.columns.tolist()
                )

                shap.plots.waterfall(
                    explanation,
                    max_display=10,
                    show=False
                )

                st.pyplot(plt.gcf())
                plt.close("all")

                st.success("SHAP explanation generated successfully!")

        st.success("Transaction analysis completed!")
