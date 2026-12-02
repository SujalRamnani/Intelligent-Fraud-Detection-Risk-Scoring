
# Intelligent Fraud Detection & Risk Scoring System

An end-to-end Machine Learning project that detects fraudulent credit card transactions, assigns risk scores, and provides explainable predictions using SHAP.

## Project Overview

Credit card fraud is a major challenge in financial systems. This project uses machine learning algorithms to identify potentially fraudulent transactions from transaction data.

The system handles highly imbalanced data, compares multiple ML models, generates fraud risk scores, and explains model predictions.

## Key Features

- Credit card fraud detection
- Handling class imbalance using SMOTE
- Comparison of Logistic Regression, Random Forest, and XGBoost
- Fraud risk scoring (Low, Medium, High)
- Explainable AI using SHAP
- Interactive Streamlit dashboard
- REST API using FastAPI
- Single and batch transaction predictions

## Tech Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Imbalanced Data:** SMOTE (Imbalanced-learn)
- **Explainable AI:** SHAP
- **Visualization:** Matplotlib, Seaborn
- **Dashboard:** Streamlit
- **Backend API:** FastAPI
- **Model Persistence:** Joblib

## Dataset

Credit Card Fraud Detection Dataset from Kaggle.

Dataset contains 284,807 transactions:
- Genuine transactions: 284,315
- Fraudulent transactions: 492

The dataset contains anonymized PCA-transformed features (V1–V28), along with Time and Amount.

Target column: `Class`
- 0 = Genuine
- 1 = Fraud

## Model Performance Comparison

The following results were obtained on the test split using a classification threshold of 0.5.

| Model | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.06 | 0.92 | 0.11 | 0.970 | 0.725 |
| Random Forest | 0.65 | 0.85 | 0.73 | 0.981 | 0.830 |
| XGBoost | 0.45 | 0.87 | 0.60 | 0.981 | 0.852 |

Random Forest achieved the best F1 score and precision among the three models, while XGBoost achieved the highest PR-AUC.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to understand how individual features influence model predictions.

This helps interpret why a transaction receives a particular fraud risk score.

## Project Structure

```text
Intelligent-Fraud-Detection-Risk-Scoring/
│
├── app/
│   ├── main.py
│   └── streamlit_app.py
│
├── data/
├── models/
├── notebooks/
├── src/
│   ├── preprocessing.py
│   ├── handle_imbalance.py
│   ├── train_model.py
│   ├── train_random_forest.py
│   ├── train_xgboost.py
│   ├── feature_importance.py
│   ├── shap_explanation.py
│   └── risk_scoring.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/SujalRamnani/Intelligent-Fraud-Detection-Risk-Scoring.git
cd Intelligent-Fraud-Detection-Risk-Scoring
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset and Model Setup

Download the Credit Card Fraud Detection dataset from Kaggle and place `creditcard.csv` inside the `data/` folder.

Run the ML pipeline in this order:

```bash
python src/preprocessing.py
python src/handle_imbalance.py
python src/train_model.py
python src/train_random_forest.py
python src/train_xgboost.py
```

This generates the processed data and trained model files required by the applications.

## Run the Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

## Run the FastAPI Backend

```bash
uvicorn app.main:app --reload
```

Open the API documentation:

http://127.0.0.1:8000/docs

## Future Improvements

- Model probability calibration
- Threshold optimization
- Improved model validation
- Cloud deployment
- Real-time transaction monitoring

## Author

**Sujal Ramnani**

GitHub: https://github.com/SujalRamnani


## Dashboard Screenshots

### Main Dashboard
![Main Dashboard](docs/screenshots/Dashboard.png)

### Transaction Risk Distribution
![Risk Distribution](docs/screenshots/risk_distribution.png.png)

### Fraud vs Genuine Predictions
![Prediction Distribution](docs/screenshots/prediction_distribution.png.png)

### Model Comparison Visualization
![Model Comparison](reports/model_comparison.png)

### Model Comparison Visualization

![Model Comparison](reports/model_comparison.png)

Detailed metrics are available in `reports/model_comparison.csv`.