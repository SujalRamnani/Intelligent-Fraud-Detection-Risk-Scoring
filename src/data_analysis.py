
import pandas as pd

# Load dataset
df = pd.read_csv("data/creditcard.csv")

# 1. Dataset shape
print("Dataset Shape:", df.shape)

# 2. First five records
print("\nFirst 5 Rows:")
print(df.head())

# 3. Column information
print("\nDataset Information:")
df.info()

# 4. Missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# 5. Fraud vs Genuine transactions
print("\nTransaction Distribution:")
print(df["Class"].value_counts())

# 6. Percentage distribution
print("\nTransaction Percentage:")
print(df["Class"].value_counts(normalize=True) * 100)

# 7. Statistical summary
print("\nStatistical Summary:")
print(df[["Time", "Amount"]].describe())
