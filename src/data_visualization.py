
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/creditcard.csv")

# 1. Fraud vs Genuine transactions
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Class")
plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.show()

# 2. Transaction Amount Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Amount", bins=50)
plt.title("Transaction Amount Distribution")
plt.show()

# 3. Fraud vs Genuine Amount
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Class", y="Amount")
plt.title("Transaction Amount by Class")
plt.xlabel("Class (0 = Genuine, 1 = Fraud)")
plt.show()

print("Data visualization completed!")
