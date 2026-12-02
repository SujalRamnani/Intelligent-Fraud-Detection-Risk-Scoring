
import pandas as pd
from imblearn.over_sampling import SMOTE

# Load training data
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv").squeeze()

print("Before SMOTE:")
print(y_train.value_counts())

# Apply SMOTE only on training data
smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train,
    y_train
)

print("\nAfter SMOTE:")
print(pd.Series(y_train_resampled).value_counts())

# Save balanced training data
X_train_resampled.to_csv(
    "data/X_train_balanced.csv", index=False
)

pd.Series(y_train_resampled, name="Class").to_csv(
    "data/y_train_balanced.csv", index=False
)

print("\nSMOTE completed successfully!")
