
import pandas as pd

from sklearn.model_selection import train_test_split

# 1. Load model-ready dataset
df = pd.read_csv(
    "data/processed/accidents_model_ready.csv"
)

print("Original Dataset Shape:", df.shape)

# 2. Separate features and target
X = df.drop(columns=["Accident_Severity_C"])

y = df["Accident_Severity_C"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Combine features and target
train_df = pd.concat(
    [X_train, y_train.rename("Accident_Severity_C")],
    axis=1
)

test_df = pd.concat(
    [X_test, y_test.rename("Accident_Severity_C")],
    axis=1
)

# 5. Save train and test datasets
train_df.to_csv(
    "data/processed/train_data.csv",
    index=False
)

test_df.to_csv(
    "data/processed/test_data.csv",
    index=False
)

# 6. Display shapes
print("\nTraining Dataset Shape:", train_df.shape)
print("Testing Dataset Shape:", test_df.shape)

# 7. Check class distribution
print("\nTraining Class Distribution:")
print(train_df["Accident_Severity_C"].value_counts().sort_index())

print("\nTesting Class Distribution:")
print(test_df["Accident_Severity_C"].value_counts().sort_index())

# 8. Check class percentages
print("\nTraining Class Percentage:")
print(
    (train_df["Accident_Severity_C"]
     .value_counts(normalize=True).sort_index() * 100).round(2)
)

print("\nTesting Class Percentage:")
print(
    (test_df["Accident_Severity_C"]
     .value_counts(normalize=True).sort_index() * 100).round(2)
)

print("\nTrain-Test Split Completed Successfully!")
