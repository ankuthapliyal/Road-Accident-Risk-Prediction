
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# 1. Load train and test datasets
train_df = pd.read_csv("data/processed/train_data.csv")
test_df = pd.read_csv("data/processed/test_data.csv")

TARGET = "Accident_Severity_C"

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]


# 2. Define features
categorical_columns = [
    "Accident_Month",
    "Accident_Hour",
    "Date_Weekday",
    "Accident_Location_A",
    "Accident_Location_A_Chainage_km_RoadSide",
    "Causes_D",
    "Road_Feature_E",
    "Road_Condition_F",
    "Weather_Conditions_H",
    "Vehicle_Type_Involved_J_V1",
    "Vehicle_Type_Involved_J_V2"
]

numerical_columns = [
    "Accident_Year",
    "Accident_Location_A_Chainage_km"
]


# 3. Convert categorical features into strings
for col in categorical_columns:
    X_train[col] = X_train[col].fillna("Unknown").astype(str)
    X_test[col] = X_test[col].fillna("Unknown").astype(str)


# 4. Numerical preprocessing
numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 5. Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 6. Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])


# 7. Create Decision Tree
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced",
        max_depth=8,
        min_samples_leaf=10
    ))
])


# 8. Train model
print("\nTraining Decision Tree Model...")

model.fit(X_train, y_train)

print("Training completed!")


# 9. Predictions
y_pred = model.predict(X_test)


# 10. Evaluation
print("\n--- Decision Tree Performance ---")

print(
    "Accuracy:",
    round(accuracy_score(y_test, y_pred) * 100, 2),
    "%"
)

print(
    "Balanced Accuracy:",
    round(balanced_accuracy_score(y_test, y_pred) * 100, 2),
    "%"
)

print(
    "Macro F1:",
    round(f1_score(y_test, y_pred, average="macro"), 4)
)


# 11. Classification report
print("\n--- Classification Report ---")

print(classification_report(
    y_test,
    y_pred,
    labels=[1, 2, 3, 4],
    target_names=[
        "Fatal",
        "Grievous Injury",
        "Minor Injury",
        "No Injury"
    ],
    zero_division=0
))


# 12. Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[1, 2, 3, 4]
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Fatal", "Grievous", "Minor", "No Injury"],
    yticklabels=["Fatal", "Grievous", "Minor", "No Injury"]
)

plt.title("Decision Tree - Confusion Matrix")
plt.xlabel("Predicted Severity")
plt.ylabel("Actual Severity")

plt.tight_layout()

os.makedirs("reports/graphs", exist_ok=True)

plt.savefig(
    "reports/graphs/decision_tree_confusion_matrix.png"
)

plt.show()
plt.close()


# 13. Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/decision_tree_pipeline.pkl"
)

print("\nDecision Tree Model Saved Successfully!")
