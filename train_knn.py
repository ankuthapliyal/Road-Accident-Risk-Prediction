
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------
# 1. Project Paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train_data.csv"
TEST_PATH = BASE_DIR / "data" / "processed" / "test_data.csv"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. Load Dataset
# ---------------------------------------------------------

print("\nLoading training and testing data...")

train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

TARGET = "Accident_Severity_C"

X_train = train_data.drop(columns=[TARGET])
y_train = train_data[TARGET]

X_test = test_data.drop(columns=[TARGET])
y_test = test_data[TARGET]

print("Training shape:", X_train.shape)
print("Testing shape :", X_test.shape)


# ---------------------------------------------------------
# 3. Define Features
# ---------------------------------------------------------

numerical_features = [
    "Accident_Year",
    "Accident_Location_A_Chainage_km"
]

categorical_features = [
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

all_features = numerical_features + categorical_features

# Check missing columns
missing_columns = [
    col for col in all_features
    if col not in X_train.columns or col not in X_test.columns
]

if missing_columns:
    raise ValueError(f"Missing feature columns: {missing_columns}")

# Select required features
X_train = X_train[all_features].copy()
X_test = X_test[all_features].copy()

# Convert categorical columns into strings
for col in categorical_features:
    X_train[col] = X_train[col].astype(str)
    X_test[col] = X_test[col].astype(str)

print("\nFeatures selected successfully!")


# ---------------------------------------------------------
# 4. Numerical Preprocessing
# ---------------------------------------------------------

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# ---------------------------------------------------------
# 5. Categorical Preprocessing
# ---------------------------------------------------------

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Unknown"
        )),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# ---------------------------------------------------------
# 6. Column Transformer
# ---------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)


# ---------------------------------------------------------
# 7. Create KNN Pipeline
# ---------------------------------------------------------

knn_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("knn", KNeighborsClassifier(n_jobs=1))
    ]
)


# ---------------------------------------------------------
# 8. Hyperparameter Tuning
# ---------------------------------------------------------

parameter_grid = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
    "knn__weights": ["uniform", "distance"],
    "knn__p": [2]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=parameter_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=2
)

print("\nStarting KNN Training...")
print("Using 5-Fold Cross Validation...\n")

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_


# ---------------------------------------------------------
# 9. Best Parameters
# ---------------------------------------------------------

print("\nBest KNN Parameters:")
print(grid_search.best_params_)

print("\nBest Cross Validation Macro F1:")
print(round(grid_search.best_score_, 4))


# ---------------------------------------------------------
# 10. Model Prediction
# ---------------------------------------------------------

print("\nPredicting test data...")

y_pred = best_model.predict(X_test)


# ---------------------------------------------------------
# 11. Model Evaluation
# ---------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_test, y_pred
)

macro_f1 = f1_score(
    y_test, y_pred,
    average="macro"
)

print("\n--- KNN Model Performance ---")

print(f"Accuracy: {accuracy * 100:.2f}%")

print(
    f"Balanced Accuracy: "
    f"{balanced_accuracy * 100:.2f}%"
)

print(f"Macro F1: {macro_f1:.4f}")


# ---------------------------------------------------------
# 12. Classification Report
# ---------------------------------------------------------

print("\n--- Classification Report ---")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ---------------------------------------------------------
# 13. Confusion Matrix
# ---------------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=best_model.classes_
)

fig, ax = plt.subplots(figsize=(8, 6))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("KNN - Accident Severity Prediction")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "knn_confusion_matrix.png",
    dpi=300
)

plt.show()


# ---------------------------------------------------------
# 14. Save Trained Model
# ---------------------------------------------------------

model_path = MODEL_DIR / "knn_pipeline.pkl"

joblib.dump(best_model, model_path)

print("\nKNN Model Saved Successfully!")
print("Model Path:", model_path)


# ---------------------------------------------------------
# 15. Save Results
# ---------------------------------------------------------

results = {
    "model": "KNN",
    "best_parameters": grid_search.best_params_,
    "cv_macro_f1": float(grid_search.best_score_),
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_accuracy),
    "macro_f1": float(macro_f1),
    "confusion_matrix": cm.tolist()
}

results_path = REPORT_DIR / "knn_results.json"

with open(results_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\nResults Saved Successfully!")
print("Results Path:", results_path)

print("\nKNN Training and Evaluation Completed!")
