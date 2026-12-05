
from pathlib import Path
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score
)


# -------------------------------------------------
# 1. Project Paths
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TEST_PATH = BASE_DIR / "data" / "processed" / "test_data.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Accident_Severity_C"


# -------------------------------------------------
# 2. Define Same Features as Training
# -------------------------------------------------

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


# -------------------------------------------------
# 3. Load Test Dataset
# -------------------------------------------------

print("\nLoading test dataset...")

test_data = pd.read_csv(TEST_PATH)

X_test = test_data.drop(columns=[TARGET])
y_test = test_data[TARGET]

missing_features = [
    col for col in all_features
    if col not in X_test.columns
]

if missing_features:
    raise ValueError(
        f"Missing features in test data: {missing_features}"
    )

# Same feature selection and ordering as training
X_test = X_test[all_features].copy()

# Same categorical conversion as training
for col in categorical_features:
    X_test[col] = X_test[col].astype("string")

print("Testing data shape:", X_test.shape)
print("Features prepared successfully!")


# -------------------------------------------------
# 4. Find Saved Models
# -------------------------------------------------

model_files = sorted(MODEL_DIR.glob("*.pkl"))

if not model_files:
    print("\nNo saved models found!")
    raise SystemExit

print("\nModels found:")

for model_file in model_files:
    print("-", model_file.name)


# -------------------------------------------------
# 5. Evaluate Models
# -------------------------------------------------

results = []

print("\nStarting Model Comparison...\n")

for model_file in model_files:

    print("=" * 55)
    print("Evaluating:", model_file.name)

    try:

        model = joblib.load(model_file)

        # Predict using same test features
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        balanced_accuracy = balanced_accuracy_score(
            y_test, y_pred
        )

        macro_f1 = f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        fatal_recall = recall_score(
            y_test,
            y_pred,
            labels=[1],
            average="macro",
            zero_division=0
        )

        print(f"Accuracy: {accuracy * 100:.2f}%")
        print(
            f"Balanced Accuracy: "
            f"{balanced_accuracy * 100:.2f}%"
        )
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Fatal Recall: {fatal_recall * 100:.2f}%")

        results.append({
            "Model": model_file.stem,
            "Accuracy": round(accuracy * 100, 2),
            "Balanced Accuracy": round(
                balanced_accuracy * 100, 2
            ),
            "Macro F1": round(macro_f1, 4),
            "Fatal Recall": round(
                fatal_recall * 100, 2
            )
        })

    except Exception as e:

        print("\nCould not evaluate:", model_file.name)
        print("Error:", e)


# -------------------------------------------------
# 6. Create Comparison Table
# -------------------------------------------------

if not results:
    print("\nNo models could be evaluated!")
    raise SystemExit

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Macro F1",
    ascending=False
)

print("\n")
print("=" * 75)
print("FINAL MODEL COMPARISON")
print("=" * 75)

print(comparison.to_string(index=False))


# -------------------------------------------------
# 7. Best Model
# -------------------------------------------------

best_model = comparison.iloc[0]

print("\n" + "=" * 75)
print("BEST MODEL BY MACRO F1")
print("=" * 75)

print("Model:", best_model["Model"])
print("Accuracy:", best_model["Accuracy"], "%")
print(
    "Balanced Accuracy:",
    best_model["Balanced Accuracy"], "%"
)
print("Macro F1:", best_model["Macro F1"])
print("Fatal Recall:", best_model["Fatal Recall"], "%")


# -------------------------------------------------
# 8. Save Comparison Report
# -------------------------------------------------

output_path = REPORT_DIR / "model_comparison.csv"

comparison.to_csv(output_path, index=False)

print("\nComparison report saved successfully!")
print("Location:", output_path)
