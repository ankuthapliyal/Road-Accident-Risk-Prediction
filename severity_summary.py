
import pandas as pd
import os

df = pd.read_csv("data/processed/accidents_cleaned.csv")

features = [
    "Day_of_Week",
    "Causes_D",
    "Road_Feature_E",
    "Road_Condition_F",
    "Weather_Conditions_H",
    "Vehicle_Type_Involved_J_V1"
]

os.makedirs("reports/tables", exist_ok=True)

for feature in features:

    # Count records by severity
    table = pd.crosstab(
        df[feature],
        df["Accident_Severity_C"]
    )

    # Ensure all four severity columns exist
    table = table.reindex(
        columns=[1, 2, 3, 4],
        fill_value=0
    )

    # Total records per category
    table["Total_Records"] = table.sum(axis=1)

    # Calculate percentage
    for code in [1, 2, 3, 4]:
        table[f"Severity_{code}_Percent"] = (
            table[code] / table["Total_Records"] * 100
        ).round(2)

    # Mark categories with small samples
    table["Small_Sample"] = table["Total_Records"] < 20

    print(f"\n--- {feature} ---")
    print(table.to_string())

    # Save table
    table.to_csv(
        f"reports/tables/{feature}_summary.csv"
    )

print("\nAll severity summary tables saved!")
