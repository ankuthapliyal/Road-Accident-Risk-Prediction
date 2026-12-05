
import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv("data/processed/accidents_cleaned.csv")

os.makedirs("reports/graphs", exist_ok=True)

features = [
    "Day_of_Week",
    "Causes_D",
    "Road_Feature_E",
    "Road_Condition_F",
    "Weather_Conditions_H",
    "Vehicle_Type_Involved_J_V1"
]

for feature in features:

    # Calculate severity percentage within each category
    percentage = pd.crosstab(
        df[feature],
        df["Accident_Severity_C"],
        normalize="index"
    ) * 100

    percentage = percentage.reindex(
        columns=[1, 2, 3, 4],
        fill_value=0
    )

    # Plot 100% stacked bar chart
    ax = percentage.plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6)
    )

    plt.title(f"Severity Percentage by {feature}")
    plt.xlabel(feature)
    plt.ylabel("Percentage of Accidents (%)")
    plt.legend(title="Severity Code")

    plt.tight_layout()

    plt.savefig(
        f"reports/graphs/{feature}_percentage.png"
    )

    plt.show()
    plt.close()

print("Percentage analysis completed!")
