import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("data/processed/accidents_cleaned.csv")

# Create folder for graphs
os.makedirs("reports/graphs", exist_ok=True)

sns.set_style("whitegrid")

# 1. Accident Severity Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Accident_Severity_C")
plt.title("Accident Severity Distribution")
plt.xlabel("Severity Code")
plt.ylabel("Number of Accidents")
plt.savefig("reports/graphs/severity.png")
plt.show()


# 2. Accidents by Day of Week
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Day_of_Week")
plt.title("Accidents by Day of Week")
plt.xlabel("Day Code")
plt.ylabel("Number of Accidents")
plt.savefig("reports/graphs/day_of_week.png")
plt.show()


# 3. Accident Causes
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="Causes_D")
plt.title("Accidents by Cause Code")
plt.xlabel("Cause Code")
plt.ylabel("Number of Accidents")
plt.savefig("reports/graphs/causes.png")
plt.show()


# 4. Road Conditions
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="Road_Condition_F")
plt.title("Accidents by Road Condition Code")
plt.xlabel("Road Condition Code")
plt.ylabel("Number of Accidents")
plt.savefig("reports/graphs/road_conditions.png")
plt.show()


# 5. Weather Conditions
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x="Weather_Conditions_H")
plt.title("Accidents by Weather Condition Code")
plt.xlabel("Weather Code")
plt.ylabel("Number of Accidents")
plt.savefig("reports/graphs/weather.png")
plt.show()


# 6. Accidents by Vehicle Type V1
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x="Vehicle_Type_Involved_J_V1")
plt.title("Accidents by Vehicle Type V1")
plt.xlabel("Vehicle Type Code")
plt.ylabel("Number of Accidents")
plt.savefig("reports/graphs/vehicle_type.png")
plt.show()


# 7. Accidents by Hour
time = pd.to_datetime(
    df["Time_of_Accident"],
    format="%H:%M",
    errors="coerce"
)

df["Accident_Hour"] = time.dt.hour

plt.figure(figsize=(10, 5))
sns.countplot(data=df, x="Accident_Hour")
plt.title("Accidents by Hour of Day")
plt.xlabel("Hour (0-23)")
plt.ylabel("Number of Accidents")
plt.savefig("reports/graphs/accident_hour.png")
plt.show()


print("EDA completed successfully!")
print("Graphs saved in reports/graphs/")


# 8. Severity vs different features

features = [
    "Day_of_Week",
    "Causes_D",
    "Road_Feature_E",
    "Road_Condition_F",
    "Weather_Conditions_H",
    "Vehicle_Type_Involved_J_V1"
]

for feature in features:

    plt.figure(figsize=(9, 5))

    sns.countplot(
        data=df,
        x=feature,
        hue="Accident_Severity_C"
    )

    plt.title(f"{feature} vs Accident Severity")
    plt.xlabel(feature)
    plt.ylabel("Number of Accidents")
    plt.legend(title="Severity Code")

    plt.tight_layout()

    plt.savefig(
        f"reports/graphs/{feature}_vs_severity.png"
    )

    plt.show()


print("Severity relationship analysis completed!")

