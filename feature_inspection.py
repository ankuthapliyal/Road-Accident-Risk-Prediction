
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/accidents_cleaned.csv")

print("Dataset Shape:", df.shape)

# 1. Accident Location
print("\n--- Accident Location ---")
print(df["Accident_Location_A"].value_counts(dropna=False))

# 2. Road Chainage
print("\n--- Chainage Statistics ---")
print(df["Accident_Location_A_Chainage_km"].describe())

# 3. Road Side
print("\n--- Road Side ---")
print(
    df["Accident_Location_A_Chainage_km_RoadSide"]
    .value_counts(dropna=False)
)

# 4. Second Vehicle
print("\n--- Vehicle Type V2 ---")
print(df["Vehicle_Type_Involved_J_V2"].value_counts(dropna=False))

print(
    "\nV2 Missing Percentage:",
    df["Vehicle_Type_Involved_J_V2"].isnull().mean() * 100
)

# 5. Date validation
print("\n--- Date Analysis ---")

dates = pd.to_datetime(
    df["Date"],
    dayfirst=True,
    errors="coerce"
)

print("Valid Dates:", dates.notna().sum())
print("Invalid Dates:", dates.isna().sum())

# 6. Time validation
print("\n--- Time Analysis ---")

times = pd.to_datetime(
    df["Time_of_Accident"],
    format="%H:%M",
    errors="coerce"
)

print("Valid Times:", times.notna().sum())
print("Invalid Times:", times.isna().sum())

print("\nFeature inspection completed!")
