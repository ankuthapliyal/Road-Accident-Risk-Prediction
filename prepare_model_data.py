
import pandas as pd
import os

# 1. Load original dataset
df = pd.read_csv("data/raw/ETP_4_New_Data_Accidents.csv")

print("Original Dataset:", df.shape)

# 2. Remove exact duplicates
df = df.drop_duplicates().copy()

print("After Duplicate Removal:", df.shape)

# 3. Convert Date
df["Date"] = pd.to_datetime(
    df["Date"],
    dayfirst=True,
    errors="coerce"
)

# 4. Convert Time
df["Time_of_Accident"] = pd.to_datetime(
    df["Time_of_Accident"],
    format="%H:%M",
    errors="coerce"
)

# Validate date and time
if df["Date"].isna().any():
    raise ValueError("Invalid dates found!")

if df["Time_of_Accident"].isna().any():
    raise ValueError("Invalid time values found!")

# 5. Generate date-based features
df["Accident_Year"] = df["Date"].dt.year
df["Accident_Month"] = df["Date"].dt.month.astype("string")
df["Accident_Hour"] = (
    df["Time_of_Accident"].dt.hour.astype("string")
)

# Monday = 1, Tuesday = 2 ... Sunday = 7
df["Date_Weekday"] = (
    df["Date"].dt.dayofweek + 1
).astype("string")

# 6. Compare original and derived weekdays
derived_weekday = df["Date"].dt.dayofweek + 1

mismatch = df["Day_of_Week"] != derived_weekday

print("\nWeekday Comparison:")
print("Matching:", (~mismatch).sum())
print("Mismatched:", mismatch.sum())

# Save mismatch report
os.makedirs("reports/tables", exist_ok=True)

df.loc[
    mismatch,
    ["Date", "Day_of_Week"]
].assign(
    Date_Weekday=derived_weekday[mismatch]
).to_csv(
    "reports/tables/weekday_mismatches.csv",
    index=False
)

# 7. Convert categorical columns to strings
categorical_columns = [
    "Date_Weekday",
    "Accident_Month",
    "Accident_Hour",
    "Accident_Location_A",
    "Accident_Location_A_Chainage_km_RoadSide",
    "Causes_D",
    "Road_Feature_E",
    "Road_Condition_F",
    "Weather_Conditions_H",
    "Vehicle_Type_Involved_J_V1",
    "Vehicle_Type_Involved_J_V2"
]

for col in categorical_columns:
    if col not in ["Date_Weekday", "Accident_Month",
                   "Accident_Hour"]:
        df[col] = df[col].astype("Int64").astype("string")

# 8. Handle missing second vehicle information
df["Vehicle_Type_Involved_J_V2"] = (
    df["Vehicle_Type_Involved_J_V2"]
    .fillna("Not recorded / not applicable")
)

# 9. Select features
# Original Day_of_Week is intentionally excluded
selected_columns = [
    "Accident_Year",
    "Accident_Month",
    "Accident_Hour",
    "Date_Weekday",
    "Accident_Location_A",
    "Accident_Location_A_Chainage_km",
    "Accident_Location_A_Chainage_km_RoadSide",
    "Causes_D",
    "Road_Feature_E",
    "Road_Condition_F",
    "Weather_Conditions_H",
    "Vehicle_Type_Involved_J_V1",
    "Vehicle_Type_Involved_J_V2",
    "Accident_Severity_C"
]

model_df = df[selected_columns].copy()

# 10. Save model-ready dataset
model_df.to_csv(
    "data/processed/accidents_model_ready.csv",
    index=False
)

# 11. Final checks
print("\nFinal Dataset Shape:")
print(model_df.shape)

print("\nMissing Values:")
print(model_df.isnull().sum())

print("\nSeverity Distribution:")
print(model_df["Accident_Severity_C"].value_counts().sort_index())

print("\nModel-ready dataset saved successfully!")
