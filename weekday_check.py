
import pandas as pd

# Load original data
df = pd.read_csv("data/raw/ETP_4_New_Data_Accidents.csv")

# Remove exact duplicate records
df = df.drop_duplicates().copy()

# Parse dates in day/month/year format
dates = pd.to_datetime(
    df["Date"].astype(str).str.strip(),
    dayfirst=True,
    errors="coerce"
)

# Mapping 1: Sunday=1, Monday=2 ... Saturday=7
sunday_first = ((dates.dt.dayofweek + 1) % 7) + 1

# Mapping 2: Monday=1, Tuesday=2 ... Sunday=7
monday_first = dates.dt.dayofweek + 1

# Check mismatches
mismatch_sunday = (
    sunday_first != df["Day_of_Week"]
).sum()

mismatch_monday = (
    monday_first != df["Day_of_Week"]
).sum()

print("Valid dates:", dates.notna().sum())

print("\nSunday=1 Mapping Mismatches:")
print(mismatch_sunday)

print("\nMonday=1 Mapping Mismatches:")
print(mismatch_monday)

# Show actual weekday comparison
comparison = pd.DataFrame({
    "Original_Date": df["Date"],
    "Original_Day_Code": df["Day_of_Week"],
    "Parsed_Date": dates.dt.strftime("%Y-%m-%d"),
    "Actual_Weekday": dates.dt.day_name(),
    "Expected_Sunday_1": sunday_first
})

# Display only mismatched records
mismatches = comparison[
    sunday_first.notna()
    & (sunday_first != df["Day_of_Week"])
]

print("\nFirst 25 Mismatched Records:")
print(mismatches.head(25).to_string(index=False))

# Comparison table
print("\nWeekday Cross Tabulation:")
print(pd.crosstab(
    df["Day_of_Week"],
    sunday_first,
    rownames=["Original Code"],
    colnames=["Date Derived Code"]
))
