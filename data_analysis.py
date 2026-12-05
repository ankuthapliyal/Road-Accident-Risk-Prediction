
import pandas as pd

df = pd.read_csv("data/raw/ETP_4_New_Data_Accidents.csv")

# 1. Accident severity distribution
print("\n--- Accident Severity ---")
print(df["Accident_Severity_C"].value_counts(dropna=False).sort_index())

# 2. Day of week distribution
print("\n--- Day of Week ---")
print(df["Day_of_Week"].value_counts(dropna=False).sort_index())

# 3. Accident causes
print("\n--- Accident Causes ---")
print(df["Causes_D"].value_counts(dropna=False).sort_index())

# 4. Road features
print("\n--- Road Features ---")
print(df["Road_Feature_E"].value_counts(dropna=False).sort_index())

# 5. Road conditions
print("\n--- Road Conditions ---")
print(df["Road_Condition_F"].value_counts(dropna=False).sort_index())

# 6. Weather conditions
print("\n--- Weather Conditions ---")
print(df["Weather_Conditions_H"].value_counts(dropna=False).sort_index())

# 7. Vehicle types
print("\n--- Vehicle Type V1 ---")
print(df["Vehicle_Type_Involved_J_V1"].value_counts(dropna=False).sort_index())

print("\n--- Vehicle Type V2 ---")
print(df["Vehicle_Type_Involved_J_V2"].value_counts(dropna=False).sort_index())

# 8. Duplicate records
print("\n--- Duplicate Records ---")
print(df.duplicated().sum())

# 9. Date range
print("\n--- Date Range ---")
dates = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
print("Start Date:", dates.min())
print("End Date:", dates.max())


# 10. Duplicate analysis
print("\n--- Duplicate Analysis ---")

print("Total rows:", len(df))
print("Unique rows:", len(df.drop_duplicates()))
print("Duplicate rows:", df.duplicated().sum())

# Show repeated records
print("\n--- Most Repeated Records ---")
print(df.value_counts(dropna=False).head(10))

# Display some duplicate examples
print("\n--- Duplicate Examples ---")
duplicates = df[df.duplicated(keep=False)]
print(duplicates.head(20).to_string(index=False))

# Check severity distribution in duplicate records
print("\n--- Duplicate Records by Severity ---")
print(
    df.loc[df.duplicated(keep=False), "Accident_Severity_C"]
    .value_counts()
    .sort_index()
)



# Duplicate frequency analysis

print("\n--- Exact Duplicate Frequency ---")

frequency = df.value_counts(dropna=False)

# Most repeated complete records
print("\nTop 10 repeated records:")
print(frequency[frequency > 1].head(10).to_string())

# How many records occur 1, 2, 3 or more times?
print("\nFrequency distribution:")
print(frequency.value_counts().sort_index().to_string())

# Show one exact duplicate group
if (frequency > 1).any():
    sample_record = frequency[frequency > 1].index[0]

    print("\nOne repeated record:")
    print(sample_record)

    print("\nAll occurrences of this record:")
    print(df[
        (df == pd.Series(sample_record, index=df.columns)).all(axis=1)
    ].to_string(index=False))
