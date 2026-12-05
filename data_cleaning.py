import pandas as pd

# Load original dataset
df = pd.read_csv("data/raw/ETP_4_New_Data_Accidents.csv")

print("Original Dataset Shape:", df.shape)

# Count duplicates
print("Duplicate Rows:", df.duplicated().sum())

# Remove exact duplicate rows
cleaned_df = df.drop_duplicates().copy()

print("\nCleaned Dataset Shape:", cleaned_df.shape)

# Check duplicates again
print("Remaining Duplicates:", cleaned_df.duplicated().sum())

# Save cleaned dataset
cleaned_df.to_csv(
    "data/processed/accidents_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
