import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/ETP_4_New_Data_Accidents.csv")

# Dataset shape
print("Dataset Shape:")
print(df.shape)

# First 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())
