import pandas as pd
import os

RAW = "data/raw"

file_name = "Australian Income Data by Region Summarised 2011-2023.csv"
path = os.path.join(RAW, file_name)

income = pd.read_csv(path, low_memory=False)

print("Shape:", income.shape)

print("\nColumns:")
for col in income.columns:
    print("-", col)

print("\nFirst 10 rows:")
print(income.head(10))

print("\nSample unique Label values:")
print(income["Label"].dropna().unique()[:30])

print("\nYear values:")
print(income["Year"].value_counts().sort_index())

print("\nMissing values:")
print(income.isna().sum())