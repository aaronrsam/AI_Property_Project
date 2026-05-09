import pandas as pd

path = "data/processed/property_master_clean.csv"

df = pd.read_csv(path, low_memory=False)

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nRows by source file:")
print(df["source_file"].value_counts(dropna=False))

print("\nRows by state:")
print(df["state"].value_counts(dropna=False))

print("\nProperty type by source file:")
print(pd.crosstab(df["source_file"], df["property_type"], dropna=False))

print("\nSample Melbourne rows:")
print(
    df[df["source_file"].str.contains("Melbourne", case=False, na=False)]
    .head(10)
)

print("\nSample WA rows:")
print(
    df[df["state"] == "WA"]
    .head(10)
)