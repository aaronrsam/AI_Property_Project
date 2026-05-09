import pandas as pd
import os
import re

RAW = "data/raw"
PROCESSED = "data/processed"

os.makedirs(PROCESSED, exist_ok=True)

rental = pd.read_csv(
    os.path.join(RAW, "australian_rental_market.csv"),
    low_memory=False
)

print("Before cleaning:", rental.shape)


def clean_text(series):
    return series.astype(str).str.upper().str.strip()


def clean_rent(value):
    if pd.isna(value):
        return pd.NA

    value = str(value).replace(",", "")

    numbers = re.findall(r"\d+\.?\d*", value)

    if len(numbers) == 0:
        return pd.NA

    return float(numbers[0])


rental_clean = pd.DataFrame({
    "state": clean_text(rental["state"]),
    "suburb": clean_text(rental["suburb"]),
    "postcode": pd.to_numeric(rental["postcode"], errors="coerce"),
    "rent_weekly": rental["price_display"].apply(clean_rent),
    "property_type": clean_text(rental["propertyType"]),
    "bedrooms": pd.to_numeric(rental["bedrooms"], errors="coerce"),
    "bathrooms": pd.to_numeric(rental["bathrooms"], errors="coerce"),
    "parking": pd.to_numeric(rental["parking_spaces"], errors="coerce"),
    "latitude": pd.to_numeric(rental["latitude"], errors="coerce"),
    "longitude": pd.to_numeric(rental["longitude"], errors="coerce"),
    "source_file": "australian_rental_market.csv"
})


# Standardise property type
property_type_map = {
    "HOUSE": "HOUSE",
    "HOUSES": "HOUSE",
    "APARTMENT": "APARTMENT",
    "APARTMENTS": "APARTMENT",
    "UNIT": "APARTMENT",
    "UNITS": "APARTMENT",
    "FLAT": "APARTMENT",
    "TOWNHOUSE": "TOWNHOUSE",
    "TOWN HOUSE": "TOWNHOUSE",
    "STUDIO": "STUDIO"
}

rental_clean["property_type"] = rental_clean["property_type"].map(
    property_type_map
).fillna(rental_clean["property_type"])

rental_clean["property_type"] = rental_clean["property_type"].replace(
    ["NAN", "NONE", "NULL", "", "NA", "N/A"],
    "UNKNOWN"
)


# Remove bad suburbs
bad_suburbs = [
    "", "NAN", "NONE", "NULL", "UNKNOWN", "NOT AVAILABLE",
    "N/A", "NA", "-", "--", ".", "0"
]

rental_clean = rental_clean[
    ~rental_clean["suburb"].isin(bad_suburbs)
]

rental_clean = rental_clean[
    ~rental_clean["suburb"].str.fullmatch(r"\d+")
]

rental_clean = rental_clean[
    rental_clean["suburb"].str.len() >= 3
]


# Remove missing core values
rental_clean = rental_clean.dropna(subset=[
    "state",
    "suburb",
    "postcode",
    "rent_weekly"
])

rental_clean["postcode"] = rental_clean["postcode"].astype(int)


# Remove unrealistic rent values
rental_clean = rental_clean[
    (rental_clean["rent_weekly"] >= 50) &
    (rental_clean["rent_weekly"] <= 5000)
]


# Clean numeric optional columns
for col in ["bedrooms", "bathrooms", "parking"]:
    rental_clean.loc[rental_clean[col] < 0, col] = pd.NA
    rental_clean.loc[rental_clean[col] > 20, col] = pd.NA


# Remove duplicates
rental_clean = rental_clean.drop_duplicates()

rental_clean = rental_clean.drop_duplicates(
    subset=["state", "suburb", "postcode", "rent_weekly", "property_type", "bedrooms", "bathrooms"],
    keep="first"
)


print("After cleaning:", rental_clean.shape)

print("\nMissing values:")
print(rental_clean.isna().sum())

print("\nProperty type distribution:")
print(rental_clean["property_type"].value_counts())

rental_clean.to_csv(
    os.path.join(PROCESSED, "rental_clean.csv"),
    index=False
)

print("\nSaved: data/processed/rental_clean.csv")