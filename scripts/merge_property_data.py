import pandas as pd
import os

PROCESSED = "data/processed"

files = [
    "perth_property_clean.csv",
    "nsw_property_clean.csv",
    "nsw_property_archived_clean.csv",
    "melbourne_city_property_clean.csv",
    "melbourne_property_clean.csv"
]

dfs = []

for file in files:
    path = os.path.join(PROCESSED, file)
    df = pd.read_csv(path, low_memory=False)
    print(f"Loaded {file} | Shape: {df.shape}")
    dfs.append(df)

# Merge datasets
property_master = pd.concat(dfs, ignore_index=True)

print("\nBefore cleaning:", property_master.shape)


# =========================
# 1. CLEAN TEXT
# =========================

property_master["state"] = property_master["state"].astype(str).str.upper().str.strip()

property_master["suburb"] = (
    property_master["suburb"]
    .astype(str)
    .str.upper()
    .str.strip()
)

bad_suburbs = [
    "", "NAN", "NONE", "NULL", "UNKNOWN", "NOT AVAILABLE",
    "N/A", "NA", "-", "--", ".", "0"
]

property_master = property_master[
    ~property_master["suburb"].isin(bad_suburbs)
]

property_master = property_master[
    ~property_master["suburb"].str.fullmatch(r"\d+")
]

property_master = property_master[
    property_master["suburb"].str.len() >= 3
]


# =========================
# 2. CLEAN PRICE
# =========================

property_master["price"] = pd.to_numeric(property_master["price"], errors="coerce")

property_master = property_master.dropna(subset=["price"])

property_master = property_master[
    (property_master["price"] >= 50000) &
    (property_master["price"] <= 10000000)
]


# =========================
# 3. CLEAN DATE
# =========================

property_master["sold_date"] = pd.to_datetime(property_master["sold_date"], errors="coerce")

property_master = property_master.dropna(subset=["sold_date"])

property_master["sold_year"] = property_master["sold_date"].dt.year
property_master["sold_month_name"] = property_master["sold_date"].dt.month_name()

property_master = property_master[
    (property_master["sold_year"] >= 2000) &
    (property_master["sold_year"] <= 2026)
]


# =========================
# 4. CLEAN POSTCODE
# =========================

property_master["postcode"] = pd.to_numeric(property_master["postcode"], errors="coerce")

property_master = property_master.dropna(subset=["postcode"])

property_master["postcode"] = property_master["postcode"].astype(int)


# =========================
# 5. STANDARDISE PROPERTY TYPE
# =========================

property_master["property_type"] = (
    property_master["property_type"]
    .astype(str)
    .str.upper()
    .str.strip()
)

property_type_map = {
    "H": "HOUSE",
    "HOUSE": "HOUSE",
    "HOUSES": "HOUSE",
    "DETACHED": "HOUSE",

    "U": "APARTMENT",
    "UNIT": "APARTMENT",
    "UNITS": "APARTMENT",
    "APARTMENT": "APARTMENT",
    "FLAT": "APARTMENT",

    "T": "TOWNHOUSE",
    "TOWNHOUSE": "TOWNHOUSE",
    "TOWN HOUSE": "TOWNHOUSE",

    "V": "VACANT LAND",
    "VACANT LAND": "VACANT LAND",
    "LAND": "VACANT LAND"
}

property_master["property_type"] = property_master["property_type"].map(
    property_type_map
).fillna(property_master["property_type"])

property_master["property_type"] = property_master["property_type"].replace(
    ["NAN", "NONE", "NULL", "", "NA", "N/A"],
    "UNKNOWN"
)


# =========================
# 6. FILL MISSING PROPERTY TYPE (PRICE-BASED)
# =========================

# First: ensure missing values are properly marked
property_master["property_type"] = property_master["property_type"].replace(
    ["NAN", "NONE", "NULL", "", "NA", "N/A"],
    pd.NA
)

# Separate known data
known = property_master[
    property_master["property_type"].isin(["HOUSE", "APARTMENT"])
]

house_median = known[known["property_type"] == "HOUSE"]["price"].median()
apartment_median = known[known["property_type"] == "APARTMENT"]["price"].median()

threshold = (house_median + apartment_median) / 2

print("\nHouse median:", house_median)
print("Apartment median:", apartment_median)
print("Threshold used:", threshold)

# Apply fill to BOTH NaN and UNKNOWN
def infer_property_type(row):
    if pd.isna(row["property_type"]) or row["property_type"] == "UNKNOWN":
        if row["price"] >= threshold:
            return "HOUSE"
        else:
            return "APARTMENT"
    return row["property_type"]

property_master["property_type"] = property_master.apply(infer_property_type, axis=1)

# =========================
# 7. REMOVE DUPLICATES
# =========================

property_master = property_master.drop_duplicates()

property_master = property_master.drop_duplicates(
    subset=["state", "suburb", "postcode", "price", "sold_date", "property_type"],
    keep="first"
)


# =========================
# 8. FINAL COLUMNS
# =========================

final_columns = [
    "state",
    "suburb",
    "postcode",
    "price",
    "sold_date",
    "sold_year",
    "sold_month_name",
    "property_type",
    "source_file"
]

property_master = property_master[final_columns]


# =========================
# 9. OUTPUT
# =========================

print("\nAfter cleaning:", property_master.shape)

print("\nProperty type distribution:")
print(property_master["property_type"].value_counts())

property_master.to_csv(
    os.path.join(PROCESSED, "property_master_clean.csv"),
    index=False
)

print("\nSaved: data/processed/property_master_clean.csv")