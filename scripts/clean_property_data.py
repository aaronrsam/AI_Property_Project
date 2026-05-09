import pandas as pd
import os

RAW = "data/raw"
PROCESSED = "data/processed"

os.makedirs(PROCESSED, exist_ok=True)


def clean_text(series):
    return series.astype(str).str.upper().str.strip()


def clean_price(series):
    return (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace(["", "nan", "None"], pd.NA)
        .astype(float)
    )


def save_clean(df, filename):
    path = os.path.join(PROCESSED, filename)
    df.to_csv(path, index=False)
    print("Saved:", filename, "| Shape:", df.shape)


# PERTH
perth = pd.read_csv(os.path.join(RAW, "all_perth_310121.csv"), low_memory=False)

perth_clean = pd.DataFrame({
    "state": "WA",
    "suburb": clean_text(perth["SUBURB"]),
    "postcode": perth["POSTCODE"],
    "price": clean_price(perth["PRICE"]),
    "sold_date": pd.to_datetime(perth["DATE_SOLD"], errors="coerce"),
    "property_type": pd.NA,
    "bedrooms": perth["BEDROOMS"],
    "bathrooms": perth["BATHROOMS"],
    "parking": perth["GARAGE"],
    "land_area": perth["LAND_AREA"],
    "floor_area": perth["FLOOR_AREA"],
    "distance_to_cbd": perth["CBD_DIST"],
    "source_file": "all_perth_310121.csv"
})

save_clean(perth_clean, "perth_property_clean.csv")


# NSW CURRENT
nsw = pd.read_csv(os.path.join(RAW, "nsw_property_data.csv"), low_memory=False)

nsw_clean = pd.DataFrame({
    "state": "NSW",
    "suburb": clean_text(nsw["council_name"]),   # treating council_name as suburb
    "postcode": nsw["post_code"],
    "price": clean_price(nsw["purchase_price"]),
    "sold_date": pd.to_datetime(nsw["contract_date"], errors="coerce"),
    "property_type": nsw["property_type"],
    "bedrooms": pd.NA,
    "bathrooms": pd.NA,
    "parking": pd.NA,
    "land_area": nsw["area"],
    "floor_area": pd.NA,
    "distance_to_cbd": pd.NA,
    "source_file": "nsw_property_data.csv"
})

save_clean(nsw_clean, "nsw_property_clean.csv")


# NSW ARCHIVED
nsw_archived = pd.read_csv(os.path.join(RAW, "nsw_property_archived_data.csv"), low_memory=False)

nsw_archived_clean = pd.DataFrame({
    "state": "NSW",
    "suburb": clean_text(nsw_archived["council_name"]),   # treating council_name as suburb
    "postcode": nsw_archived["post_code"],
    "price": clean_price(nsw_archived["purchase_price"]),
    "sold_date": pd.to_datetime(nsw_archived["contract_date"], errors="coerce"),
    "property_type": nsw_archived["property_type"],
    "bedrooms": pd.NA,
    "bathrooms": pd.NA,
    "parking": pd.NA,
    "land_area": nsw_archived["area"],
    "floor_area": pd.NA,
    "distance_to_cbd": pd.NA,
    "source_file": "nsw_property_archived_data.csv"
})

save_clean(nsw_archived_clean, "nsw_property_archived_clean.csv")


# MELBOURNE CITY
mel_city = pd.read_csv(os.path.join(RAW, "Property Sales of Melbourne City.csv"), low_memory=False)

mel_city_clean = pd.DataFrame({
    "state": "VIC",
    "suburb": clean_text(mel_city["Suburb"]),
    "postcode": mel_city["Postcode"],
    "price": clean_price(mel_city["Price"]),
    "sold_date": pd.to_datetime(mel_city["Date"], errors="coerce"),
    "property_type": mel_city["Type"],
    "bedrooms": mel_city["Bedroom2"],
    "bathrooms": mel_city["Bathroom"],
    "parking": mel_city["Car"],
    "land_area": mel_city["Landsize"],
    "floor_area": mel_city["BuildingArea"],
    "distance_to_cbd": mel_city["Distance"],
    "source_file": "Property Sales of Melbourne City.csv"
})

save_clean(mel_city_clean, "melbourne_city_property_clean.csv")


# MELBOURNE HOUSING
mel = pd.read_csv(os.path.join(RAW, "Melbourne_housing.csv"), low_memory=False)

mel_clean = pd.DataFrame({
    "state": "VIC",
    "suburb": clean_text(mel["Suburb"]),
    "postcode": mel["Postcode"],
    "price": clean_price(mel["Price"]),
    "sold_date": pd.to_datetime(mel["Date"], errors="coerce"),
    "property_type": mel["Type"],
    "bedrooms": mel["Bedroom"],
    "bathrooms": mel["Bathroom"],
    "parking": mel["Car"],
    "land_area": mel["Landsize"],
    "floor_area": mel["BuildingArea"],
    "distance_to_cbd": mel["Distance"],
    "source_file": "Melbourne_housing.csv"
})

save_clean(mel_clean, "melbourne_property_clean.csv")


print("DONE: all 5 property datasets cleaned.")
