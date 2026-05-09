import pandas as pd
import os

RAW = "data/raw"
PROCESSED = "data/processed"

os.makedirs(PROCESSED, exist_ok=True)

file_name = "Australian Income Data by Region Summarised 2011-2023.csv"
income = pd.read_csv(os.path.join(RAW, file_name), low_memory=False)

print("Before cleaning:", income.shape)


def clean_number(series):
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("-", "", regex=False)
        .str.strip()
        .replace("", pd.NA)
        .astype(float)
    )


def get_state_from_code(code, label):
    code = str(code).strip()
    label = str(label).strip().upper()

    # remove Australia-level rows later
    if code == "AUS" or label == "AUSTRALIA":
        return pd.NA

    direct_map = {
        "NEW SOUTH WALES": "NSW",
        "VICTORIA": "VIC",
        "QUEENSLAND": "QLD",
        "SOUTH AUSTRALIA": "SA",
        "WESTERN AUSTRALIA": "WA",
        "TASMANIA": "TAS",
        "NORTHERN TERRITORY": "NT",
        "AUSTRALIAN CAPITAL TERRITORY": "ACT",
        "OTHER TERRITORIES": "OT"
    }

    if label in direct_map:
        return direct_map[label]

    # ABS code mapping
    if code.startswith("1"):
        return "NSW"
    elif code.startswith("2"):
        return "VIC"
    elif code.startswith("3"):
        return "QLD"
    elif code.startswith("4"):
        return "SA"
    elif code.startswith("5"):
        return "WA"
    elif code.startswith("6"):
        return "TAS"
    elif code.startswith("7"):
        return "NT"
    elif code.startswith("8"):
        return "ACT"
    elif code.startswith("9"):
        return "OT"

    return "UNKNOWN"


income_clean = pd.DataFrame({
    "region_code": income["Code"].astype(str).str.strip(),
    "region_name": income["Label"].astype(str).str.upper().str.strip(),
    "state": income.apply(lambda row: get_state_from_code(row["Code"], row["Label"]), axis=1),
    "year": pd.to_numeric(income["Year"], errors="coerce"),
    "income_earners_count": clean_number(income["Employee income earners (no.)"]),
    "median_age": clean_number(income["Employee income earners - median age (years)"]),
    "total_income_million": clean_number(income["Total employee income ($m)"]),
    "median_income": clean_number(income["Median employee income ($)"]),
    "mean_income": clean_number(income["Mean employee income ($)"]),
    "main_income_source_pct": clean_number(income["Employee income as main source of income (%)"])
})


# Remove Australia rows
income_clean = income_clean[
    income_clean["region_name"] != "AUSTRALIA"
]

# Remove unknown states
income_clean = income_clean[income_clean["state"] != "UNKNOWN"]
income_clean = income_clean.dropna(subset=["state"])

# Remove useless rows (no income info)
income_clean = income_clean.dropna(
    subset=["median_income", "mean_income"],
    how="all"
)

# Keep good years
income_clean = income_clean[
    (income_clean["year"] >= 2016) &
    (income_clean["year"] <= 2022)
]

income_clean["year"] = income_clean["year"].astype(int)

# Remove duplicates
income_clean = income_clean.drop_duplicates()


print("After cleaning:", income_clean.shape)

print("\nState distribution:")
print(income_clean["state"].value_counts())

print("\nMissing values:")
print(income_clean.isna().sum())

income_clean.to_csv(
    os.path.join(PROCESSED, "income_clean.csv"),
    index=False
)

print("\nSaved: data/processed/income_clean.csv")