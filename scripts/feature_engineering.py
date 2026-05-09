import pandas as pd
import numpy as np
import os

PROCESSED = "data/processed"

# Load cleaned datasets
property_df = pd.read_csv(os.path.join(PROCESSED, "property_master_clean.csv"), low_memory=False)
rental_df = pd.read_csv(os.path.join(PROCESSED, "rental_clean.csv"), low_memory=False)
income_df = pd.read_csv(os.path.join(PROCESSED, "income_clean.csv"), low_memory=False)

print("Property shape before:", property_df.shape)
print("Rental shape before:", rental_df.shape)
print("Income shape before:", income_df.shape)


# =========================
# 1. PROPERTY FEATURES
# =========================

property_df["price_log"] = np.log1p(property_df["price"])

property_df["price_segment"] = pd.cut(
    property_df["price"],
    bins=[0, 500000, 1000000, float("inf")],
    labels=["LOW", "MID", "HIGH"]
)


# =========================
# 2. RENTAL FEATURES
# =========================

rental_df["annual_rent"] = rental_df["rent_weekly"] * 52

rental_df["rent_segment"] = pd.cut(
    rental_df["rent_weekly"],
    bins=[0, 300, 700, float("inf")],
    labels=["LOW", "MID", "HIGH"]
)


# =========================
# 3. INCOME FEATURES
# =========================

income_df["income_log"] = np.log1p(income_df["median_income"])

income_df["income_segment"] = pd.cut(
    income_df["median_income"],
    bins=[0, 50000, 90000, float("inf")],
    labels=["LOW", "MID", "HIGH"]
)


# =========================
# SAVE FEATURE DATASETS
# =========================

property_df.to_csv(
    os.path.join(PROCESSED, "property_features.csv"),
    index=False
)

rental_df.to_csv(
    os.path.join(PROCESSED, "rental_features.csv"),
    index=False
)

income_df.to_csv(
    os.path.join(PROCESSED, "income_features.csv"),
    index=False
)

print("\nSaved:")
print("- property_features.csv")
print("- rental_features.csv")
print("- income_features.csv")

print("\nProperty shape after:", property_df.shape)
print("Rental shape after:", rental_df.shape)
print("Income shape after:", income_df.shape)

print("\nProperty feature sample:")
print(property_df.head())

print("\nRental feature sample:")
print(rental_df.head())

print("\nIncome feature sample:")
print(income_df.head())