import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

PROCESSED = "data/processed"
EDA_OUTPUT = "eda_outputs"

os.makedirs(EDA_OUTPUT, exist_ok=True)

# Load datasets
property_df = pd.read_csv(os.path.join(PROCESSED, "property_features.csv"), low_memory=False)
rental_df = pd.read_csv(os.path.join(PROCESSED, "rental_features.csv"), low_memory=False)
income_df = pd.read_csv(os.path.join(PROCESSED, "income_features.csv"), low_memory=False)

datasets = {
    "property": property_df,
    "rental": rental_df,
    "income": income_df
}


# =========================
# HELPER FUNCTIONS
# =========================

def basic_overview(name, df):
    print("\n" + "="*80)
    print(f"{name.upper()} DATASET OVERVIEW")
    print("="*80)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    for col in df.columns:
        print("-", col)

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nDescriptive summary:")
    print(df.describe(include="all"))

    print("\nUnique values count:")
    print(df.nunique())

    print("\nSample rows:")
    print(df.head())


def save_bar_chart(df, column, title, filename):
    plt.figure(figsize=(10, 5))
    df[column].value_counts().head(15).plot(kind="bar")
    plt.title(title)
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUTPUT, filename))
    plt.close()


def save_histogram(df, column, title, filename):
    plt.figure(figsize=(10, 5))
    sns.histplot(df[column].dropna(), bins=50, kde=True)
    plt.title(title)
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUTPUT, filename))
    plt.close()


def save_boxplot(df, x_col, y_col, title, filename):
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, x=x_col, y=y_col)
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUTPUT, filename))
    plt.close()


# =========================
# BASIC OVERVIEW FOR ALL
# =========================

for name, df in datasets.items():
    basic_overview(name, df)


# =========================
# PROPERTY EDA
# =========================

print("\n" + "="*80)
print("PROPERTY INSIGHTS")
print("="*80)

print("\nAverage price by state:")
print(property_df.groupby("state")["price"].mean().sort_values(ascending=False))

print("\nMedian price by state:")
print(property_df.groupby("state")["price"].median().sort_values(ascending=False))

print("\nTop 10 suburbs by average property price:")
print(
    property_df.groupby("suburb")["price"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

print("\nProperty type distribution:")
print(property_df["property_type"].value_counts())

print("\nPrice segment distribution:")
print(property_df["price_segment"].value_counts())

save_histogram(
    property_df,
    "price",
    "Property Price Distribution",
    "property_price_distribution.png"
)

save_histogram(
    property_df,
    "price_log",
    "Log Property Price Distribution",
    "property_log_price_distribution.png"
)

save_bar_chart(
    property_df,
    "state",
    "Property Records by State",
    "property_records_by_state.png"
)

save_bar_chart(
    property_df,
    "property_type",
    "Property Type Distribution",
    "property_type_distribution.png"
)

save_bar_chart(
    property_df,
    "price_segment",
    "Property Price Segment Distribution",
    "property_price_segment_distribution.png"
)

save_boxplot(
    property_df,
    "state",
    "price",
    "Property Price by State",
    "property_price_by_state.png"
)

# Yearly average price trend
yearly_price = property_df.groupby("sold_year")["price"].mean().reset_index()

plt.figure(figsize=(10, 5))
sns.lineplot(data=yearly_price, x="sold_year", y="price", marker="o")
plt.title("Average Property Price Over Time")
plt.xlabel("Year")
plt.ylabel("Average Price")
plt.tight_layout()
plt.savefig(os.path.join(EDA_OUTPUT, "property_price_trend.png"))
plt.close()


# =========================
# RENTAL EDA
# =========================

print("\n" + "="*80)
print("RENTAL INSIGHTS")
print("="*80)

print("\nAverage weekly rent by state:")
print(rental_df.groupby("state")["rent_weekly"].mean().sort_values(ascending=False))

print("\nMedian weekly rent by state:")
print(rental_df.groupby("state")["rent_weekly"].median().sort_values(ascending=False))

print("\nTop 10 suburbs by average weekly rent:")
print(
    rental_df.groupby("suburb")["rent_weekly"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

print("\nRental property type distribution:")
print(rental_df["property_type"].value_counts())

print("\nRent segment distribution:")
print(rental_df["rent_segment"].value_counts())

save_histogram(
    rental_df,
    "rent_weekly",
    "Weekly Rent Distribution",
    "rental_weekly_rent_distribution.png"
)

save_histogram(
    rental_df,
    "annual_rent",
    "Annual Rent Distribution",
    "rental_annual_rent_distribution.png"
)

save_bar_chart(
    rental_df,
    "state",
    "Rental Listings by State",
    "rental_records_by_state.png"
)

save_bar_chart(
    rental_df,
    "property_type",
    "Rental Property Type Distribution",
    "rental_property_type_distribution.png"
)

save_bar_chart(
    rental_df,
    "rent_segment",
    "Rental Segment Distribution",
    "rental_segment_distribution.png"
)

save_boxplot(
    rental_df,
    "state",
    "rent_weekly",
    "Weekly Rent by State",
    "rental_weekly_rent_by_state.png"
)

# Bedrooms vs rent
plt.figure(figsize=(10, 5))
sns.boxplot(data=rental_df, x="bedrooms", y="rent_weekly")
plt.title("Weekly Rent by Bedroom Count")
plt.xlabel("Bedrooms")
plt.ylabel("Weekly Rent")
plt.tight_layout()
plt.savefig(os.path.join(EDA_OUTPUT, "rental_rent_by_bedrooms.png"))
plt.close()


# =========================
# INCOME EDA
# =========================

print("\n" + "="*80)
print("INCOME INSIGHTS")
print("="*80)

print("\nAverage median income by state:")
print(income_df.groupby("state")["median_income"].mean().sort_values(ascending=False))

print("\nMedian income by state:")
print(income_df.groupby("state")["median_income"].median().sort_values(ascending=False))

print("\nTop 10 regions by median income:")
print(
    income_df.groupby("region_name")["median_income"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

print("\nIncome segment distribution:")
print(income_df["income_segment"].value_counts())

save_histogram(
    income_df,
    "median_income",
    "Median Income Distribution",
    "income_median_distribution.png"
)

save_histogram(
    income_df,
    "income_log",
    "Log Income Distribution",
    "income_log_distribution.png"
)

save_bar_chart(
    income_df,
    "state",
    "Income Records by State",
    "income_records_by_state.png"
)

save_bar_chart(
    income_df,
    "income_segment",
    "Income Segment Distribution",
    "income_segment_distribution.png"
)

save_boxplot(
    income_df,
    "state",
    "median_income",
    "Median Income by State",
    "income_by_state.png"
)

# Income trend over time
income_trend = income_df.groupby("year")["median_income"].mean().reset_index()

plt.figure(figsize=(10, 5))
sns.lineplot(data=income_trend, x="year", y="median_income", marker="o")
plt.title("Average Median Income Over Time")
plt.xlabel("Year")
plt.ylabel("Median Income")
plt.tight_layout()
plt.savefig(os.path.join(EDA_OUTPUT, "income_trend.png"))
plt.close()


# =========================
# SAVE SUMMARY TEXT FILE
# =========================

summary_path = os.path.join(EDA_OUTPUT, "eda_summary.txt")

with open(summary_path, "w") as f:
    for name, df in datasets.items():
        f.write("\n" + "="*80 + "\n")
        f.write(f"{name.upper()} DATASET SUMMARY\n")
        f.write("="*80 + "\n\n")

        f.write(f"Shape: {df.shape}\n\n")

        f.write("Columns:\n")
        for col in df.columns:
            f.write(f"- {col}\n")

        f.write("\nMissing values:\n")
        f.write(df.isna().sum().to_string())

        f.write("\n\nUnique values:\n")
        f.write(df.nunique().to_string())

        f.write("\n\nDescriptive summary:\n")
        f.write(df.describe(include="all").to_string())

        f.write("\n\n")


print("\nEDA completed successfully.")
print(f"Graphs saved in: {EDA_OUTPUT}/")
print(f"Summary saved as: {summary_path}")