import pandas as pd
import os

PROCESSED = "data/processed"
KG_OUTPUT = "data/processed/kg"

os.makedirs(KG_OUTPUT, exist_ok=True)

property_df = pd.read_csv(os.path.join(PROCESSED, "property_features.csv"), low_memory=False)
rental_df = pd.read_csv(os.path.join(PROCESSED, "rental_features.csv"), low_memory=False)
income_df = pd.read_csv(os.path.join(PROCESSED, "income_features.csv"), low_memory=False)

# =========================
# 1. SUBURB NODES
# =========================

suburb_nodes = property_df[["state", "suburb", "postcode"]].drop_duplicates()

suburb_nodes["suburb_id"] = (
    suburb_nodes["state"].astype(str) + "_" +
    suburb_nodes["suburb"].astype(str).str.replace(" ", "_") + "_" +
    suburb_nodes["postcode"].astype(str)
)

suburb_nodes = suburb_nodes[["suburb_id", "suburb", "state", "postcode"]]

suburb_nodes.to_csv(
    os.path.join(KG_OUTPUT, "kg_suburb_nodes.csv"),
    index=False
)


# =========================
# 2. PROPERTY TYPE NODES
# =========================

property_type_nodes = property_df[["property_type"]].drop_duplicates()
property_type_nodes["property_type_id"] = (
    "PROPERTY_TYPE_" +
    property_type_nodes["property_type"].astype(str).str.replace(" ", "_")
)

property_type_nodes = property_type_nodes[
    ["property_type_id", "property_type"]
]

property_type_nodes.to_csv(
    os.path.join(KG_OUTPUT, "kg_property_type_nodes.csv"),
    index=False
)


# =========================
# 3. INCOME REGION NODES
# =========================

income_region_nodes = income_df[["region_code", "region_name", "state"]].drop_duplicates()

income_region_nodes = income_region_nodes.rename(
    columns={"region_code": "region_id"}
)

income_region_nodes.to_csv(
    os.path.join(KG_OUTPUT, "kg_income_region_nodes.csv"),
    index=False
)


# =========================
# 4. RENTAL NODES
# =========================

rental_summary = rental_df.groupby(
    ["state", "suburb", "postcode"],
    as_index=False
).agg(
    avg_weekly_rent=("rent_weekly", "mean"),
    median_weekly_rent=("rent_weekly", "median"),
    avg_annual_rent=("annual_rent", "mean"),
    rental_listing_count=("rent_weekly", "count")
)

rental_summary["rental_id"] = (
    "RENTAL_" +
    rental_summary["state"].astype(str) + "_" +
    rental_summary["suburb"].astype(str).str.replace(" ", "_") + "_" +
    rental_summary["postcode"].astype(str)
)

rental_nodes = rental_summary[
    [
        "rental_id",
        "suburb",
        "state",
        "postcode",
        "avg_weekly_rent",
        "median_weekly_rent",
        "avg_annual_rent",
        "rental_listing_count"
    ]
]

rental_nodes.to_csv(
    os.path.join(KG_OUTPUT, "kg_rental_nodes.csv"),
    index=False
)


# =========================
# 5. SUBURB → STATE EDGES
# =========================

suburb_state_edges = suburb_nodes[["suburb_id", "state"]].drop_duplicates()

suburb_state_edges = suburb_state_edges.rename(
    columns={
        "suburb_id": "source",
        "state": "target"
    }
)

suburb_state_edges["relationship"] = "LOCATED_IN"

suburb_state_edges.to_csv(
    os.path.join(KG_OUTPUT, "kg_suburb_located_in_state_edges.csv"),
    index=False
)


# =========================
# 6. SUBURB → PROPERTY TYPE EDGES
# =========================

suburb_property = property_df[["state", "suburb", "postcode", "property_type"]].drop_duplicates()

suburb_property["source"] = (
    suburb_property["state"].astype(str) + "_" +
    suburb_property["suburb"].astype(str).str.replace(" ", "_") + "_" +
    suburb_property["postcode"].astype(str)
)

suburb_property["target"] = (
    "PROPERTY_TYPE_" +
    suburb_property["property_type"].astype(str).str.replace(" ", "_")
)

suburb_property["relationship"] = "HAS_PROPERTY_TYPE"

suburb_property_edges = suburb_property[
    ["source", "target", "relationship"]
].drop_duplicates()

suburb_property_edges.to_csv(
    os.path.join(KG_OUTPUT, "kg_suburb_has_property_type_edges.csv"),
    index=False
)


# =========================
# 7. SUBURB → RENTAL EDGES
# =========================

suburb_rental_edges = rental_summary.copy()

suburb_rental_edges["source"] = (
    suburb_rental_edges["state"].astype(str) + "_" +
    suburb_rental_edges["suburb"].astype(str).str.replace(" ", "_") + "_" +
    suburb_rental_edges["postcode"].astype(str)
)

suburb_rental_edges["target"] = suburb_rental_edges["rental_id"]
suburb_rental_edges["relationship"] = "HAS_RENTAL_MARKET"

suburb_rental_edges = suburb_rental_edges[
    ["source", "target", "relationship"]
].drop_duplicates()

suburb_rental_edges.to_csv(
    os.path.join(KG_OUTPUT, "kg_suburb_has_rental_market_edges.csv"),
    index=False
)


# =========================
# 8. REGION → STATE EDGES
# =========================

region_state_edges = income_region_nodes[["region_id", "state"]].drop_duplicates()

region_state_edges = region_state_edges.rename(
    columns={
        "region_id": "source",
        "state": "target"
    }
)

region_state_edges["relationship"] = "BELONGS_TO_STATE"

region_state_edges.to_csv(
    os.path.join(KG_OUTPUT, "kg_region_belongs_to_state_edges.csv"),
    index=False
)


# =========================
# SUMMARY
# =========================

print("Knowledge Graph node and edge datasets created successfully.")
print("\nSaved in:", KG_OUTPUT)

print("\nNode files:")
print("- kg_suburb_nodes.csv:", suburb_nodes.shape)
print("- kg_property_type_nodes.csv:", property_type_nodes.shape)
print("- kg_income_region_nodes.csv:", income_region_nodes.shape)
print("- kg_rental_nodes.csv:", rental_nodes.shape)

print("\nEdge files:")
print("- kg_suburb_located_in_state_edges.csv:", suburb_state_edges.shape)
print("- kg_suburb_has_property_type_edges.csv:", suburb_property_edges.shape)
print("- kg_suburb_has_rental_market_edges.csv:", suburb_rental_edges.shape)
print("- kg_region_belongs_to_state_edges.csv:", region_state_edges.shape)