import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split


# =========================
# LOAD DATA AND MODEL
# =========================

df = pd.read_csv("data/processed/property_features.csv")

df = df.sample(n=100000, random_state=42)

model = joblib.load("models/trained/best_price_model.pkl")
model_features = joblib.load("models/trained/model_features.pkl")


# =========================
# PREPARE FEATURES
# =========================

features = [
    "state",
    "suburb",
    "postcode",
    "sold_year",
    "sold_month_name",
    "property_type"
]

target = "price"

X = df[features]
y = df[target]

X = pd.get_dummies(X, drop_first=True)

# Align columns with trained model
X = X.reindex(columns=model_features, fill_value=0)

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

preds = model.predict(X_test)


# =========================
# GRAPH 1: ACTUAL VS PREDICTED
# =========================

plt.figure(figsize=(8, 6))
plt.scatter(y_test, preds, alpha=0.3, s=10)

min_price = min(y_test.min(), preds.min())
max_price = max(y_test.max(), preds.max())

plt.plot([min_price, max_price], [min_price, max_price], linestyle="--")

plt.xlabel("Actual Price (AUD)")
plt.ylabel("Predicted Price (AUD)")
plt.title("Actual vs Predicted Property Prices")
plt.tight_layout()
plt.savefig("evaluation/actual_vs_predicted.png", dpi=300)
plt.close()

print("Saved: evaluation/actual_vs_predicted.png")


# =========================
# GRAPH 2: MODEL COMPARISON
# =========================

results_df = pd.read_csv("evaluation/model_evaluation_results.csv")

plt.figure(figsize=(8, 6))
plt.bar(results_df["Model"], results_df["RMSE"])
plt.xlabel("Model")
plt.ylabel("RMSE")
plt.title("Model Comparison by RMSE")
plt.tight_layout()
plt.savefig("evaluation/model_comparison_rmse.png", dpi=300)
plt.close()

print("Saved: evaluation/model_comparison_rmse.png")


# =========================
# GRAPH 3: FEATURE IMPORTANCE
# =========================

if hasattr(model, "feature_importances_"):
    importance_df = pd.DataFrame({
        "Feature": model_features,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(15)

    plt.figure(figsize=(10, 6))
    plt.barh(importance_df["Feature"], importance_df["Importance"])
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Top 15 Feature Importances")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig("evaluation/feature_importance.png", dpi=300)
    plt.close()

    importance_df.to_csv("evaluation/feature_importance.csv", index=False)

    print("Saved: evaluation/feature_importance.png")
    print("Saved: evaluation/feature_importance.csv")
else:
    print("Feature importance is not available for this model.")