import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_csv("data/processed/property_features.csv")

print("Original Shape:", df.shape)

df = df.sample(n=100000, random_state=42)

print("Sampled Shape:", df.shape)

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

print("Encoded Shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

rf_model = RandomForestRegressor(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

gb_model = GradientBoostingRegressor(
    n_estimators=50,
    learning_rate=0.1,
    max_depth=4,
    random_state=42
)

gb_model.fit(X_train, y_train)
gb_preds = gb_model.predict(X_test)


def evaluate_model(name, y_true, preds):
    mae = mean_absolute_error(y_true, preds)
    rmse = np.sqrt(mean_squared_error(y_true, preds))
    r2 = r2_score(y_true, preds)
    mape = np.mean(np.abs((y_true - preds) / y_true)) * 100

    return {
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "MAPE (%)": round(mape, 2)
    }


results = [
    evaluate_model("Random Forest", y_test, rf_preds),
    evaluate_model("Gradient Boosting", y_test, gb_preds)
]

results_df = pd.DataFrame(results)

print("\nMODEL EVALUATION RESULTS")
print(results_df)

results_df.to_csv("evaluation/model_evaluation_results.csv", index=False)

best_model_name = results_df.sort_values(by="RMSE").iloc[0]["Model"]

best_model = rf_model if best_model_name == "Random Forest" else gb_model

print("\nBest Model:", best_model_name)

joblib.dump(best_model, "models/trained/best_price_model.pkl")
joblib.dump(list(X.columns), "models/trained/model_features.pkl")

print("\nBest model saved to models/trained/best_price_model.pkl")
print("Feature columns saved to models/trained/model_features.pkl")

sample_input = X_test.iloc[[0]]
sample_prediction = best_model.predict(sample_input)[0]

print("\nSample Actual Price:", round(y_test.iloc[0], 2))
print("Sample Predicted Price:", round(sample_prediction, 2))