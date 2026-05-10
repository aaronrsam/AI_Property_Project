"""
Price Predictor module for the AI Property Investment Advisor.

Trains and evaluates three models on property_features.csv:
  1. Random Forest  (baseline)
  2. XGBoost        (brief requirement)
  3. LSTM (PyTorch) (brief requirement — state-level monthly trend forecasting)

Run standalone to train all models:
    python -m property_advisor.modules.price_predictor
"""

from __future__ import annotations

import os
import pickle
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None  # type: ignore[misc,assignment]

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# Paths
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "property_features.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models", "trained")
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")


# ============================================================
# LSTM Model Definition (PyTorch)
# ============================================================

if TORCH_AVAILABLE:

    class LSTMPriceModel(nn.Module):
        """LSTM for time-series price trend prediction."""

        def __init__(self, input_size: int = 1, hidden_size: int = 64):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc1 = nn.Linear(hidden_size, 32)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(32, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            lstm_out, _ = self.lstm(x)
            last_hidden = lstm_out[:, -1, :]
            out = self.relu(self.fc1(last_hidden))
            return self.fc2(out)


# ============================================================
# Data Loading & Preparation
# ============================================================

def load_property_data(
    data_path: str = DATA_PATH,
    sample_frac: Optional[float] = None,
) -> pd.DataFrame:
    """Load and basic-clean property_features.csv."""
    print(f"  Loading data from {data_path} ...")
    df = pd.read_csv(data_path, low_memory=False)

    # Drop rows with missing target
    df = df.dropna(subset=["price"])

    # Remove extreme outliers (top/bottom 1%)
    q_low = df["price"].quantile(0.01)
    q_high = df["price"].quantile(0.99)
    df = df[(df["price"] >= q_low) & (df["price"] <= q_high)]

    if sample_frac and sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42)

    print(f"  Loaded {len(df):,} rows")
    return df


def prepare_tabular_features(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, LabelEncoder]]:
    """Encode categorical features for tabular models (RF, XGBoost).

    Features used:
        state, suburb, postcode, property_type, sold_year, sold_month_name
    Target:
        price
    """
    feature_cols = ["state", "suburb", "postcode", "property_type", "sold_year", "sold_month_name"]

    # Ensure all feature cols exist
    for col in feature_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    work = df[feature_cols + ["price"]].copy()
    work = work.dropna()

    encoders: Dict[str, LabelEncoder] = {}
    cat_cols = ["state", "suburb", "property_type", "sold_month_name"]
    for col in cat_cols:
        le = LabelEncoder()
        work[col] = le.fit_transform(work[col].astype(str))
        encoders[col] = le

    X = work[feature_cols].values.astype(np.float32)
    y = work["price"].values.astype(np.float32)
    return X, y, encoders


def prepare_lstm_sequences(
    df: pd.DataFrame, seq_len: int = 12
) -> Tuple[np.ndarray, np.ndarray, MinMaxScaler, LabelEncoder]:
    """Create rolling monthly sequences per state for LSTM.

    Aggregate to (state, year, month_name) → median price, convert
    month names to numbers on the small aggregated frame, then create
    sliding windows of `seq_len` months to predict the next month.
    """
    month_map = {
        "January": 1, "February": 2, "March": 3, "April": 4,
        "May": 5, "June": 6, "July": 7, "August": 8,
        "September": 9, "October": 10, "November": 11, "December": 12,
    }

    # Aggregate on the raw columns first (avoids copying 3.4M rows)
    print("    Aggregating monthly medians ...")
    agg = (
        df.groupby(["state", "sold_year", "sold_month_name"])["price"]
        .median()
        .reset_index()
    )
    # Map month names → numbers on the small aggregated frame (~few hundred rows)
    agg["sold_month_num"] = agg["sold_month_name"].map(month_map)
    agg = agg.dropna(subset=["sold_month_num"])
    agg = agg.sort_values(["state", "sold_year", "sold_month_num"])
    print(f"    Aggregated to {len(agg)} state-month records")

    state_le = LabelEncoder()
    agg["state_enc"] = state_le.fit_transform(agg["state"])

    scaler = MinMaxScaler()
    agg["price_scaled"] = scaler.fit_transform(agg[["price"]])

    X_seqs: list = []
    y_seqs: list = []

    for _state in agg["state"].unique():
        state_data = agg[agg["state"] == _state]["price_scaled"].values
        for i in range(len(state_data) - seq_len):
            X_seqs.append(state_data[i : i + seq_len])
            y_seqs.append(state_data[i + seq_len])

    X_arr = np.array(X_seqs, dtype=np.float32).reshape(-1, seq_len, 1)
    y_arr = np.array(y_seqs, dtype=np.float32).reshape(-1, 1)

    return X_arr, y_arr, scaler, state_le


# ============================================================
# Training Functions
# ============================================================

def train_random_forest(
    X_train: np.ndarray, y_train: np.ndarray
) -> RandomForestRegressor:
    """Train a Random Forest regressor."""
    print("  Training Random Forest ...")
    model = RandomForestRegressor(
        n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(
    X_train: np.ndarray, y_train: np.ndarray
) -> Any:
    """Train an XGBoost regressor."""
    if XGBRegressor is None:
        print("  WARNING: xgboost not installed, skipping")
        return None
    print("  Training XGBoost ...")
    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    return model


def train_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 0.001,
) -> Optional[Any]:
    """Train a PyTorch LSTM model on monthly price sequences."""
    if not TORCH_AVAILABLE:
        print("  WARNING: torch not installed, skipping LSTM")
        return None

    print("  Training LSTM ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_train, dtype=torch.float32).to(device)

    model = LSTMPriceModel(input_size=1, hidden_size=64).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_samples = X_t.size(0)
    indices = np.arange(n_samples)

    for epoch in range(epochs):
        model.train()
        np.random.shuffle(indices)
        epoch_loss = 0.0
        
        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_indices = indices[start_idx:end_idx]
            
            batch_X = X_t[batch_indices]
            batch_y = y_t[batch_indices]
            
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * len(batch_indices)
            
        avg_loss = epoch_loss / n_samples
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    Epoch {epoch + 1}/{epochs} — loss: {avg_loss:.6f}")

    model.eval()
    return model


# ============================================================
# Evaluation
# ============================================================

def evaluate_model(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str
) -> Dict[str, float]:
    """Compute MAE, RMSE, R² for a model."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    print(f"  {model_name}: MAE={mae:,.0f}  RMSE={rmse:,.0f}  R²={r2:.4f}")
    return {"model": model_name, "MAE": mae, "RMSE": rmse, "R2": r2}


# ============================================================
# Prediction Helper (used by main.py)
# ============================================================

def predict_price(
    model: Any,
    encoders: Dict[str, LabelEncoder],
    state: str,
    suburb: str,
    postcode: int,
    property_type: str,
    sold_year: int = 2025,
    sold_month_name: str = "January",
) -> float:
    """Predict a single property price using the best tabular model."""
    feature_vals = {
        "state": state,
        "suburb": suburb,
        "postcode": postcode,
        "property_type": property_type,
        "sold_year": sold_year,
        "sold_month_name": sold_month_name,
    }

    encoded = []
    for col in ["state", "suburb", "postcode", "property_type", "sold_year", "sold_month_name"]:
        val = feature_vals[col]
        if col in encoders:
            le = encoders[col]
            if str(val) in le.classes_:
                val = le.transform([str(val)])[0]
            else:
                val = 0  # unknown → default
        encoded.append(float(val))

    X_input = np.array([encoded], dtype=np.float32)
    pred = model.predict(X_input)
    return float(pred[0])


# ============================================================
# Main — Train & Save All Models
# ============================================================

def train_all_models(
    data_path: str = DATA_PATH,
    sample_frac: Optional[float] = None,
) -> Dict[str, Any]:
    """Train RF, XGBoost, LSTM; evaluate and save best model."""
    import gc

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)

    # --- Load data ---
    df = load_property_data(data_path, sample_frac=sample_frac)

    # --- Pre-aggregate LSTM data before heavy tabular ops ---
    print("\n=== LSTM (Monthly Price Trends) — Preparing data ===")
    try:
        X_seq, y_seq, lstm_scaler, lstm_state_le = prepare_lstm_sequences(df)
        lstm_data_ok = len(X_seq) > 0
    except Exception as e:
        print(f"  WARNING: LSTM data prep failed: {e}")
        lstm_data_ok = False
        X_seq = y_seq = lstm_scaler = lstm_state_le = None

    # --- Tabular models (RF + XGBoost) ---
    print("\n=== Preparing tabular features ===")
    X, y, encoders = prepare_tabular_features(df)

    # Free the large raw DataFrame
    del df
    gc.collect()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train: {X_train.shape[0]:,}  Test: {X_test.shape[0]:,}")

    results: List[Dict[str, float]] = []
    models: Dict[str, Any] = {}

    # Random Forest
    print("\n=== Random Forest ===")
    rf = train_random_forest(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results.append(evaluate_model(y_test, rf_pred, "Random Forest"))
    models["Random Forest"] = rf

    # XGBoost
    print("\n=== XGBoost ===")
    xgb = train_xgboost(X_train, y_train)
    if xgb is not None:
        xgb_pred = xgb.predict(X_test)
        results.append(evaluate_model(y_test, xgb_pred, "XGBoost"))
        models["XGBoost"] = xgb

    # Free tabular training data before LSTM
    del X_train, y_train, X, y
    # --- LSTM training (using pre-aggregated data) ---
    print("\n=== LSTM Training ===")
    if lstm_data_ok and X_seq is not None:
        try:
            split = int(len(X_seq) * 0.8)
            X_seq_train, X_seq_test = X_seq[:split], X_seq[split:]
            y_seq_train, y_seq_test = y_seq[:split], y_seq[split:]

            lstm_model = train_lstm(X_seq_train, y_seq_train)
            if lstm_model is not None:
                with torch.no_grad():
                    X_t = torch.tensor(X_seq_test, dtype=torch.float32)
                    lstm_pred_scaled = lstm_model(X_t).numpy()

                # Inverse-transform to real prices
                lstm_pred_real = lstm_scaler.inverse_transform(lstm_pred_scaled)
                y_seq_test_real = lstm_scaler.inverse_transform(y_seq_test)

                results.append(
                    evaluate_model(y_seq_test_real.ravel(), lstm_pred_real.ravel(), "LSTM")
                )

                # Save LSTM artifacts
                torch.save(lstm_model.state_dict(), os.path.join(MODEL_DIR, "lstm_model.pt"))
                with open(os.path.join(MODEL_DIR, "lstm_scaler.pkl"), "wb") as f:
                    pickle.dump(lstm_scaler, f)
                with open(os.path.join(MODEL_DIR, "lstm_state_encoder.pkl"), "wb") as f:
                    pickle.dump(lstm_state_le, f)
                print("  LSTM saved to models/trained/")
        except Exception as e:
            print(f"  WARNING: LSTM training failed: {e}")
    else:
        print("  WARNING: LSTM data not available, skipping")

    # --- Select best tabular model ---
    tabular_results = [r for r in results if r["model"] != "LSTM"]
    if tabular_results:
        best = max(tabular_results, key=lambda r: r["R2"])
        best_name = best["model"]
        best_model = models[best_name]
        print(f"\n  Best tabular model: {best_name} (R²={best['R2']:.4f})")

        with open(os.path.join(MODEL_DIR, "best_price_model.pkl"), "wb") as f:
            pickle.dump(best_model, f)
        with open(os.path.join(MODEL_DIR, "encoders.pkl"), "wb") as f:
            pickle.dump(encoders, f)
        print(f"  Saved best model + encoders to models/trained/")

    # --- Save evaluation results ---
    eval_df = pd.DataFrame(results)
    eval_path = os.path.join(EVAL_DIR, "model_evaluation_results.csv")
    eval_df.to_csv(eval_path, index=False)
    print(f"\n  Evaluation results saved to {eval_path}")
    print(eval_df.to_string(index=False))

    return {
        "models": models,
        "encoders": encoders,
        "results": results,
        "best_model_name": best_name if tabular_results else None,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=float, default=None, help="Fraction of data to sample (e.g. 0.1)")
    args = parser.parse_args()

    print("=" * 60)
    print("PRICE PREDICTOR — Training All Models")
    print("=" * 60)
    train_all_models(sample_frac=args.sample)
    print("\nDone.")
