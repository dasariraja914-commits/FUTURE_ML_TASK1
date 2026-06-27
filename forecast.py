"""
forecast.py
-----------
End-to-end pipeline:  data → features → train → evaluate → forecast → export

Run:
    python forecast.py
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Local imports ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.generate_data import generate_sales_data
from models.train_model  import (
    engineer_features, split_data, train, evaluate, save_model, FEATURE_COLS
)


# ─────────────────────────────────────────────────────────────────────────────
# FUTURE FORECAST
# ─────────────────────────────────────────────────────────────────────────────
def build_future_forecast(
    df: pd.DataFrame,
    model,
    scaler,
    feature_cols: list,
    mae: float,
    horizon: int = 26,
) -> pd.DataFrame:
    """
    Build a forward-looking forecast for `horizon` weeks.

    Returns DataFrame with columns:
        date, forecast, lower, upper
    """
    last_date = df["date"].max()
    n         = len(df)
    future_dates = pd.date_range(
        last_date + pd.Timedelta(weeks=1), periods=horizon, freq="W"
    )

    fut = pd.DataFrame({
        "date":  future_dates,
        "trend": np.arange(n, n + horizon),
        "month": future_dates.month,
        "week":  future_dates.isocalendar().week.astype(int),
    })

    # Cyclical encodings
    fut["month_sin"] = np.sin(2 * np.pi * fut["month"] / 12)
    fut["month_cos"] = np.cos(2 * np.pi * fut["month"] / 12)
    fut["week_sin"]  = np.sin(2 * np.pi * fut["week"]  / 52)
    fut["week_cos"]  = np.cos(2 * np.pi * fut["week"]  / 52)

    # Business flags
    fut["is_holiday_season"] = fut["month"].isin([11, 12]).astype(int)
    fut["is_summer"]          = fut["month"].isin([7,  8 ]).astype(int)

    # Lag features (seed from tail of training data)
    lag4_seed  = df["sales"].iloc[-4:].values.tolist() + [np.nan] * (horizon - 4)
    lag52_seed = df["sales"].iloc[-52:-52 + horizon].values

    fut["lag_4"]  = lag4_seed[:horizon]
    fut["lag_52"] = lag52_seed
    fut["roll_4"] = df["sales"].rolling(4).mean().iloc[-1]

    # Forward-fill any NaNs
    fut[["lag_4", "lag_52", "roll_4"]] = fut[["lag_4", "lag_52", "roll_4"]].ffill()

    # Predict
    X_fut = scaler.transform(fut[feature_cols])
    fut["forecast"] = model.predict(X_fut)

    # Confidence band (±1.1 × MAE  ≈ 80 % empirical interval)
    fut["lower"] = fut["forecast"] - 1.1 * mae
    fut["upper"] = fut["forecast"] + 1.1 * mae

    return fut[["date", "forecast", "lower", "upper"]]


# ─────────────────────────────────────────────────────────────────────────────
# EXPORT FORECAST CSV
# ─────────────────────────────────────────────────────────────────────────────
def export_forecast(fut: pd.DataFrame, path: str = "outputs/26week_forecast.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = fut.copy()
    out.columns = ["Date", "Forecast_Sales", "Lower_Bound", "Upper_Bound"]
    out = out.round(2)
    out.to_csv(path, index=False)
    print(f"✅ Forecast CSV saved → {path}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY PRINTER
# ─────────────────────────────────────────────────────────────────────────────
def print_summary(fut: pd.DataFrame, metrics: dict):
    peak_idx  = fut["forecast"].idxmax()
    peak_date = fut.loc[peak_idx, "date"].date()
    peak_val  = fut.loc[peak_idx, "forecast"]

    print("\n" + "═" * 45)
    print("  📈 FORECAST SUMMARY")
    print("═" * 45)
    print(f"  Period        : {fut['date'].min().date()} → {fut['date'].max().date()}")
    print(f"  Weeks ahead   : {len(fut)}")
    print(f"  Total revenue : ₹{fut['forecast'].sum():,.0f}")
    print(f"  Weekly avg    : ₹{fut['forecast'].mean():,.0f}")
    print(f"  Peak week     : {peak_date}  (₹{peak_val:,.0f})")
    print("─" * 45)
    print(f"  R²   : {metrics['R2']:.4f}")
    print(f"  MAPE : {metrics['MAPE']:.2f}%")
    print(f"  MAE  : ₹{metrics['MAE']:,.0f}")
    print(f"  RMSE : ₹{metrics['RMSE']:,.0f}")
    print("═" * 45 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀 Sales Demand Forecasting Pipeline")
    print("=" * 45)

    # 1. Data
    print("\n[1/6] Generating data …")
    df_raw  = generate_sales_data(save_path="data/raw_sales.csv")

    # 2. Features
    print("[2/6] Engineering features …")
    df_feat = engineer_features(df_raw)

    # 3. Split
    print("[3/6] Splitting train / test …")
    train_df, test_df = split_data(df_feat)

    # 4. Train
    print("[4/6] Training model …")
    model, scaler = train(train_df)

    # 5. Evaluate
    print("[5/6] Evaluating …")
    metrics, y_pred = evaluate(model, scaler, test_df)

    # 6. Forecast
    print("[6/6] Building 26-week forecast …")
    fut = build_future_forecast(df_feat, model, scaler, FEATURE_COLS, metrics["MAE"])
    export_forecast(fut)

    # Save model
    save_model(model, scaler, "models/saved_model.pkl")

    # Dashboard
    print("\n🎨 Generating dashboard …")
    fi = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
    from dashboard import build_dashboard
    build_dashboard(df_feat, test_df, y_pred, fut, fi, metrics,
                    out_path="outputs/sales_forecast_dashboard.png")

    # Summary
    print_summary(fut, metrics)
    print("✅ All done! Check the outputs/ folder.\n")
