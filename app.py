"""
app.py
------
Streamlit web application for interactive sales forecasting.

Run:
    streamlit run app.py
"""

import os
import sys
import warnings
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.generate_data import generate_sales_data
from models.train_model  import engineer_features, split_data, train, evaluate, FEATURE_COLS
from forecast            import build_future_forecast, export_forecast

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Demand Forecasting",
    page_icon="📈",
    layout="wide",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0F1117; }
    .metric-card {
        background: #1A1D27;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #2A2D3E;
    }
    .metric-val  { font-size: 1.8rem; font-weight: 700; }
    .metric-lbl  { font-size: 0.8rem; color: #8888AA; }
    h1, h2, h3   { color: #E8E8F0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("📈 Sales & Demand Forecasting Dashboard")
st.caption("Machine Learning Task 1 · Future Interns 2026 · Gradient Boosting Regressor")
st.divider()

# ── Sidebar controls ──────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")

horizon = st.sidebar.slider("Forecast Horizon (weeks)", 4, 52, 26, step=4)
train_ratio = st.sidebar.slider("Train Split (%)", 60, 90, 80) / 100
seed = st.sidebar.number_input("Random Seed", value=42, step=1)

st.sidebar.divider()
st.sidebar.markdown("**Model Parameters**")
n_estimators  = st.sidebar.slider("Trees (n_estimators)", 100, 500, 300, step=50)
max_depth     = st.sidebar.slider("Max Depth", 2, 8, 4)
learning_rate = st.sidebar.select_slider(
    "Learning Rate", options=[0.01, 0.02, 0.05, 0.1, 0.2], value=0.05
)

run_btn = st.sidebar.button("🚀 Run Forecast", use_container_width=True)

# ── Cache model training ───────────────────────────────────────────────────────
@st.cache_data(show_spinner="Training model …")
def run_pipeline(seed, train_ratio, n_estimators, max_depth, learning_rate, horizon):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler

    df_raw  = generate_sales_data(seed=int(seed))
    df_feat = engineer_features(df_raw)

    split = int(len(df_feat) * train_ratio)
    train_df = df_feat.iloc[:split]
    test_df  = df_feat.iloc[split:]

    X_tr = train_df[FEATURE_COLS]
    y_tr = train_df["sales"]
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)

    model = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.85,
        random_state=42,
    )
    model.fit(X_tr_s, y_tr)

    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    X_te_s = scaler.transform(test_df[FEATURE_COLS])
    y_pred = model.predict(X_te_s)
    y_te   = test_df["sales"].values

    mae  = mean_absolute_error(y_te, y_pred)
    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
    r2   = r2_score(y_te, y_pred)
    mape = np.mean(np.abs((y_te - y_pred) / y_te)) * 100
    metrics = {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}

    fut = build_future_forecast(df_feat, model, scaler, FEATURE_COLS, mae, horizon=horizon)
    fi  = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)

    return df_feat, test_df, y_pred, fut, fi, metrics


# ── Run on load or button press ───────────────────────────────────────────────
df_feat, test_df, y_pred, fut, fi, metrics = run_pipeline(
    seed, train_ratio, n_estimators, max_depth, learning_rate, horizon
)

# ── KPI row ───────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("R² Score",  f"{metrics['R2']:.3f}",   "Model fit quality")
c2.metric("MAPE",      f"{metrics['MAPE']:.1f}%", "Avg forecast error")
c3.metric("MAE",       f"₹{metrics['MAE']:,.0f}", "Per-week error")
c4.metric("26w Total", f"₹{fut['forecast'].sum():,.0f}", "Projected revenue")

st.divider()

# ── Main chart ────────────────────────────────────────────────────────────────
st.subheader("📊 Historical Sales + Forecast")

BG   = "#0F1117"; CARD = "#1A1D27"
ACC1 = "#6C63FF"; ACC2 = "#00D4AA"; GOLD = "#FFD166"; MUTED = "#8888AA"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": CARD,
                     "axes.edgecolor": "#2A2D3E", "axes.labelcolor": "#E8E8F0",
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": "#E8E8F0", "grid.color": "#2A2D3E",
                     "grid.linestyle": "--", "grid.alpha": 0.5})

fig, ax = plt.subplots(figsize=(14, 4), facecolor=BG)
ax.fill_between(df_feat["date"], df_feat["sales"], alpha=0.12, color=ACC1)
ax.plot(df_feat["date"], df_feat["sales"], color=ACC1, lw=1.2, alpha=0.8, label="Historical")
ax.plot(test_df["date"], y_pred, color=GOLD, lw=1.5, linestyle="--", label="Test Predictions")
ax.fill_between(fut["date"], fut["lower"], fut["upper"], alpha=0.25, color=ACC2)
ax.plot(fut["date"], fut["forecast"], color=ACC2, lw=2.5, label=f"{horizon}-Week Forecast")
ax.axvline(df_feat["date"].max(), color=MUTED, lw=1, linestyle=":")
ax.legend(framealpha=0.2, fontsize=9)
ax.grid(True)
ax.set_ylabel("Sales (₹)")
st.pyplot(fig, use_container_width=True)
plt.close()

# ── Two-col charts ────────────────────────────────────────────────────────────
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("🎯 Actual vs Predicted")
    fig2, ax2 = plt.subplots(figsize=(6, 4), facecolor=BG)
    y_te = test_df["sales"].values
    ax2.scatter(y_te, y_pred, alpha=0.6, s=18, color=ACC1, edgecolors="none")
    mn, mx = min(y_te.min(), y_pred.min()), max(y_te.max(), y_pred.max())
    ax2.plot([mn, mx], [mn, mx], color="#FF6B6B", lw=1.5, linestyle="--")
    ax2.set_xlabel("Actual Sales"); ax2.set_ylabel("Predicted")
    ax2.grid(True)
    st.pyplot(fig2, use_container_width=True)
    plt.close()

with col_b:
    st.subheader("🔍 Feature Importance")
    fig3, ax3 = plt.subplots(figsize=(6, 4), facecolor=BG)
    colors_fi = [ACC2 if v > fi.median() else MUTED for v in fi.values]
    ax3.barh(fi.index, fi.values, color=colors_fi, height=0.65)
    ax3.set_xlabel("Importance"); ax3.grid(True, axis="x")
    st.pyplot(fig3, use_container_width=True)
    plt.close()

# ── Forecast table ────────────────────────────────────────────────────────────
st.subheader(f"📅 {horizon}-Week Forecast Table")
display_fut = fut.copy()
display_fut.columns = ["Date", "Forecast (₹)", "Lower Bound (₹)", "Upper Bound (₹)"]
display_fut["Date"] = display_fut["Date"].dt.strftime("%Y-%m-%d")
display_fut = display_fut.round(0).astype({"Forecast (₹)": int,
                                            "Lower Bound (₹)": int,
                                            "Upper Bound (₹)": int})
st.dataframe(display_fut, use_container_width=True, height=300)

# ── Download buttons ──────────────────────────────────────────────────────────
st.divider()
col_d1, col_d2 = st.columns(2)
csv_data = display_fut.to_csv(index=False).encode("utf-8")
col_d1.download_button("⬇️ Download Forecast CSV", csv_data,
                        "26week_forecast.csv", "text/csv")

st.caption("Built for Future Interns ML Task 1 · 2026 · Gradient Boosting · Python + scikit-learn + Streamlit")
