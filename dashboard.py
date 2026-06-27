"""
dashboard.py
------------
Generates a 7-panel business dashboard PNG for the sales forecast.

Usage:
    python dashboard.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

# ── Colour palette ────────────────────────────────────────────────────────────
BG    = "#0F1117"
CARD  = "#1A1D27"
ACC1  = "#6C63FF"   # purple  – historical
ACC2  = "#00D4AA"   # teal    – forecast
ACC3  = "#FF6B6B"   # coral   – error / residual
GOLD  = "#FFD166"   # gold    – test predictions
TEXT  = "#E8E8F0"
MUTED = "#8888AA"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   CARD,
    "axes.edgecolor":   "#2A2D3E",
    "axes.labelcolor":  TEXT,
    "xtick.color":      MUTED,
    "ytick.color":      MUTED,
    "text.color":       TEXT,
    "grid.color":       "#2A2D3E",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
})


def build_dashboard(
    df: pd.DataFrame,
    test: pd.DataFrame,
    y_pred: np.ndarray,
    fut: pd.DataFrame,
    fi: pd.Series,
    metrics: dict,
    out_path: str = "outputs/sales_forecast_dashboard.png",
):
    """
    Parameters
    ----------
    df      : full feature-engineered DataFrame
    test    : test-split DataFrame
    y_pred  : model predictions on test set
    fut     : future forecast DataFrame with columns [date, forecast, lower, upper]
    fi      : feature importance Series (sorted ascending)
    metrics : dict with keys MAE, RMSE, R2, MAPE
    out_path: where to save the PNG
    """
    fig = plt.figure(figsize=(20, 14), facecolor=BG)
    gs  = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35,
                   top=0.88, bottom=0.07, left=0.07, right=0.97)

    # ── Header ───────────────────────────────────────────────────────────────
    ax_h = fig.add_axes([0, 0.91, 1, 0.09], facecolor=BG)
    ax_h.axis("off")
    ax_h.text(0.5, 0.75, "Sales Demand Forecasting Dashboard",
              ha="center", va="center", fontsize=22,
              fontweight="bold", color=TEXT, transform=ax_h.transAxes)
    ax_h.text(0.5, 0.2,
              "Gradient Boosting Model  •  Weekly Resolution  •  26-Week Horizon  •  FY 2022–2026",
              ha="center", va="center", fontsize=11,
              color=MUTED, transform=ax_h.transAxes)

    # ── KPI cards ─────────────────────────────────────────────────────────────
    card_data = [
        ("R² Score",  f"{metrics['R2']:.3f}",   "Model fit quality",   ACC1),
        ("MAPE",      f"{metrics['MAPE']:.1f}%", "Avg forecast error",  ACC2),
        ("MAE",       f"₹{metrics['MAE']:,.0f}", "Avg absolute error",  GOLD),
        ("RMSE",      f"₹{metrics['RMSE']:,.0f}","Root-mean-sq error",  ACC3),
    ]
    for i, (label, val, sub, col) in enumerate(card_data):
        ax = fig.add_axes([0.025 + i * 0.245, 0.82, 0.22, 0.08], facecolor=CARD)
        ax.axis("off")
        rect = mpatches.FancyBboxPatch(
            (0, 0), 1, 1, boxstyle="round,pad=0.05",
            linewidth=1.5, edgecolor=col, facecolor=CARD,
            transform=ax.transAxes, clip_on=False,
        )
        ax.add_patch(rect)
        ax.text(0.5, 0.72, val, ha="center", va="center",
                fontsize=20, fontweight="bold", color=col, transform=ax.transAxes)
        ax.text(0.5, 0.28, f"{label} — {sub}", ha="center", va="center",
                fontsize=9, color=MUTED, transform=ax.transAxes)

    # ── Panel 1: Full history + forecast ─────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.fill_between(df["date"], df["sales"], alpha=0.15, color=ACC1)
    ax1.plot(df["date"], df["sales"],  color=ACC1, lw=1.2, alpha=0.8,  label="Historical Sales")
    ax1.plot(test["date"], y_pred,     color=GOLD, lw=1.5, linestyle="--", label="Model (test set)")
    ax1.fill_between(fut["date"], fut["lower"], fut["upper"], alpha=0.25, color=ACC2)
    ax1.plot(fut["date"], fut["forecast"], color=ACC2, lw=2.5, label="26-Week Forecast")
    ax1.axvline(df["date"].max(), color=MUTED, lw=1, linestyle=":")
    ax1.text(df["date"].max(), ax1.get_ylim()[1] * 0.97, "  Forecast →",
             color=MUTED, fontsize=9)
    ax1.set_title("Weekly Sales: Historical Data & Future Forecast",
                  fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Sales (₹)", fontsize=10)
    ax1.legend(loc="upper left", framealpha=0.2, fontsize=9)
    ax1.grid(True)

    # ── Panel 2: Actual vs Predicted ─────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    y_te = test["sales"].values
    ax2.scatter(y_te, y_pred, alpha=0.6, s=20, color=ACC1, edgecolors="none")
    mn, mx = min(y_te.min(), y_pred.min()), max(y_te.max(), y_pred.max())
    ax2.plot([mn, mx], [mn, mx], color=ACC3, lw=1.5, linestyle="--")
    ax2.set_title("Actual vs Predicted", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Actual Sales")
    ax2.set_ylabel("Predicted Sales")
    ax2.grid(True)

    # ── Panel 3: Feature Importance ──────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    colors_fi = [ACC2 if v > fi.median() else MUTED for v in fi.values]
    ax3.barh(fi.index, fi.values, color=colors_fi, height=0.65)
    ax3.set_title("Feature Importance", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Importance Score")
    ax3.grid(True, axis="x")

    # ── Panel 4: Monthly Revenue bar ─────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    monthly = df.groupby([df["date"].dt.year, df["date"].dt.month])["sales"].sum()
    monthly.index = [pd.Timestamp(year=y, month=m, day=1) for y, m in monthly.index]
    last2 = monthly[monthly.index.year >= 2024]
    ax4.bar(last2.index, last2.values / 1000, color=ACC1, alpha=0.7, width=20)

    fut_m = fut.copy()
    fut_m["ym"] = pd.to_datetime({"year": fut_m["date"].dt.year,
                                   "month": fut_m["date"].dt.month, "day": 1})
    fut_mg = fut_m.groupby("ym")["forecast"].sum()
    ax4.bar(fut_mg.index, fut_mg.values / 1000, color=ACC2, alpha=0.85, width=20, label="Forecast")
    ax4.set_title("Monthly Revenue (₹K)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Sales (₹K)")
    ax4.legend(fontsize=8, framealpha=0.2)
    ax4.grid(True, axis="y")
    ax4.tick_params(axis="x", rotation=30)

    # ── Panel 5: Residuals ───────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    residuals = y_te - y_pred
    ax5.scatter(y_pred, residuals, alpha=0.5, s=20, color=GOLD, edgecolors="none")
    ax5.axhline(0, color=ACC3, lw=1.5, linestyle="--")
    ax5.set_title("Residual Analysis", fontsize=11, fontweight="bold")
    ax5.set_xlabel("Predicted Sales")
    ax5.set_ylabel("Residuals")
    ax5.grid(True)

    # ── Panel 6: Seasonality heatmap ─────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    pivot = df.groupby([df["date"].dt.year, df["date"].dt.month])["sales"].mean().unstack()
    im = ax6.imshow(pivot.values, aspect="auto", cmap="plasma")
    ax6.set_xticks(range(12))
    ax6.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"], fontsize=8)
    ax6.set_yticks(range(len(pivot.index)))
    ax6.set_yticklabels(pivot.index, fontsize=8)
    ax6.set_title("Sales Heatmap (Year × Month)", fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax6, shrink=0.8)

    # ── Panel 7: 26-Week close-up ─────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.fill_between(fut["date"], fut["lower"], fut["upper"],
                     alpha=0.3, color=ACC2, label="Confidence Band")
    ax7.plot(fut["date"], fut["forecast"], color=ACC2, lw=2.5,
             marker="o", markersize=3, label="Forecast")
    peak_idx = fut["forecast"].idxmax()
    ax7.annotate(
        f"Peak\n₹{fut.loc[peak_idx,'forecast']:,.0f}",
        xy=(fut.loc[peak_idx, "date"], fut.loc[peak_idx, "forecast"]),
        xytext=(15, -30), textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color=GOLD),
        color=GOLD, fontsize=8,
    )
    ax7.set_title("26-Week Forecast Close-Up", fontsize=11, fontweight="bold")
    ax7.set_ylabel("Sales (₹)")
    ax7.legend(fontsize=8, framealpha=0.2)
    ax7.grid(True)
    ax7.tick_params(axis="x", rotation=30)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"✅ Dashboard saved → {out_path}")


if __name__ == "__main__":
    # Stand-alone run: rebuild everything from scratch
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data.generate_data import generate_sales_data
    from models.train_model import engineer_features, split_data, train, evaluate, FEATURE_COLS
    from forecast import build_future_forecast

    df_raw  = generate_sales_data()
    df_feat = engineer_features(df_raw)
    train_df, test_df = split_data(df_feat)
    model, scaler = train(train_df)
    metrics, y_pred = evaluate(model, scaler, test_df)

    fi  = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
    fut = build_future_forecast(df_feat, model, scaler, FEATURE_COLS, metrics["MAE"])

    build_dashboard(df_feat, test_df, y_pred, fut, fi, metrics)
