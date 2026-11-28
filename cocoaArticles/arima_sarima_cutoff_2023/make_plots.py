"""Plot ARIMA & SARIMA forecasts (with and without article correction)."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "cocoaArticles/arima_sarima_cutoff_2023/artifacts"
CUTOFF = pd.Timestamp("2023-12-01")

series = pd.read_csv(ROOT / "data/raw/time_series/fred/cocoa/series.csv",
                    parse_dates=["observation_date"]).rename(
    columns={"observation_date": "date", "PCOCOUSDM": "value"}).set_index("date")["value"]
naive_val = float(series.loc[CUTOFF])

arima = pd.read_csv(ART / "forecast_arima.csv", parse_dates=["date"]).set_index("date")
sarima = pd.read_csv(ART / "forecast_sarima.csv", parse_dates=["date"]).set_index("date")
metrics = json.loads((ART / "evaluation_metrics.json").read_text())

def metric_box(ax, m):
    lines = ["RMSE / SMAPE / dir-acc"]
    for tag in ("base", "combined", "naive"):
        d = m[tag]
        name = {"base": "model", "combined": "+text", "naive": "naive"}[tag]
        lines.append(f"{name:<7} {d['rmse']:>5.0f} / {d['smape_pct']:>4.1f}% / {d['directional_accuracy_pct']:>4.1f}%")
    ax.text(0.015, 0.02, "\n".join(lines),
            transform=ax.transAxes, fontsize=8.5,
            family="monospace", va="bottom",
            bbox=dict(facecolor="white", edgecolor="#bbb", alpha=0.85, pad=5))


# 1) forecast window side-by-side
fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
for ax, df, tag, label in [
    (axes[0], arima, "arima", "ARIMA"),
    (axes[1], sarima, "sarima", "SARIMA"),
]:
    ax.plot(df.index, df["actual"],                color="blue",  linewidth=2.2, label="reálná cena")
    ax.plot(df.index, df[f"{tag}_prediction"],     color="red",   linewidth=2.0, label=f"{label} (bez článků)")
    ax.plot(df.index, df[f"{tag}_combined"],       color="green", linewidth=2.0, label=f"{label} + články")
    ax.axhline(naive_val, color="black", linewidth=1.8, linestyle="--",
               label=f"naive_last_train (${naive_val:.0f})")
    ax.set_title(f"{label}  (cutoff 2023-12, forecast 2024-01 → 2026-09)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlabel("měsíc")
    metric_box(ax, metrics[tag])
axes[0].set_ylabel("USD / metric ton")

fig.suptitle("Cocoa — ARIMA & SARIMA + článkový residual model  (cutoff 2023-12)", fontsize=13)
fig.autofmt_xdate()
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(ART / "forecast_window.png", dpi=130)
plt.close(fig)
print(f"saved: {ART/'forecast_window.png'}")

# 2) all years side-by-side
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
for ax, df, tag, label in [
    (axes[0], arima, "arima", "ARIMA"),
    (axes[1], sarima, "sarima", "SARIMA"),
]:
    ax.plot(series.index, series.values, color="blue", linewidth=1.5, label="reálná cena")
    ax.plot(df.index, df[f"{tag}_prediction"], color="red", linewidth=2.0, label=f"{label} (bez článků)")
    ax.plot(df.index, df[f"{tag}_combined"], color="green", linewidth=2.0, label=f"{label} + články")
    ax.axhline(naive_val, color="black", linewidth=1.8, linestyle="--",
               label=f"naive_last_train (${naive_val:.0f})")
    ax.axvline(CUTOFF, color="#888", linestyle=":", linewidth=1.2)
    ax.set_title(f"{label}  —  all years (1992 → 2026-09), cutoff 2023-12")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlabel("rok")
axes[0].set_ylabel("USD / metric ton")
fig.suptitle("Cocoa — ARIMA & SARIMA + články  (all years, cutoff 2023-12)", fontsize=13)
fig.autofmt_xdate()
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(ART / "all_years.png", dpi=130)
plt.close(fig)
print(f"saved: {ART/'all_years.png'}")
