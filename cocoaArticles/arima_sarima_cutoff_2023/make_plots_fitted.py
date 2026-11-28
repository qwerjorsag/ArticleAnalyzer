"""Zoomed plot 2014 → 2026-09: actual + in-sample fitted + OOS forecast + combined."""
from pathlib import Path
import json, warnings, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "cocoaArticles/arima_sarima_cutoff_2023/artifacts"
CUTOFF = pd.Timestamp("2023-12-01")
FROM = pd.Timestamp("2014-01-01")

sys.path.insert(0, str(ROOT / "cocoaArticles/lstm_forecast"))
from run_cocoa_lstm_pipeline import load_series  # noqa

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

series = load_series()
train = series.loc[:CUTOFF]

# refit models on train_B (same recipe as BestArima/BestSarima)
warnings.simplefilter("ignore")

def best_arima(s):
    best = None
    for order in ((1,1,0),(0,1,1),(1,1,1),(2,1,1),(2,1,2)):
        try:
            f = ARIMA(s, order=order, enforce_stationarity=False, enforce_invertibility=False).fit()
            if best is None or f.aic < best.aic:
                best = f
        except Exception:
            continue
    return best

def best_sarima(s):
    # NOTE: simple_differencing=False (vs best_sarima in src/) so fittedvalues
    # come back in original levels — needed for the plot.
    best = None
    for order in ((1,1,0),(1,1,1)):
        for sord in ((0,1,1,12),(1,1,0,12)):
            try:
                f = SARIMAX(s, order=order, seasonal_order=sord,
                            enforce_stationarity=False, enforce_invertibility=False,
                            simple_differencing=False).fit(disp=False, maxiter=50)
                if best is None or f.aic < best.aic:
                    best = f
            except Exception:
                continue
    return best

arima_fit = best_arima(train)
sarima_fit = best_sarima(train)
print(f"arima order ok, aic={arima_fit.aic:.1f}")
print(f"sarima order ok, aic={sarima_fit.aic:.1f}")

# one-step-ahead in-sample predictions in original levels
# (SARIMAX with simple_differencing=True returns fittedvalues in differenced
# space, so we use get_prediction().predicted_mean instead)
arima_insample = arima_fit.get_prediction(start=FROM, end=CUTOFF).predicted_mean
sarima_insample = sarima_fit.get_prediction(start=FROM, end=CUTOFF).predicted_mean

# forecast tables already exist from the pipeline — reuse
arima_fc = pd.read_csv(ART / "forecast_arima.csv", parse_dates=["date"]).set_index("date")
sarima_fc = pd.read_csv(ART / "forecast_sarima.csv", parse_dates=["date"]).set_index("date")

naive_val = float(series.loc[CUTOFF])
metrics = json.loads((ART / "evaluation_metrics.json").read_text())

def metric_box(ax, m):
    lines = ["RMSE / SMAPE / dir-acc (out-of-sample)"]
    for tag in ("base", "combined", "naive"):
        d = m[tag]
        name = {"base": "model", "combined": "+text", "naive": "naive"}[tag]
        lines.append(f"{name:<7} {d['rmse']:>5.0f} / {d['smape_pct']:>5.1f}% / {d['directional_accuracy_pct']:>4.1f}%")
    ax.text(0.015, 0.02, "\n".join(lines),
            transform=ax.transAxes, fontsize=8.5, family="monospace",
            va="bottom",
            bbox=dict(facecolor="white", edgecolor="#bbb", alpha=0.85, pad=5))

fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)

for ax, insample, fc, tag, label in [
    (axes[0], arima_insample, arima_fc, "arima", "ARIMA"),
    (axes[1], sarima_insample, sarima_fc, "sarima", "SARIMA"),
]:
    actual_window = series.loc[FROM:]
    ax.plot(actual_window.index, actual_window.values,
            color="blue", linewidth=1.8, label="reálná cena")

    # red: in-sample fitted (2014 → 2024-12) + out-of-sample forecast (2025-01+)
    full_pred = pd.concat([insample, fc[f"{tag}_prediction"]])
    ax.plot(full_pred.index, full_pred.values,
            color="red", linewidth=1.8, label=f"{label} predikce (in-sample + forecast)")

    # green: combined jen forecast window (ridge trained on 2023-2024 validation only)
    ax.plot(fc.index, fc[f"{tag}_combined"],
            color="green", linewidth=2.0, label=f"{label} + články (forecast)")

    ax.axvline(CUTOFF, color="#888", linestyle=":", linewidth=1.2)
    ax.axhline(naive_val, color="black", linewidth=1.4, linestyle="--",
               label=f"naive_last_train (${naive_val:.0f})")

    ax.set_title(f"{label}  — 2014-01 → 2026-09, cutoff 2023-12")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlabel("rok")
    metric_box(ax, metrics[tag])

axes[0].set_ylabel("USD / metric ton")
fig.suptitle("Cocoa — ARIMA & SARIMA predikce (in-sample fit 2014-2024 + OOS 2025-2026)", fontsize=13)
fig.autofmt_xdate()
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = ART / "forecast_2014_onwards.png"
fig.savefig(out, dpi=130)
plt.close(fig)
print(f"saved: {out}")
