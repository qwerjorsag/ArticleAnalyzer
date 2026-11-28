"""Plots for SARIMAX-with-exog pipeline (cutoff 2023-12)."""
from pathlib import Path
import json, warnings, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "cocoaArticles/sarimax_exog_cutoff_2023/artifacts"
CUTOFF = pd.Timestamp("2023-12-01")
FROM = pd.Timestamp("2014-01-01")
EXOG_COLS = ["bull_strength", "bear_strength", "n_articles_carry"]

sys.path.insert(0, str(ROOT / "cocoaArticles/lstm_forecast"))
from run_cocoa_lstm_pipeline import load_series  # noqa

warnings.simplefilter("ignore")

series = load_series()
train = series.loc[:CUTOFF]
feats = pd.read_csv(ART / "monthly_text_features.csv", index_col=0, parse_dates=True)
exog_train = feats.loc[train.index, EXOG_COLS]
fc_df = pd.read_csv(ART / "forecast.csv", parse_dates=["date"]).set_index("date")
metrics = json.loads((ART / "evaluation_metrics.json").read_text())
naive_val = float(train.iloc[-1])

# Re-fit for in-sample predictions (best orders from pipeline log)
best = metrics["best_order_exog"]  # (order, seasonal)
order_e = tuple(best[0]); sord_e = tuple(best[1])
best = metrics["best_order_base"]
order_b = tuple(best[0]); sord_b = tuple(best[1])

fit_exog = SARIMAX(train, exog=exog_train, order=order_e, seasonal_order=sord_e,
                   enforce_stationarity=False, enforce_invertibility=False,
                   simple_differencing=False).fit(disp=False, maxiter=80)
fit_base = SARIMAX(train, order=order_b, seasonal_order=sord_b,
                   enforce_stationarity=False, enforce_invertibility=False,
                   simple_differencing=False).fit(disp=False, maxiter=80)

ins_exog = fit_exog.get_prediction(start=FROM, end=CUTOFF).predicted_mean
ins_base = fit_base.get_prediction(start=FROM, end=CUTOFF).predicted_mean

def metric_dict(label):
    return next(m for m in metrics["metrics"] if m["label"] == label)

def metric_box(ax, rows):
    lines = ["RMSE / SMAPE / dir-acc (OOS)"]
    for name, m in rows:
        lines.append(f"{name:<6} {m['rmse']:>5.0f} / {m['smape_pct']:>5.1f}% / {m['directional_accuracy_pct']:>4.1f}%")
    ax.text(0.015, 0.02, "\n".join(lines),
            transform=ax.transAxes, fontsize=8.5, family="monospace", va="bottom",
            bbox=dict(facecolor="white", edgecolor="#bbb", alpha=0.85, pad=5))

# figure: 2 panels, in-sample + forecast
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)

actual_window = series.loc[FROM:]

# panel 0 — SARIMAX baseline
ax = axes[0]
ax.plot(actual_window.index, actual_window.values, color="blue", linewidth=1.8, label="reálná cena")
full_base = pd.concat([ins_base, fc_df["sarimax_base"]])
ax.plot(full_base.index, full_base.values, color="red", linewidth=1.8,
        label="SARIMAX bez exog (in-sample + forecast)")
ax.axhline(naive_val, color="black", linewidth=1.4, linestyle="--",
           label=f"naive_last_train (${naive_val:.0f})")
ax.axvline(CUTOFF, color="#888", linestyle=":", linewidth=1.2)
ax.set_title(f"SARIMAX baseline (bez článků)  — order={order_b}×{sord_b}")
ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=9); ax.set_xlabel("rok")
ax.set_ylabel("USD / metric ton")
metric_box(ax, [("base", metric_dict("sarimax_base")), ("naive", metric_dict("naive_last_train"))])

# panel 1 — SARIMAX with exog
ax = axes[1]
ax.plot(actual_window.index, actual_window.values, color="blue", linewidth=1.8, label="reálná cena")
full_exog = pd.concat([ins_exog, fc_df["sarimax_with_exog"]])
ax.plot(full_exog.index, full_exog.values, color="green", linewidth=1.8,
        label="SARIMAX s exog články (in-sample + forecast)")
ax.axhline(naive_val, color="black", linewidth=1.4, linestyle="--",
           label=f"naive_last_train (${naive_val:.0f})")
ax.axvline(CUTOFF, color="#888", linestyle=":", linewidth=1.2)
ax.set_title(f"SARIMAX s exog články  — order={order_e}×{sord_e}")
ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=9); ax.set_xlabel("rok")
metric_box(ax, [("exog", metric_dict("sarimax_with_exog")), ("naive", metric_dict("naive_last_train"))])

fig.suptitle("Cocoa — SARIMAX s článkovými exog regresory  (cutoff 2023-12, from 2014)",
             fontsize=13)
fig.autofmt_xdate()
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(ART / "forecast_2014_onwards.png", dpi=130)
plt.close(fig)
print(f"saved: {ART/'forecast_2014_onwards.png'}")

# druhý graf: jen forecast window
fig, ax = plt.subplots(figsize=(13, 6.5))
oos_idx = fc_df.index
ax.plot(oos_idx, fc_df["actual"], color="blue", linewidth=2.2, label="reálná cena")
ax.plot(oos_idx, fc_df["sarimax_base"], color="red", linewidth=2.0, label="SARIMAX bez exog")
ax.plot(oos_idx, fc_df["sarimax_with_exog"], color="green", linewidth=2.0, label="SARIMAX s exog články")
ax.axhline(naive_val, color="black", linewidth=1.8, linestyle="--",
           label=f"naive_last_train (${naive_val:.0f})")
ax.set_title("Cocoa — SARIMAX s exog články vs bez (forecast 2024-01 → 2026-09, cutoff 2023-12)")
ax.set_ylabel("USD / metric ton"); ax.set_xlabel("měsíc")
ax.legend(loc="upper right"); ax.grid(alpha=0.3)
metric_box(ax, [
    ("base", metric_dict("sarimax_base")),
    ("exog", metric_dict("sarimax_with_exog")),
    ("naive", metric_dict("naive_last_train")),
])
fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(ART / "forecast_window.png", dpi=130)
plt.close(fig)
print(f"saved: {ART/'forecast_window.png'}")
