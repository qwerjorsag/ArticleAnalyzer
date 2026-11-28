"""Plots: 2x2 grid, per-model panel = actual + in-sample + OOS base + OOS combined + naive."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "cocoaArticles/exponential_smoothing_cutoff_2023/artifacts"
CUTOFF = pd.Timestamp("2023-12-01")
FROM = pd.Timestamp("2014-01-01")

MODELS = [
    ("ses",    "Simple ES"),
    ("holt",   "Holt (trend)"),
    ("hw_add", "Holt-Winters additive"),
    ("hw_mul", "Holt-Winters multiplicative"),
]

series = pd.read_csv(ROOT / "data/raw/time_series/fred/cocoa/series.csv",
                    parse_dates=["observation_date"]).rename(
    columns={"observation_date": "date", "PCOCOUSDM": "value"}).set_index("date")["value"]
fc = pd.read_csv(ART / "forecast.csv", parse_dates=["date"]).set_index("date")
meta = json.loads((ART / "evaluation_metrics.json").read_text())
naive_val = float(meta["naive_last_train"])

def metric_box(ax, tag):
    pm = meta["per_model"].get(tag)
    if not pm or not pm.get("base"): return
    b, c = pm["base"], pm["combined"]
    n = meta["naive"]
    lines = ["RMSE / SMAPE / dir-acc (OOS)"]
    lines.append(f"base  {b['rmse']:>5.0f} / {b['smape_pct']:>5.1f}% / {b['directional_accuracy_pct']:>4.1f}%")
    lines.append(f"+text {c['rmse']:>5.0f} / {c['smape_pct']:>5.1f}% / {c['directional_accuracy_pct']:>4.1f}%")
    lines.append(f"naive {n['rmse']:>5.0f} / {n['smape_pct']:>5.1f}% / {n['directional_accuracy_pct']:>4.1f}%")
    ax.text(0.015, 0.02, "\n".join(lines),
            transform=ax.transAxes, fontsize=8.2, family="monospace", va="bottom",
            bbox=dict(facecolor="white", edgecolor="#bbb", alpha=0.9, pad=5))

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
axes = axes.flatten()
actual_window = series.loc[FROM:]

# cap y-axis so HW mul doesn't nuke readability — clip 2x highest reasonable price
ymax_cap = 18000

for i, (tag, label) in enumerate(MODELS):
    ax = axes[i]
    ax.plot(actual_window.index, actual_window.values,
            color="blue", linewidth=1.7, label="reálná cena")

    parts = []
    ins_path = ART / f"insample_{tag}.csv"
    if ins_path.exists():
        ins = pd.read_csv(ins_path, index_col=0, parse_dates=True).iloc[:, 0]
        parts.append(ins.loc[FROM:CUTOFF])
    if tag in fc.columns:
        parts.append(fc[tag])
    if parts:
        full = pd.concat(parts)
        ax.plot(full.index, full.values, color="red", linewidth=1.7,
                label=f"{label} (bez článků)")

    if f"{tag}_combined" in fc.columns:
        ax.plot(fc.index, fc[f"{tag}_combined"], color="green", linewidth=1.8,
                label=f"{label} + články")

    ax.axhline(naive_val, color="black", linewidth=1.4, linestyle="--",
               label=f"naive (${naive_val:.0f})")
    ax.axvline(CUTOFF, color="#888", linestyle=":", linewidth=1.2)

    ax.set_title(label)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5)
    if i % 2 == 0:
        ax.set_ylabel("USD / metric ton")
    if i >= 2:
        ax.set_xlabel("rok")
    ax.set_ylim(top=ymax_cap)
    metric_box(ax, tag)

fig.suptitle(f"Cocoa — exponenciální vyrovnávání + článkový residual ridge (cutoff {CUTOFF:%Y-%m}, from 2014)",
             fontsize=13)
fig.autofmt_xdate()
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = ART / "forecast_2014_onwards.png"
fig.savefig(out, dpi=130)
plt.close(fig)
print(f"saved: {out}")

# compact: forecast-only chart (all 4 combined vs actual + naive)
fig, ax = plt.subplots(figsize=(13, 6.5))
ax.plot(fc.index, fc["actual"], color="blue", linewidth=2.2, label="reálná cena")
colors = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd"]
for (tag, label), c in zip(MODELS, colors):
    if f"{tag}_combined" in fc.columns:
        ax.plot(fc.index, fc[f"{tag}_combined"], color=c, linewidth=1.8,
                label=f"{label} + články")
ax.axhline(naive_val, color="black", linewidth=1.6, linestyle="--",
           label=f"naive (${naive_val:.0f})")
ax.set_title(f"Cocoa — ETS + články (combined), forecast window (cutoff {CUTOFF:%Y-%m})")
ax.set_ylabel("USD / metric ton"); ax.set_xlabel("měsíc")
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.3)
fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(ART / "forecast_window_combined.png", dpi=130)
plt.close(fig)
print(f"saved: {ART / 'forecast_window_combined.png'}")
