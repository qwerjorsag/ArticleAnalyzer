"""Generate forecast-window and all-years plots for a cutoff=2023 run."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "cocoaArticles/cutoff_2023/artifacts"
CUTOFF = pd.Timestamp("2023-12-01")
FC_START = pd.Timestamp("2024-01-01")

series = pd.read_csv(ROOT / "data/raw/time_series/fred/cocoa/series.csv",
                    parse_dates=["observation_date"]).rename(
    columns={"observation_date": "date", "PCOCOUSDM": "value"}).set_index("date")

# forecast file: name depends on forecast_start
fc_files = sorted(ART.glob("bilstm_forecast_*_onwards.csv"))
fc = pd.read_csv(fc_files[-1], parse_dates=["date"]).set_index("date")

# forecast-window only
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(fc.index, fc["actual"],              color="blue",  linewidth=2.2, label="reálná cena")
ax.plot(fc.index, fc["bilstm_prediction"],   color="red",   linewidth=2.0, label="BiLSTM (bez článků)")
ax.plot(fc.index, fc["combined_prediction"], color="green", linewidth=2.0, label="BiLSTM + články")
ax.set_title(f"Cocoa (PCOCOUSDM) — cutoff 2023-12, forecast {fc.index[0]:%Y-%m} → {fc.index[-1]:%Y-%m}")
ax.set_ylabel("USD / metric ton"); ax.set_xlabel("měsíc")
ax.legend(loc="upper left"); ax.grid(alpha=0.3)
fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(ART / "forecast_window.png", dpi=130); plt.close(fig)

# all years
fig, ax = plt.subplots(figsize=(14, 6.5))
ax.plot(series.index, series["value"], color="blue", linewidth=1.6, label="reálná cena")
ax.plot(fc.index, fc["bilstm_prediction"], color="red", linewidth=2.0, label="BiLSTM (bez článků)")
ax.plot(fc.index, fc["combined_prediction"], color="green", linewidth=2.0, label="BiLSTM + články")
ax.axvline(CUTOFF, color="#888", linestyle=":", linewidth=1.2)
ax.text(CUTOFF, ax.get_ylim()[1]*0.95, "  cutoff 2023-12",
        color="#555", fontsize=9, va="top", ha="left")
ax.set_title(f"Cocoa (PCOCOUSDM) — all years  (1992-01 → {series.index[-1]:%Y-%m}), cutoff 2023-12")
ax.set_ylabel("USD / metric ton"); ax.set_xlabel("rok")
ax.legend(loc="upper left"); ax.grid(alpha=0.3)
fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(ART / "all_years.png", dpi=130); plt.close(fig)

print(f"saved: {ART/'forecast_window.png'}")
print(f"saved: {ART/'all_years.png'}")
