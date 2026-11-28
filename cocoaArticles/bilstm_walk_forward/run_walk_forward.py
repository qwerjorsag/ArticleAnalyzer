"""One-step-ahead rolling BiLSTM backtest.

Cutoff t0 = 2023-12 (first prediction = 2024-01). For each target month t in
[2024-01 .. end-of-series], we:
  - fit BiLSTM on series[: t-1]
  - predict 1 step → prediction for t
  - record (t, actual, pred)
After the loop we compute MAPE / RMSE / SMAPE / directional over all
predictions, save CSV + a plot with actual vs 1-step preds.

Fair comparison: the model only ever sees past data, re-fitted each month.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "cocoaArticles/lstm_forecast"))
from run_cocoa_lstm_pipeline import load_series, build_bilstm, metrics  # noqa: E402

from awtapm.forecasting.frequency import infer_frequency_info  # noqa: E402

OUT_DIR = PROJECT_ROOT / "cocoaArticles/bilstm_walk_forward/artifacts"
LOG_PATH = PROJECT_ROOT / "cocoaArticles/bilstm_walk_forward/logs/pipeline.log"

START_TARGET = pd.Timestamp("2024-01-01")  # first month to predict

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("walk_forward")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(LOG_PATH, mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logging.getLogger().addHandler(fh)

    series = load_series()
    freq = infer_frequency_info(series.index)
    log.info("series: %d points, %s -> %s", len(series),
             series.index[0].date(), series.index[-1].date())

    targets = series.loc[START_TARGET:].index
    log.info("walk-forward targets: %d months (%s .. %s)",
             len(targets), targets[0].date(), targets[-1].date())

    rows = []
    t_start = time.time()
    for i, target in enumerate(targets, 1):
        train = series.loc[: target - pd.DateOffset(months=1)]
        model = build_bilstm(seed=42).fit(train, freq)
        pred = float(model.predict(1)[0])
        actual = float(series.loc[target])
        rows.append({"date": target, "actual": actual, "prediction": pred})
        if i % 5 == 0 or i == len(targets):
            elapsed = time.time() - t_start
            log.info("  %3d/%d  target=%s  pred=%.0f actual=%.0f  elapsed=%.0fs",
                     i, len(targets), target.date(), pred, actual, elapsed)

    df = pd.DataFrame(rows).set_index("date")
    df.to_csv(OUT_DIR / "walk_forward_predictions.csv")

    actual_s = df["actual"]; pred_s = df["prediction"]
    m = metrics(actual_s, pred_s, "bilstm_1step")
    naive_pred = actual_s.shift(1).bfill()
    m_naive = metrics(actual_s, naive_pred, "naive_1step")

    out = {"start_target": str(START_TARGET.date()),
           "end_target": str(df.index[-1].date()),
           "n_months": len(df),
           "metrics": [m, m_naive]}
    (OUT_DIR / "evaluation_metrics.json").write_text(json.dumps(out, indent=2))
    log.info("bilstm 1-step: MAPE=%.2f%% RMSE=%.0f SMAPE=%.2f%% dir=%.1f%%",
             m["mape_pct"], m["rmse"], m["smape_pct"], m["directional_accuracy_pct"])
    log.info("naive  1-step: MAPE=%.2f%% RMSE=%.0f SMAPE=%.2f%% dir=%.1f%%",
             m_naive["mape_pct"], m_naive["rmse"], m_naive["smape_pct"], m_naive["directional_accuracy_pct"])

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(series.loc["2014-01":].index, series.loc["2014-01":].values,
            color="blue", linewidth=1.6, label="reálná cena")
    ax.plot(df.index, df["prediction"], color="red", linewidth=2.0,
            label="BiLSTM 1-step ahead (re-fit každý měsíc)")
    ax.axvline(START_TARGET - pd.DateOffset(months=1),
               color="#888", linestyle=":", linewidth=1.2)
    ax.text(START_TARGET - pd.DateOffset(months=1), ax.get_ylim()[1]*0.95,
            "  start walk-forward 2024-01", color="#555", fontsize=9, va="top")
    ax.set_title(f"Cocoa — BiLSTM one-step-ahead walk-forward (from {START_TARGET:%Y-%m})\n"
                 f"MAPE = {m['mape_pct']:.2f}%, RMSE = {m['rmse']:.0f}, dir-acc = {m['directional_accuracy_pct']:.1f}%")
    ax.set_ylabel("USD / metric ton"); ax.set_xlabel("rok")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(OUT_DIR / "walk_forward_vs_actual.png", dpi=130)
    plt.close(fig)
    log.info("saved plot: %s", OUT_DIR / "walk_forward_vs_actual.png")


if __name__ == "__main__":
    main()
