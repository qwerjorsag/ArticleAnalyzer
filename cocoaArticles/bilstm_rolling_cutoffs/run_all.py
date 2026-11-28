"""Rolling cutoffs — one per month, 1-step-ahead BiLSTM.

Cutoff is shifted month-by-month. For each target month t in
[2023-01 .. 2026-09]:
  - fit BiLSTM on series[: t-1]  (= cutoff is t-1)
  - predict t (1 step ahead)

Collect the predictions, compute MAPE/RMSE/SMAPE/directional over all months,
compare with naive_1step (y[t] = y[t-1]) baseline.

Each target month lands in its own subfolder with its (actual, pred) row.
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
BASE_DIR = PROJECT_ROOT / "cocoaArticles/bilstm_rolling_cutoffs"
sys.path.insert(0, str(PROJECT_ROOT / "cocoaArticles/lstm_forecast"))
from run_cocoa_lstm_pipeline import load_series, build_bilstm, metrics  # noqa: E402

from awtapm.forecasting.frequency import infer_frequency_info  # noqa: E402

START_TARGET = pd.Timestamp("2023-01-01")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("rolling_month")


def main() -> None:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    series = load_series()
    freq = infer_frequency_info(series.index)
    targets = series.loc[START_TARGET:].index
    log.info("targets: %d months (%s .. %s)", len(targets),
             targets[0].date(), targets[-1].date())

    rows = []
    t0 = time.time()
    for i, t in enumerate(targets, 1):
        cutoff = t - pd.DateOffset(months=1)
        train = series.loc[: cutoff]
        model = build_bilstm(seed=42).fit(train, freq)
        pred = float(model.predict(1)[0])
        actual = float(series.loc[t])
        rows.append({"target_month": t, "cutoff": cutoff,
                     "actual": actual, "prediction": pred})

        # per-month subfolder with just (actual, prediction)
        sub = BASE_DIR / f"month_{t:%Y_%m}"
        sub.mkdir(exist_ok=True)
        pd.DataFrame([{"target_month": t.strftime("%Y-%m"),
                       "cutoff": cutoff.strftime("%Y-%m"),
                       "actual": actual, "prediction": pred,
                       "error": pred - actual,
                       "abs_pct_error": 100 * abs(pred - actual) / actual}]
                     ).to_csv(sub / "prediction.csv", index=False)

        if i % 5 == 0 or i == len(targets):
            elapsed = time.time() - t0
            log.info("  %3d/%d  target=%s  pred=%.0f actual=%.0f  elapsed=%.0fs",
                     i, len(targets), t.date(), pred, actual, elapsed)

    df = pd.DataFrame(rows)
    df["abs_pct_error"] = 100 * (df["prediction"] - df["actual"]).abs() / df["actual"]
    df.to_csv(BASE_DIR / "all_predictions.csv", index=False)

    actual_s = pd.Series(df["actual"].values, index=df["target_month"])
    pred_s = pd.Series(df["prediction"].values, index=df["target_month"])
    naive_pred = actual_s.shift(1)
    naive_pred.iloc[0] = series.loc[df["target_month"].iloc[0] - pd.DateOffset(months=1)]

    m_bilstm = metrics(actual_s, pred_s, "bilstm_1step")
    m_naive = metrics(actual_s, naive_pred, "naive_1step")

    summary = {"n_months": len(df),
               "first_target": df["target_month"].iloc[0].strftime("%Y-%m"),
               "last_target": df["target_month"].iloc[-1].strftime("%Y-%m"),
               "metrics": [m_bilstm, m_naive]}
    (BASE_DIR / "mape_summary.json").write_text(json.dumps(summary, indent=2))

    log.info("bilstm 1-step: MAPE=%.2f%% RMSE=%.0f SMAPE=%.2f%% dir=%.1f%%",
             m_bilstm["mape_pct"], m_bilstm["rmse"],
             m_bilstm["smape_pct"], m_bilstm["directional_accuracy_pct"])
    log.info("naive  1-step: MAPE=%.2f%% RMSE=%.0f SMAPE=%.2f%% dir=%.1f%%",
             m_naive["mape_pct"], m_naive["rmse"],
             m_naive["smape_pct"], m_naive["directional_accuracy_pct"])

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(series.loc["2014-01":].index, series.loc["2014-01":].values,
            color="blue", linewidth=1.6, label="reálná cena")
    ax.plot(df["target_month"], df["prediction"], color="red", linewidth=2.0,
            label=f"BiLSTM 1-step (re-fit každý měsíc, cutoff=t-1)")
    ax.axvline(START_TARGET - pd.DateOffset(months=1), color="#888",
               linestyle=":", linewidth=1.2)
    ax.text(START_TARGET - pd.DateOffset(months=1), ax.get_ylim()[1]*0.95,
            "  start rolling 2023-01", color="#555", fontsize=9, va="top")
    ax.set_title(f"Cocoa — BiLSTM rolling cutoffs (1-step ahead, cutoff posouvá po měsících)\n"
                 f"BiLSTM MAPE = {m_bilstm['mape_pct']:.2f}% ({m_bilstm['rmse']:.0f} RMSE)   |   "
                 f"naive MAPE = {m_naive['mape_pct']:.2f}% ({m_naive['rmse']:.0f} RMSE)")
    ax.set_ylabel("USD / metric ton"); ax.set_xlabel("rok")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(BASE_DIR / "rolling_vs_actual.png", dpi=130)
    plt.close(fig)
    log.info("saved: %s", BASE_DIR / "rolling_vs_actual.png")


if __name__ == "__main__":
    main()
