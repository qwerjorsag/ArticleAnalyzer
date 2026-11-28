"""One-step walk-forward BiLSTM + article-ridge residual correction.

Pipeline:
  1. Walk-forward phase 1 (validation): for each month m in [2022-01..2023-12],
     fit BiLSTM on 1992-01..m-1, predict m. Collect validation residuals.
  2. Fit Ridge(article_features → validation_residuals).
  3. Walk-forward phase 2 (test): for each month t in [2024-01..end],
     fit BiLSTM on 1992-01..t-1, predict t. combined = pred + ridge(features_t).
  4. Metrics for bilstm vs bilstm+text vs naive_1step over phase 2 months.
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
from run_cocoa_lstm_pipeline import (  # noqa: E402
    load_series, build_bilstm, metrics,
    load_article_scores, build_monthly_features, fit_ridge,
)

from awtapm.forecasting.frequency import infer_frequency_info  # noqa: E402

OUT_DIR = PROJECT_ROOT / "cocoaArticles/bilstm_walk_forward/artifacts"
LOG_PATH = PROJECT_ROOT / "cocoaArticles/bilstm_walk_forward/logs/pipeline_with_text.log"

VAL_START = pd.Timestamp("2022-01-01")
VAL_END = pd.Timestamp("2023-12-01")   # inclusive
TEST_START = pd.Timestamp("2024-01-01")
FEAT_COLS = ["bull_strength", "bear_strength", "signed_strength",
             "n_bull_carry", "n_bear_carry", "n_articles_carry"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("walk_forward_text")


def walk_forward_1step(series: pd.Series, targets: pd.DatetimeIndex,
                       freq, phase: str) -> pd.Series:
    preds = []
    t0 = time.time()
    for i, t in enumerate(targets, 1):
        train = series.loc[: t - pd.DateOffset(months=1)]
        model = build_bilstm(seed=42).fit(train, freq)
        preds.append(float(model.predict(1)[0]))
        if i % 6 == 0 or i == len(targets):
            log.info("  [%s] %3d/%d  t=%s  pred=%.0f  elapsed=%.0fs",
                     phase, i, len(targets), t.date(), preds[-1], time.time() - t0)
    return pd.Series(preds, index=targets)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(LOG_PATH, mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logging.getLogger().addHandler(fh)

    series = load_series()
    freq = infer_frequency_info(series.index)

    val_targets = pd.date_range(VAL_START, VAL_END, freq="MS")
    test_targets = pd.date_range(TEST_START, series.index[-1], freq="MS")
    log.info("validation months: %d (%s..%s)", len(val_targets),
             val_targets[0].date(), val_targets[-1].date())
    log.info("test months: %d (%s..%s)", len(test_targets),
             test_targets[0].date(), test_targets[-1].date())

    # article features
    articles = load_article_scores()
    feats_index = pd.date_range(min(VAL_START, series.index[0]),
                                series.index[-1], freq="MS")
    feats = build_monthly_features(articles, feats_index)
    feats.to_csv(OUT_DIR / "monthly_text_features_wf.csv")

    # Phase 1: validation walk-forward
    log.info("=== phase 1: validation walk-forward ===")
    val_preds = walk_forward_1step(series, val_targets, freq, "val")
    val_actual = series.loc[val_targets]
    val_resid = val_actual - val_preds
    log.info("val residuals: mean=%.0f  std=%.0f  min=%.0f  max=%.0f",
             val_resid.mean(), val_resid.std(), val_resid.min(), val_resid.max())

    ridge, scaler, coefs = fit_ridge(val_resid, feats)
    coefs.to_csv(OUT_DIR / "ridge_coefficients_wf.csv", index=False)

    # Phase 2: test walk-forward
    log.info("=== phase 2: test walk-forward ===")
    test_preds = walk_forward_1step(series, test_targets, freq, "test")
    test_actual = series.loc[test_targets]

    X_test = scaler.transform(feats.loc[test_targets, FEAT_COLS].values)
    text_corr = pd.Series(ridge.predict(X_test), index=test_targets)
    combined = test_preds + text_corr

    out = pd.DataFrame({
        "date": test_targets,
        "actual": test_actual.values,
        "bilstm_1step": test_preds.values,
        "text_correction": text_corr.values,
        "combined": combined.values,
    })
    out.to_csv(OUT_DIR / "walk_forward_with_text.csv", index=False)

    # metrics
    naive_pred = test_actual.shift(1)
    # fill first naive with the last known pre-test value
    naive_pred.iloc[0] = series.loc[test_targets[0] - pd.DateOffset(months=1)]
    m_base = metrics(test_actual, test_preds, "bilstm_1step")
    m_comb = metrics(test_actual, combined, "bilstm_1step+text")
    m_naive = metrics(test_actual, naive_pred, "naive_1step")

    summary = {
        "validation_months": len(val_targets),
        "test_months": len(test_targets),
        "ridge_intercept": float(coefs.loc[coefs["feature"] == "intercept", "coef"].iloc[0]),
        "metrics": [m_base, m_comb, m_naive],
    }
    (OUT_DIR / "evaluation_metrics_with_text.json").write_text(json.dumps(summary, indent=2))

    for m in summary["metrics"]:
        log.info("%-18s MAPE=%.2f%% RMSE=%.0f SMAPE=%.2f%% dir=%.1f%%",
                 m["label"], m["mape_pct"], m["rmse"], m["smape_pct"], m["directional_accuracy_pct"])

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(series.loc["2014-01":].index, series.loc["2014-01":].values,
            color="blue", linewidth=1.6, label="reálná cena")
    ax.plot(test_preds.index, test_preds.values, color="red", linewidth=2.0,
            label=f"BiLSTM 1-step (bez článků)  MAPE={m_base['mape_pct']:.1f}%")
    ax.plot(combined.index, combined.values, color="green", linewidth=2.0,
            label=f"BiLSTM 1-step + články  MAPE={m_comb['mape_pct']:.1f}%")
    ax.axvline(TEST_START - pd.DateOffset(months=1), color="#888",
               linestyle=":", linewidth=1.2)
    ax.axvline(VAL_START - pd.DateOffset(months=1), color="#bbb",
               linestyle=":", linewidth=1.2)
    ax.text(VAL_START - pd.DateOffset(months=1), ax.get_ylim()[1]*0.95,
            "  val start 2022-01", color="#999", fontsize=9, va="top")
    ax.text(TEST_START - pd.DateOffset(months=1), ax.get_ylim()[1]*0.88,
            "  test start 2024-01", color="#555", fontsize=9, va="top")
    ax.set_title("Cocoa — BiLSTM walk-forward 1-step + článkový ridge (val 2022-23, test 2024-01→2026-09)\n"
                 f"BiLSTM MAPE={m_base['mape_pct']:.2f}%   +text MAPE={m_comb['mape_pct']:.2f}%   naive MAPE={m_naive['mape_pct']:.2f}%")
    ax.set_ylabel("USD / metric ton"); ax.set_xlabel("rok")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(OUT_DIR / "walk_forward_with_text.png", dpi=130)
    plt.close(fig)
    log.info("saved: %s", OUT_DIR / "walk_forward_with_text.png")


if __name__ == "__main__":
    main()
