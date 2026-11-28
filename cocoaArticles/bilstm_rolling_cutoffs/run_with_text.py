"""Rolling cutoffs (per-month 1-step) + article-ridge residual correction.

Phase 1 — validation: walk-forward BiLSTM for 2022-01..2022-12 (12m).
Phase 2 — fit Ridge(article features → validation residuals).
Phase 3 — reuse existing rolling predictions 2023-01..2026-09 (from all_predictions.csv)
          and apply ridge correction. Report MAPE for base / +text / naive.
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
from run_cocoa_lstm_pipeline import (  # noqa: E402
    load_series, build_bilstm, metrics,
    load_article_scores, build_monthly_features, fit_ridge,
)
from awtapm.forecasting.frequency import infer_frequency_info  # noqa: E402

VAL_START = pd.Timestamp("2022-01-01")
VAL_END = pd.Timestamp("2022-12-01")
FEAT_COLS = ["bull_strength", "bear_strength", "signed_strength",
             "n_bull_carry", "n_bear_carry", "n_articles_carry"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("rolling_with_text")


def walk_forward_1step(series: pd.Series, targets, freq, label: str) -> pd.Series:
    preds = []
    t0 = time.time()
    for i, t in enumerate(targets, 1):
        train = series.loc[: t - pd.DateOffset(months=1)]
        model = build_bilstm(seed=42).fit(train, freq)
        preds.append(float(model.predict(1)[0]))
        if i % 4 == 0 or i == len(targets):
            log.info("  [%s] %3d/%d  t=%s  pred=%.0f  elapsed=%.0fs",
                     label, i, len(targets), t.date(), preds[-1], time.time() - t0)
    return pd.Series(preds, index=targets)


def main() -> None:
    series = load_series()
    freq = infer_frequency_info(series.index)

    val_targets = pd.date_range(VAL_START, VAL_END, freq="MS")
    log.info("=== phase 1: validation walk-forward %d months (%s..%s) ===",
             len(val_targets), val_targets[0].date(), val_targets[-1].date())

    val_preds = walk_forward_1step(series, val_targets, freq, "val")
    val_actual = series.loc[val_targets]
    val_resid = val_actual - val_preds
    log.info("val residuals: mean=%.0f  std=%.0f  min=%.0f  max=%.0f",
             val_resid.mean(), val_resid.std(), val_resid.min(), val_resid.max())

    articles = load_article_scores()
    feats_index = pd.date_range(pd.Timestamp("2022-01-01"),
                                series.index[-1], freq="MS")
    feats = build_monthly_features(articles, feats_index)
    feats.to_csv(BASE_DIR / "monthly_text_features_rolling.csv")

    ridge, scaler, coefs = fit_ridge(val_resid, feats)
    coefs.to_csv(BASE_DIR / "ridge_coefficients_rolling.csv", index=False)

    log.info("=== phase 3: apply ridge to existing rolling predictions ===")
    # reuse the 45 predictions computed earlier
    all_preds = pd.read_csv(BASE_DIR / "all_predictions.csv",
                            parse_dates=["target_month", "cutoff"])
    all_preds = all_preds.set_index("target_month")
    test_targets = all_preds.index

    X = scaler.transform(feats.loc[test_targets, FEAT_COLS].values)
    text_corr = pd.Series(ridge.predict(X), index=test_targets)
    combined = pd.Series(all_preds["prediction"].values, index=test_targets) + text_corr
    actual_s = pd.Series(all_preds["actual"].values, index=test_targets)

    # naive
    naive_pred = actual_s.shift(1)
    naive_pred.iloc[0] = series.loc[test_targets[0] - pd.DateOffset(months=1)]

    out = pd.DataFrame({
        "target_month": test_targets,
        "cutoff": all_preds["cutoff"].values,
        "actual": actual_s.values,
        "bilstm_1step": all_preds["prediction"].values,
        "text_correction": text_corr.values,
        "combined": combined.values,
        "naive_1step": naive_pred.values,
    })
    out.to_csv(BASE_DIR / "all_predictions_with_text.csv", index=False)

    m_base = metrics(actual_s, pd.Series(all_preds["prediction"].values, index=test_targets), "bilstm_1step")
    m_comb = metrics(actual_s, combined, "bilstm_1step+text")
    m_naive = metrics(actual_s, naive_pred, "naive_1step")

    summary = {"validation_months": len(val_targets),
               "test_months": len(test_targets),
               "ridge_intercept": float(coefs.loc[coefs["feature"] == "intercept", "coef"].iloc[0]),
               "metrics": [m_base, m_comb, m_naive]}
    (BASE_DIR / "mape_summary_with_text.json").write_text(json.dumps(summary, indent=2))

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
    ax.plot(test_targets, all_preds["prediction"].values, color="red", linewidth=2.0,
            label=f"BiLSTM 1-step (bez článků)  MAPE={m_base['mape_pct']:.1f}%")
    ax.plot(test_targets, combined.values, color="green", linewidth=2.0,
            label=f"BiLSTM 1-step + články  MAPE={m_comb['mape_pct']:.1f}%")
    ax.axvline(VAL_START - pd.DateOffset(months=1), color="#bbb", linestyle=":", linewidth=1.2)
    ax.axvline(test_targets[0] - pd.DateOffset(months=1), color="#888", linestyle=":", linewidth=1.2)
    ax.text(VAL_START - pd.DateOffset(months=1), ax.get_ylim()[1]*0.95,
            "  val start 2022-01", color="#999", fontsize=9, va="top")
    ax.text(test_targets[0] - pd.DateOffset(months=1), ax.get_ylim()[1]*0.88,
            "  rolling start 2023-01", color="#555", fontsize=9, va="top")
    ax.set_title(f"Cocoa — BiLSTM rolling cutoffs 1-step + článkový ridge (val 2022, rolling 2023-01 → 2026-09)\n"
                 f"BiLSTM MAPE={m_base['mape_pct']:.2f}%   +text MAPE={m_comb['mape_pct']:.2f}%   naive MAPE={m_naive['mape_pct']:.2f}%")
    ax.set_ylabel("USD / metric ton"); ax.set_xlabel("rok")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(BASE_DIR / "rolling_with_text.png", dpi=130)
    plt.close(fig)
    log.info("saved: %s", BASE_DIR / "rolling_with_text.png")


if __name__ == "__main__":
    main()
