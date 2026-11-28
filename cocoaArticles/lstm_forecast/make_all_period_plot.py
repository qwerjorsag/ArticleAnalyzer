"""Full-history plot for lstm_forecast: rolling 1-step BiLSTM across 2014-01..2026-09,
plus ridge-corrected combined (where article features exist, 2022-01+).

Reuses already-computed rolling 1-step predictions from bilstm_rolling_cutoffs
(2023-01..2026-09, 45 pts). Only the earlier 2014-01..2022-12 range is computed
fresh here (108 BiLSTM fits).
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "cocoaArticles/lstm_forecast"))
from run_cocoa_lstm_pipeline import load_series, build_bilstm  # noqa: E402
from awtapm.forecasting.frequency import infer_frequency_info  # noqa: E402

ART = PROJECT_ROOT / "cocoaArticles/lstm_forecast/artifacts"
ROLLING = PROJECT_ROOT / "cocoaArticles/bilstm_rolling_cutoffs/all_predictions.csv"

FROM = pd.Timestamp("2014-01-01")
CUTOFF = pd.Timestamp("2024-12-01")
EARLY_START = pd.Timestamp("2014-01-01")
EARLY_END = pd.Timestamp("2022-12-01")  # inclusive
FEAT_COLS = ["bull_strength", "bear_strength", "signed_strength",
             "n_bull_carry", "n_bear_carry", "n_articles_carry"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("all_period")


def main() -> None:
    series = load_series()
    freq = infer_frequency_info(series.index)

    # 1) later: reuse rolling_cutoffs
    rolling = pd.read_csv(ROLLING, parse_dates=["target_month"])
    rolling = rolling.set_index("target_month")[["actual", "prediction"]]
    log.info("reuse rolling 1-step from bilstm_rolling_cutoffs: %d rows (%s..%s)",
             len(rolling), rolling.index[0].date(), rolling.index[-1].date())

    # 2) early: fresh rolling 1-step 2014..2022-12
    early_targets = pd.date_range(EARLY_START, EARLY_END, freq="MS")
    log.info("fitting %d early rolling 1-step BiLSTM (2014-01..2022-12)...",
             len(early_targets))
    early_preds = []
    t0 = time.time()
    for i, t in enumerate(early_targets, 1):
        train = series.loc[: t - pd.DateOffset(months=1)]
        model = build_bilstm(seed=42).fit(train, freq)
        early_preds.append(float(model.predict(1)[0]))
        if i % 10 == 0 or i == len(early_targets):
            log.info("  %3d/%d  t=%s  pred=%.0f  elapsed=%.0fs",
                     i, len(early_targets), t.date(), early_preds[-1],
                     time.time() - t0)
    early_df = pd.DataFrame({"prediction": early_preds, "actual": series.loc[early_targets].values},
                            index=early_targets)

    # concat early + rolling
    all_pred = pd.concat([early_df, rolling])
    all_pred = all_pred[~all_pred.index.duplicated(keep="last")]
    all_pred.to_csv(ART / "rolling_1step_2014_to_2026.csv")
    log.info("full rolling 1-step: %d rows (%s..%s)",
             len(all_pred), all_pred.index[0].date(), all_pred.index[-1].date())

    # 3) load existing ridge + features (combined only where features exist, 2022-01+)
    feats = pd.read_csv(ART / "monthly_text_features.csv",
                        index_col=0, parse_dates=True)
    coefs = pd.read_csv(ART / "ridge_coefficients.csv")
    intercept = float(coefs.loc[coefs["feature"] == "intercept", "coef"].iloc[0])

    # rebuild scaler + ridge from the saved coefficients
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    means = coefs.loc[coefs["feature"].isin(FEAT_COLS), "mean"].values
    scales = coefs.loc[coefs["feature"].isin(FEAT_COLS), "scale"].values
    weights = coefs.loc[coefs["feature"].isin(FEAT_COLS), "coef"].values
    scaler = StandardScaler()
    scaler.mean_ = means; scaler.scale_ = scales; scaler.var_ = scales ** 2
    scaler.n_features_in_ = len(FEAT_COLS)
    ridge = Ridge()
    ridge.coef_ = weights; ridge.intercept_ = intercept
    ridge.n_features_in_ = len(FEAT_COLS)

    # combined only for months where features index exists
    combined_idx = feats.index.intersection(all_pred.index)
    X = scaler.transform(feats.loc[combined_idx, FEAT_COLS].values)
    text_corr = pd.Series(ridge.predict(X), index=combined_idx)
    combined = (all_pred.loc[combined_idx, "prediction"] + text_corr).rename("combined")
    pd.DataFrame({"text_correction": text_corr, "combined": combined}
                 ).to_csv(ART / "combined_1step_full_period.csv")

    # metrics pre vs post cutoff (optional)
    naive_pred = all_pred["actual"].shift(1); naive_pred.iloc[0] = series.loc[all_pred.index[0] - pd.DateOffset(months=1)]

    def _metrics(actual, pred, label):
        err = (pred - actual).dropna()
        return {"label": label,
                "mape_pct": float((err.abs() / actual.loc[err.index].abs()).mean() * 100),
                "rmse": float(np.sqrt((err ** 2).mean()))}

    summary = {"full_range_2014_2026_metrics": [
        _metrics(all_pred["actual"], all_pred["prediction"], "bilstm_1step"),
        _metrics(all_pred["actual"].loc[combined_idx], combined, "bilstm_1step+text"),
        _metrics(all_pred["actual"], naive_pred, "naive_1step"),
    ]}
    (ART / "full_period_summary.json").write_text(json.dumps(summary, indent=2))
    for m in summary["full_range_2014_2026_metrics"]:
        log.info("%-20s MAPE=%.2f%% RMSE=%.0f", m["label"], m["mape_pct"], m["rmse"])

    # 4) plot
    actual_window = series.loc[FROM:]
    naive_val = float(series.loc[CUTOFF])

    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.plot(actual_window.index, actual_window.values, color="blue", linewidth=1.6,
            label="reálná cena")
    ax.plot(all_pred.index, all_pred["prediction"], color="red", linewidth=1.7,
            label="BiLSTM 1-step (bez článků)")
    ax.plot(combined.index, combined.values, color="green", linewidth=1.7,
            label="BiLSTM 1-step + články  (jen tam, kde existují features)")
    ax.axvline(CUTOFF, color="#888", linestyle=":", linewidth=1.2)
    ax.text(CUTOFF, ax.get_ylim()[1]*0.95, "  cutoff 2024-12",
            color="#555", fontsize=9, va="top")
    ax.axvline(pd.Timestamp("2022-01-01"), color="#bbb", linestyle=":", linewidth=1.0)
    ax.text(pd.Timestamp("2022-01-01"), ax.get_ylim()[1]*0.88,
            "  features start 2022-01", color="#999", fontsize=9, va="top")
    ax.set_title("Cocoa — BiLSTM 1-step přes celé období 2014-01 → 2026-09 (rolling, re-fit každý měsíc)")
    ax.set_ylabel("USD / metric ton"); ax.set_xlabel("rok")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate(); fig.tight_layout()
    out = ART / "all_period_1step.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    log.info("saved: %s", out)


if __name__ == "__main__":
    main()
