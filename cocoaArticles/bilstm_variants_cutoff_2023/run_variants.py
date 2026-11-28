"""BiLSTM variants on cutoff 2023-12.

For each variant we:
  1. Fit BiLSTM on 1992-01..2021-12, recursive 24-step forecast → validation.
  2. Fit Ridge(article features → validation residuals).
  3. Fit BiLSTM on 1992-01..2023-12, recursive 33-step forecast → OOS.
  4. combined = BiLSTM_oos + Ridge(features for forecast window).

Variants shift one knob at a time from the default DeepModelConfig,
to show how it moves the error on this series.

Hyperparameter "knobs" explored:
  default         — baseline (hidden=96, layers=2, lags=24, dropout=0.2, epochs=80)
  wider           — hidden_size=192 (more capacity per step)
  deeper          — num_layers=3 (more sequential depth)
  longer_lookback — lags=36 (3-year window, more seasonality)
  long_training   — epochs=200, patience=25 (fit harder)
"""
from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "cocoaArticles/lstm_forecast"))
from run_cocoa_lstm_pipeline import (  # noqa: E402
    load_series, load_article_scores, build_monthly_features,
    fit_ridge, metrics,
)

from awtapm.forecasting.bilstm import BiLSTMForecaster  # noqa: E402
from awtapm.forecasting.deep_common import DeepModelConfig  # noqa: E402
from awtapm.forecasting.frequency import infer_frequency_info  # noqa: E402

BASE_DIR = PROJECT_ROOT / "cocoaArticles/bilstm_variants_cutoff_2023"
FEAT_COLS = ["bull_strength", "bear_strength", "signed_strength",
             "n_bull_carry", "n_bear_carry", "n_articles_carry"]

CUTOFF = pd.Timestamp("2023-12-01")
VAL_START = pd.Timestamp("2022-01-01")
TEST_START = pd.Timestamp("2024-01-01")
RANDOM_STATE = 42

DEFAULT_CFG = DeepModelConfig(
    hidden_size=96, num_layers=2, dense_units=32, dropout=0.2,
    epochs=80, batch_size=32, learning_rate=5e-4, patience=12,
    validation_fraction=0.15, gradient_clip_norm=1.0, lags=24,
    weight_decay=1e-4,
)

VARIANTS: dict[str, DeepModelConfig] = {
    "default":          DEFAULT_CFG,
    "wider":            replace(DEFAULT_CFG, hidden_size=192),
    "deeper":           replace(DEFAULT_CFG, num_layers=3),
    "longer_lookback":  replace(DEFAULT_CFG, lags=36),
    "long_training":    replace(DEFAULT_CFG, epochs=200, patience=25),
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("variants")


def fit_bilstm(train_s: pd.Series, horizon: int, cfg: DeepModelConfig) -> list[float]:
    model = BiLSTMForecaster(config=cfg, random_state=RANDOM_STATE)
    freq = infer_frequency_info(train_s.index)
    model.fit(train_s, freq)
    return model.predict(horizon)


def run_variant(name: str, cfg: DeepModelConfig,
                series: pd.Series, feats: pd.DataFrame) -> dict:
    sub = BASE_DIR / name
    sub.mkdir(parents=True, exist_ok=True)

    train_A = series.loc[: VAL_START - pd.DateOffset(months=1)]
    train_B = series.loc[: CUTOFF]
    val_actual = series.loc[VAL_START : CUTOFF]
    oos_actual = series.loc[TEST_START :]
    horizon_oos = len(oos_actual) if len(oos_actual) > 0 else 33

    t0 = time.time()
    val_preds_arr = fit_bilstm(train_A, len(val_actual), cfg)
    val_pred = pd.Series(val_preds_arr, index=val_actual.index)
    val_resid = val_actual - val_pred

    ridge, scaler, coefs = fit_ridge(val_resid, feats)
    coefs.to_csv(sub / "ridge_coefficients.csv", index=False)
    ridge_r2 = float(coefs.loc[coefs["feature"]=="intercept","coef"].iloc[0] * 0)  # noqa
    # recompute R² explicitly
    from sklearn.linear_model import Ridge
    import numpy as np
    X_val = scaler.transform(feats.loc[val_actual.index, FEAT_COLS].values)
    r2 = ridge.score(X_val, val_resid.values)

    oos_preds_arr = fit_bilstm(train_B, horizon_oos, cfg)
    oos_dates = pd.date_range(TEST_START, periods=horizon_oos, freq="MS")
    oos_pred = pd.Series(oos_preds_arr, index=oos_dates)

    X_oos = scaler.transform(feats.loc[oos_dates, FEAT_COLS].values)
    text_corr = pd.Series(ridge.predict(X_oos), index=oos_dates)
    combined = oos_pred + text_corr

    pd.DataFrame({
        "date": oos_dates,
        "actual": [float(oos_actual.get(d, np.nan)) for d in oos_dates],
        "bilstm": oos_pred.values,
        "text_correction": text_corr.values,
        "combined": combined.values,
    }).to_csv(sub / "forecast.csv", index=False)

    common = oos_actual.index.intersection(oos_dates)
    m_base = metrics(oos_actual.loc[common], oos_pred.loc[common], "bilstm")
    m_comb = metrics(oos_actual.loc[common], combined.loc[common], "bilstm+text")
    m_naive = metrics(oos_actual.loc[common],
                      pd.Series(train_B.iloc[-1], index=common), "naive_last_train")

    elapsed = time.time() - t0
    summary = {
        "variant": name,
        "config": {k: getattr(cfg, k) for k in ("hidden_size","num_layers",
                   "dense_units","dropout","epochs","batch_size","learning_rate",
                   "patience","lags","weight_decay")},
        "ridge_in_sample_r2": round(float(r2), 4),
        "elapsed_s": round(elapsed, 1),
        "metrics": [m_base, m_comb, m_naive],
    }
    (sub / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    log.info("[%s] elapsed=%.1fs R²=%.3f  BiLSTM MAPE=%.2f%% / +text MAPE=%.2f%% / naive=%.2f%%",
             name, elapsed, r2, m_base["mape_pct"], m_comb["mape_pct"], m_naive["mape_pct"])
    return summary


def main() -> None:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    series = load_series()

    articles = load_article_scores()
    feats_index = pd.date_range(pd.Timestamp("2022-01-01"),
                                series.index[-1], freq="MS")
    feats = build_monthly_features(articles, feats_index)
    feats.to_csv(BASE_DIR / "monthly_text_features.csv")

    results = []
    for name, cfg in VARIANTS.items():
        log.info("=== VARIANT %s ===", name)
        s = run_variant(name, cfg, series, feats)
        results.append(s)

    # souhrn
    rows = []
    for s in results:
        base_m = s["metrics"][0]; comb_m = s["metrics"][1]; naive_m = s["metrics"][2]
        rows.append({
            "variant": s["variant"],
            **s["config"],
            "ridge_R2": s["ridge_in_sample_r2"],
            "bilstm_MAPE": round(base_m["mape_pct"], 2),
            "bilstm_RMSE": round(base_m["rmse"], 0),
            "combined_MAPE": round(comb_m["mape_pct"], 2),
            "combined_RMSE": round(comb_m["rmse"], 0),
            "naive_MAPE": round(naive_m["mape_pct"], 2),
            "naive_RMSE": round(naive_m["rmse"], 0),
            "elapsed_s": s["elapsed_s"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "variants_summary.csv", index=False)
    log.info("\n%s", df.to_string(index=False))

    # souhrnný graf (2014+)
    fig, axes = plt.subplots(2, 1, figsize=(14, 11), sharex=True)
    series_tail = series.loc["2014-01":]
    axes[0].plot(series_tail.index, series_tail.values, color="blue", linewidth=1.6, label="reálná cena")
    axes[1].plot(series_tail.index, series_tail.values, color="blue", linewidth=1.6, label="reálná cena")
    colors = ["#d62728","#ff7f0e","#2ca02c","#9467bd","#1f77b4"]
    for (name, _cfg), color in zip(VARIANTS.items(), colors):
        fc = pd.read_csv(BASE_DIR / name / "forecast.csv",
                         parse_dates=["date"]).set_index("date")
        m = [r for r in rows if r["variant"] == name][0]
        axes[0].plot(fc.index, fc["bilstm"], color=color, linewidth=1.8, linestyle="--",
                     label=f"{name} BiLSTM  MAPE={m['bilstm_MAPE']}%")
        axes[1].plot(fc.index, fc["combined"], color=color, linewidth=1.8, linestyle="--",
                     label=f"{name} +text  MAPE={m['combined_MAPE']}%")
    for ax, title in zip(axes, ["BiLSTM (bez článků) — 5 variant",
                                "BiLSTM + ridge korekce — 5 variant"]):
        ax.axvline(CUTOFF, color="#888", linestyle=":", linewidth=1.2)
        ax.set_title(title); ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=9)
        ax.set_ylabel("USD / metric ton")
    axes[1].set_xlabel("rok")
    fig.suptitle(f"Cocoa — BiLSTM varianty (cutoff 2023-12, forecast 2024-01 → 2026-09)")
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(BASE_DIR / "variants_comparison.png", dpi=130)
    plt.close(fig)
    log.info("saved: %s", BASE_DIR / "variants_comparison.png")


if __name__ == "__main__":
    main()
