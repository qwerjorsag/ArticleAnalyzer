"""Exponential-smoothing baselines + article residual ridge correction.

For each ETS model we:
  1. Fit on train_A (train_end - val_months), forecast val_months → validation path.
  2. Train a Ridge on article features (horizon-weighted carry) → validation residuals.
  3. Fit on train_B (through train_end), forecast horizon → OOS base.
  4. combined = OOS base + Ridge(features for forecast window).

Models:
  - SES
  - Holt (double exp, linear trend)
  - Holt-Winters additive
  - Holt-Winters multiplicative
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "cocoaArticles/lstm_forecast"))
from run_cocoa_lstm_pipeline import (  # noqa: E402
    load_series, load_article_scores, build_monthly_features, fit_ridge, metrics,
)

from awtapm.forecasting.classical import (  # noqa: E402
    SimpleExponentialSmoothingForecaster,
    HoltForecaster,
    HoltWintersForecaster,
)
from awtapm.forecasting.frequency import infer_frequency_info  # noqa: E402

warnings.simplefilter("ignore")
log = logging.getLogger("ets")

FEAT_COLS = ["bull_strength", "bear_strength", "signed_strength",
             "n_bull_carry", "n_bear_carry", "n_articles_carry"]

MODELS: list[tuple[str, callable]] = [
    ("ses",    lambda: SimpleExponentialSmoothingForecaster()),
    ("holt",   lambda: HoltForecaster()),
    ("hw_add", lambda: HoltWintersForecaster(seasonal="add", trend="add")),
    ("hw_mul", lambda: HoltWintersForecaster(seasonal="mul", trend="add")),
]


def fit_once(factory, train_series: pd.Series, horizon: int, label: str):
    freq = infer_frequency_info(train_series.index)
    model = factory().fit(train_series, freq)
    preds = model.predict(horizon)
    log.info("  %s: horizon=%d first=%.0f last=%.0f", label, horizon, preds[0], preds[-1])
    return model, preds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-end", default="2024-12")
    p.add_argument("--val-months", type=int, default=24)
    p.add_argument("--out-dir", default="cocoaArticles/exponential_smoothing/artifacts")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    val_end = pd.Timestamp(args.train_end + "-01")
    forecast_start = val_end + pd.DateOffset(months=1)
    train_a_end = val_end - pd.DateOffset(months=args.val_months)
    val_start = train_a_end + pd.DateOffset(months=1)

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / "logs" / "pipeline.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w"); fh.setFormatter(fmt); root.addHandler(fh)
    sh = logging.StreamHandler(); sh.setFormatter(fmt); root.addHandler(sh)

    log.info("config: train_end=%s val_months=%d out_dir=%s",
             val_end.strftime("%Y-%m"), args.val_months, out_dir)
    series = load_series()
    train_A = series.loc[:train_a_end]
    train_B = series.loc[:val_end]
    val_actual = series.loc[val_start:val_end]
    oos_actual = series.loc[forecast_start:]
    horizon_B = len(oos_actual) if len(oos_actual) > 0 else 24
    log.info("splits: train_A=%d, train_B=%d, val=%d, oos=%d",
             len(train_A), len(train_B), len(val_actual), len(oos_actual))

    # article features
    articles = load_article_scores()
    feats_start = min(pd.Timestamp("2022-01-01"), val_start - pd.DateOffset(months=12))
    feats_end = (oos_actual.index[-1] if len(oos_actual) > 0
                 else val_end + pd.DateOffset(months=24))
    feats_index = pd.date_range(feats_start, feats_end, freq="MS")
    feats = build_monthly_features(articles, feats_index)
    feats.to_csv(out_dir / "monthly_text_features.csv")

    # per-model: fit_A → val forecast, ridge, fit_B → oos forecast, combined
    oos_index = pd.date_range(forecast_start, periods=horizon_B, freq="MS")
    results = {}
    forecast_cols = {"date": oos_index,
                     "actual": [oos_actual.get(d, np.nan) for d in oos_index]}
    insample_dumps: dict[str, pd.Series] = {}

    for tag, factory in MODELS:
        log.info("=== %s ===", tag)
        try:
            model_A, val_preds = fit_once(factory, train_A, len(val_actual), f"{tag} fit_A")
        except Exception as e:
            log.warning("%s fit_A failed: %s", tag, e)
            continue
        val_bilstm_like = pd.Series(val_preds, index=val_actual.index)
        val_resid = val_actual - val_bilstm_like

        ridge, scaler, coefs = fit_ridge(val_resid, feats)
        coefs.to_csv(out_dir / f"ridge_coefficients_{tag}.csv", index=False)

        try:
            model_B, oos_preds = fit_once(factory, train_B, horizon_B, f"{tag} fit_B")
        except Exception as e:
            log.warning("%s fit_B failed: %s", tag, e)
            continue
        oos_base = pd.Series(oos_preds, index=oos_index)

        X = scaler.transform(feats.loc[oos_index, FEAT_COLS].values)
        text_corr = pd.Series(ridge.predict(X), index=oos_index)
        combined = oos_base + text_corr

        forecast_cols[tag] = oos_base.values
        forecast_cols[f"{tag}_text_corr"] = text_corr.values
        forecast_cols[f"{tag}_combined"] = combined.values

        # in-sample fittedvalues (if model exposes .model with fittedvalues)
        try:
            fv = model_B.model.fittedvalues
            insample_dumps[tag] = pd.Series(fv.values, index=train_B.index[-len(fv):])
        except Exception:
            pass

        common = oos_actual.index.intersection(oos_index)
        m_base = metrics(oos_actual.loc[common], oos_base.loc[common], tag) if len(common) >= 2 else None
        m_comb = metrics(oos_actual.loc[common], combined.loc[common], f"{tag}+text") if len(common) >= 2 else None
        results[tag] = {"base": m_base, "combined": m_comb}
        if m_base:
            log.info("[%s]  base rmse=%.0f smape=%.2f%% dir=%.1f%%",
                     tag, m_base["rmse"], m_base["smape_pct"], m_base["directional_accuracy_pct"])
            log.info("[%s] +text rmse=%.0f smape=%.2f%% dir=%.1f%%",
                     tag, m_comb["rmse"], m_comb["smape_pct"], m_comb["directional_accuracy_pct"])

    forecast_cols["naive_last_train"] = float(train_B.iloc[-1])
    pd.DataFrame(forecast_cols).to_csv(out_dir / "forecast.csv", index=False)

    for tag, s in insample_dumps.items():
        s.to_csv(out_dir / f"insample_{tag}.csv")

    naive_m = None
    if len(oos_actual) >= 2:
        common = oos_actual.index.intersection(oos_index)
        naive_m = metrics(oos_actual.loc[common],
                          pd.Series(float(train_B.iloc[-1]), index=common),
                          "naive_last_train")
        log.info("naive rmse=%.0f smape=%.2f%% dir=%.1f%%",
                 naive_m["rmse"], naive_m["smape_pct"], naive_m["directional_accuracy_pct"])

    summary = {"train_end": val_end.strftime("%Y-%m"),
               "val_months": args.val_months,
               "forecast_months": int(len(oos_actual)),
               "naive_last_train": float(train_B.iloc[-1]),
               "per_model": results,
               "naive": naive_m}
    (out_dir / "evaluation_metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("done. artifacts in %s", out_dir)


if __name__ == "__main__":
    main()
