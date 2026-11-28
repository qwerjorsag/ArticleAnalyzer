"""SARIMAX with article features as exogenous regressors (not residual).

Train on 1992-01..train_end with article-signal exog columns (zero where no
articles exist pre-2010); forecast 2025-2026 with the known exog for those
months. Compares against a plain SARIMAX (no exog) baseline and naive.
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
from statsmodels.tsa.statespace.sarimax import SARIMAX

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "cocoaArticles/lstm_forecast"))
from run_cocoa_lstm_pipeline import (  # noqa: E402
    load_series, load_article_scores, build_monthly_features, metrics,
)

log = logging.getLogger("sarimax_exog")
warnings.simplefilter("ignore")

EXOG_COLS = ["bull_strength", "bear_strength", "n_articles_carry"]


def best_sarimax(endog: pd.Series, exog: pd.DataFrame | None) -> tuple:
    """Small grid search over (p,d,q) × (P,D,Q,12); returns (fitted, order, seas)."""
    best = None
    best_meta = None
    for order in ((1, 1, 0), (1, 1, 1), (2, 1, 1)):
        for sord in ((0, 1, 1, 12), (1, 1, 0, 12)):
            try:
                f = SARIMAX(endog, exog=exog, order=order, seasonal_order=sord,
                            enforce_stationarity=False, enforce_invertibility=False,
                            simple_differencing=False).fit(disp=False, maxiter=80)
                if best is None or f.aic < best.aic:
                    best, best_meta = f, (order, sord)
            except Exception as e:
                log.debug("  skip order=%s sord=%s err=%s", order, sord, e)
                continue
    return best, best_meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-end", default="2024-12")
    p.add_argument("--out-dir", default="cocoaArticles/sarimax_exog/artifacts")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    train_end = pd.Timestamp(args.train_end + "-01")
    forecast_start = train_end + pd.DateOffset(months=1)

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

    log.info("config: train_end=%s out_dir=%s", train_end.strftime("%Y-%m"), out_dir)

    series = load_series()
    train = series.loc[:train_end]
    oos_actual = series.loc[forecast_start:]
    log.info("series: %d points, train=%d, oos=%d",
             len(series), len(train), len(oos_actual))

    # article features over the FULL range 1992-01 .. end of forecast window
    articles = load_article_scores()
    full_index = pd.date_range(series.index[0], max(series.index[-1], oos_actual.index[-1] if len(oos_actual) else train_end + pd.DateOffset(months=24)), freq="MS")
    feats = build_monthly_features(articles, full_index)
    feats.to_csv(out_dir / "monthly_text_features.csv")
    log.info("features: %d months, cols=%s", len(feats), EXOG_COLS)

    exog_train = feats.loc[train.index, EXOG_COLS]
    horizon = len(oos_actual) if len(oos_actual) > 0 else 24
    exog_future_index = pd.date_range(forecast_start, periods=horizon, freq="MS")
    exog_future = feats.loc[exog_future_index, EXOG_COLS]

    # Fit SARIMAX with exog
    log.info("fitting SARIMAX WITH exog...")
    fit_exog, meta_exog = best_sarimax(train, exog_train)
    log.info("exog SARIMAX best: order=%s seasonal=%s aic=%.1f",
             meta_exog[0], meta_exog[1], fit_exog.aic)
    fc_exog = fit_exog.forecast(steps=horizon, exog=exog_future.values)
    fc_exog.index = exog_future_index

    # Fit baseline SARIMAX (no exog)
    log.info("fitting SARIMAX baseline (NO exog)...")
    fit_base, meta_base = best_sarimax(train, exog=None)
    log.info("base SARIMAX best: order=%s seasonal=%s aic=%.1f",
             meta_base[0], meta_base[1], fit_base.aic)
    fc_base = fit_base.forecast(steps=horizon)
    fc_base.index = exog_future_index

    # Report exog coefficient estimates
    exog_params = {c: float(fit_exog.params[c]) for c in EXOG_COLS if c in fit_exog.params}
    exog_pvals = {c: float(fit_exog.pvalues[c]) for c in EXOG_COLS if c in fit_exog.pvalues}
    log.info("exog coefficients: %s", exog_params)
    log.info("exog p-values:     %s", exog_pvals)

    # Save forecast table
    df = pd.DataFrame({
        "date": fc_exog.index,
        "actual": [oos_actual.get(d, np.nan) for d in fc_exog.index],
        "sarimax_base": fc_base.values,
        "sarimax_with_exog": fc_exog.values,
    })
    df.to_csv(out_dir / "forecast.csv", index=False)

    # Metrics on months where we have actuals
    common = oos_actual.index.intersection(fc_exog.index)
    out = {"train_end": train_end.strftime("%Y-%m"),
           "forecast_months": int(len(common)),
           "best_order_base": meta_base,
           "best_order_exog": meta_exog,
           "aic_base": float(fit_base.aic),
           "aic_exog": float(fit_exog.aic),
           "exog_coefficients": exog_params,
           "exog_p_values": exog_pvals,
           "metrics": []}
    if len(common) >= 2:
        naive_val = float(train.iloc[-1])
        out["metrics"].append(metrics(oos_actual.loc[common], fc_base.loc[common], "sarimax_base"))
        out["metrics"].append(metrics(oos_actual.loc[common], fc_exog.loc[common], "sarimax_with_exog"))
        out["metrics"].append(metrics(oos_actual.loc[common],
                                      pd.Series(naive_val, index=common), "naive_last_train"))
        for m in out["metrics"]:
            log.info("%-20s rmse=%.0f smape=%.2f%% dir=%.1f%%",
                     m["label"], m["rmse"], m["smape_pct"], m["directional_accuracy_pct"])
    (out_dir / "evaluation_metrics.json").write_text(json.dumps(out, indent=2, default=str))

    log.info("done. artifacts in %s", out_dir)


if __name__ == "__main__":
    main()
