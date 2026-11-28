"""Cocoa ARIMA + SARIMA baselines + article-signal residual correction.

Reuses helpers (load_series, load_article_scores, build_monthly_features,
fit_ridge, metrics) from the LSTM pipeline module.

Default cutoff = 2024-12 (same splits as the LSTM pipeline run that we
compare against).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "cocoaArticles/lstm_forecast"))
from run_cocoa_lstm_pipeline import (  # noqa: E402
    load_series,
    load_article_scores,
    build_monthly_features,
    fit_ridge,
    metrics,
)

from awtapm.forecasting.classical import BestArimaForecaster, BestSarimaForecaster  # noqa: E402
from awtapm.forecasting.frequency import infer_frequency_info  # noqa: E402

log = logging.getLogger("cocoa_arima")


def fit_classical(model_cls, train_series: pd.Series, horizon: int, label: str) -> list[float]:
    log.info("[%s] fitting %s on %d points, horizon=%d",
             label, model_cls.__name__, len(train_series), horizon)
    freq = infer_frequency_info(train_series.index)
    model = model_cls().fit(train_series, freq)
    preds = model.predict(horizon)
    log.info("[%s] produced %d forecast points", label, len(preds))
    return preds


def run_one_model(model_cls, train_A, train_B, val_actual, oos_actual,
                  feats, out_dir: Path, tag: str) -> dict:
    val_preds = fit_classical(model_cls, train_A, horizon=len(val_actual),
                              label=f"fit_A_val_{tag}")
    val_pred = pd.Series(val_preds, index=val_actual.index, name=f"{tag}_pred")

    horizon_B = len(oos_actual) if len(oos_actual) > 0 else 24
    oos_preds = fit_classical(model_cls, train_B, horizon=horizon_B,
                              label=f"fit_B_oos_{tag}")
    forecast_start = val_actual.index[-1] + pd.DateOffset(months=1)
    oos_pred = pd.Series(oos_preds,
                         index=pd.date_range(forecast_start, periods=horizon_B, freq="MS"),
                         name=f"{tag}_pred")

    # ridge on validation residuals
    val_resid = val_actual - val_pred
    ridge, scaler, coefs = fit_ridge(val_resid, feats)
    coefs.to_csv(out_dir / f"ridge_coefficients_{tag}.csv", index=False)

    feat_cols = ["bull_strength", "bear_strength", "signed_strength",
                 "n_bull_carry", "n_bear_carry", "n_articles_carry"]
    X_oos = scaler.transform(feats.loc[oos_pred.index, feat_cols].values)
    text_correction = pd.Series(ridge.predict(X_oos),
                                index=oos_pred.index,
                                name=f"{tag}_text_correction")
    combined = (oos_pred + text_correction).rename(f"{tag}_combined")

    pd.DataFrame({
        "date": oos_pred.index,
        "actual": [oos_actual.get(d, np.nan) for d in oos_pred.index],
        f"{tag}_prediction": oos_pred.values,
        f"{tag}_text_correction": text_correction.values,
        f"{tag}_combined": combined.values,
    }).to_csv(out_dir / f"forecast_{tag}.csv", index=False)

    pd.DataFrame({
        "date": val_pred.index,
        "actual": val_actual.values,
        f"{tag}_prediction": val_pred.values,
        "residual": val_resid.values,
    }).to_csv(out_dir / f"validation_{tag}.csv", index=False)

    common = oos_actual.index.intersection(oos_pred.index)
    naive_series = pd.Series(train_B.iloc[-1], index=common)
    m_base = metrics(oos_actual.loc[common], oos_pred.loc[common], tag)
    m_comb = metrics(oos_actual.loc[common], combined.loc[common], f"{tag}+text")
    m_naive = metrics(oos_actual.loc[common], naive_series, "naive_last_train")

    log.info("[%s]  base rmse=%.0f smape=%.2f%% dir=%.1f%%",
             tag, m_base["rmse"], m_base["smape_pct"], m_base["directional_accuracy_pct"])
    log.info("[%s] +text rmse=%.0f smape=%.2f%% dir=%.1f%%  (ridge R²=%.3f)",
             tag, m_comb["rmse"], m_comb["smape_pct"], m_comb["directional_accuracy_pct"],
             float(coefs.loc[coefs["feature"] == "intercept", "coef"].iloc[0] * 0 + 0 + ridge.score(scaler.transform(feats.loc[val_pred.index, feat_cols].values), val_resid.values)))

    return {"base": m_base, "combined": m_comb, "naive": m_naive,
            "oos_pred": oos_pred, "combined_series": combined}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-end", default="2024-12")
    p.add_argument("--val-months", type=int, default=24)
    p.add_argument("--out-dir", default="cocoaArticles/arima_sarima/artifacts")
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
    root_log = logging.getLogger()
    root_log.setLevel(logging.INFO)
    for h in list(root_log.handlers):
        root_log.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w"); fh.setFormatter(fmt); root_log.addHandler(fh)
    sh = logging.StreamHandler(); sh.setFormatter(fmt); root_log.addHandler(sh)

    log.info("config: train_end=%s val_months=%d out_dir=%s",
             val_end.strftime("%Y-%m"), args.val_months, out_dir)

    series = load_series()
    train_A = series.loc[:train_a_end]
    train_B = series.loc[:val_end]
    val_actual = series.loc[val_start:val_end]
    oos_actual = series.loc[forecast_start:]
    log.info("splits: train_A=%d train_B=%d val=%d oos=%d",
             len(train_A), len(train_B), len(val_actual), len(oos_actual))

    articles = load_article_scores()
    feats_start = min(pd.Timestamp("2022-01-01"), val_start - pd.DateOffset(months=12))
    end = (oos_actual.index[-1] if len(oos_actual) > 0
           else (val_end + pd.DateOffset(months=24)))
    feats_index = pd.date_range(feats_start, end, freq="MS")
    feats = build_monthly_features(articles, feats_index)
    feats.to_csv(out_dir / "monthly_text_features.csv")

    arima_out = run_one_model(BestArimaForecaster, train_A, train_B,
                              val_actual, oos_actual, feats, out_dir, "arima")
    sarima_out = run_one_model(BestSarimaForecaster, train_A, train_B,
                               val_actual, oos_actual, feats, out_dir, "sarima")

    summary = {
        "train_end": val_end.strftime("%Y-%m"),
        "val_months": args.val_months,
        "forecast_months": len(oos_actual),
        "arima": {"base": arima_out["base"], "combined": arima_out["combined"], "naive": arima_out["naive"]},
        "sarima": {"base": sarima_out["base"], "combined": sarima_out["combined"], "naive": sarima_out["naive"]},
    }
    (out_dir / "evaluation_metrics.json").write_text(json.dumps(summary, indent=2))
    log.info("done. artifacts in %s", out_dir)


if __name__ == "__main__":
    main()
