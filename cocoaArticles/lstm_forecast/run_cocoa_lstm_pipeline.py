"""Cocoa BiLSTM forecast + article-signal residual correction.

Default split (train-end = 2024-12):
  train_A     1992-01 -> 2022-12   fit for 24m validation forecasts
  validation  2023-01 -> 2024-12   24m, feeds ridge residual model
  train_B     1992-01 -> 2024-12   fit for out-of-sample forecast
  forecast    2025-01 -> 2026-09   21m, out-of-sample

Parametrized by --train-end and --out-dir so the same split shape
can be re-run with a different cutoff (e.g. 2023-12).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from awtapm.forecasting.bilstm import BiLSTMForecaster
from awtapm.forecasting.deep_common import DeepModelConfig
from awtapm.forecasting.frequency import infer_frequency_info

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERIES_PATH = PROJECT_ROOT / "data/raw/time_series/fred/cocoa/series.csv"
SCORES_PATH = PROJECT_ROOT / "cocoaArticles/scoring/article_cocoa_direction_value_horizon_scores.jsonl"

RANDOM_STATE = 42

log = logging.getLogger("cocoa_pipeline")


def load_series() -> pd.Series:
    df = pd.read_csv(SERIES_PATH, parse_dates=["observation_date"])
    df = df.rename(columns={"observation_date": "date", "PCOCOUSDM": "value"})
    s = df.set_index("date")["value"].asfreq("MS")
    s = s.dropna()
    log.info("series loaded: %d points, %s -> %s", len(s), s.index[0].date(), s.index[-1].date())
    return s


def build_bilstm(seed: int) -> BiLSTMForecaster:
    cfg = DeepModelConfig(
        hidden_size=96,
        num_layers=2,
        dense_units=32,
        dropout=0.2,
        epochs=80,
        batch_size=32,
        learning_rate=5e-4,
        patience=12,
        validation_fraction=0.15,
        gradient_clip_norm=1.0,
        lags=24,
        weight_decay=1e-4,
    )
    return BiLSTMForecaster(config=cfg, random_state=seed)


def fit_and_forecast(train_series: pd.Series, horizon: int, label: str) -> list[float]:
    log.info("[%s] fitting BiLSTM on %d points (%s -> %s), forecast horizon=%d",
             label, len(train_series), train_series.index[0].date(),
             train_series.index[-1].date(), horizon)
    freq = infer_frequency_info(train_series.index)
    model = build_bilstm(seed=RANDOM_STATE)
    model.fit(train_series, freq)
    preds = model.predict(horizon)
    log.info("[%s] produced %d forecast points", label, len(preds))
    return preds


def load_article_scores() -> pd.DataFrame:
    rows = []
    with SCORES_PATH.open() as f:
        for line in f:
            r = json.loads(line)
            pub = r.get("web_publication_date") or ""
            if not pub:
                continue
            try:
                ts = pd.Timestamp(pub).tz_localize(None).to_period("M").to_timestamp()
            except Exception:
                continue
            rows.append({
                "pub_month": ts,
                "direction": int(r.get("direction_of_influence", 0) or 0),
                "value": int(r.get("value_of_influence", 0) or 0),
                "horizon": int(r.get("horizon_months", 0) or 0),
            })
    df = pd.DataFrame(rows)
    log.info("articles loaded: %d scored rows (publication-month binned)", len(df))
    return df


def build_monthly_features(articles: pd.DataFrame, target_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Horizon-weighted carry: article from month m_pub with horizon h contributes
    on months m_pub+1 ... m_pub+h with linear decay weight (h - lag + 1) / h, where
    lag = target_month - m_pub.
    """
    feats = pd.DataFrame(0.0, index=target_index,
                         columns=["bull_strength", "bear_strength", "signed_strength",
                                  "n_articles_carry", "n_bull_carry", "n_bear_carry"])
    n_pub = articles.groupby("pub_month").size().reindex(target_index, fill_value=0)
    feats["n_articles_pub_month"] = n_pub.astype(float).values

    for row in articles.itertuples(index=False):
        if row.value <= 0 and row.direction == 0:
            continue
        h = max(1, min(row.horizon, 12))
        for lag in range(1, h + 1):
            target = row.pub_month + pd.DateOffset(months=lag)
            if target not in feats.index:
                continue
            w = (h - lag + 1) / h
            strength = row.value * w
            if row.direction > 0:
                feats.at[target, "bull_strength"] += strength
                feats.at[target, "n_bull_carry"] += w
            elif row.direction < 0:
                feats.at[target, "bear_strength"] += strength
                feats.at[target, "n_bear_carry"] += w
            feats.at[target, "n_articles_carry"] += w

    feats["signed_strength"] = feats["bull_strength"] - feats["bear_strength"]
    log.info("monthly features built for %d months, columns=%s",
             len(feats), list(feats.columns))
    return feats


def fit_ridge(val_resid: pd.Series, val_feats: pd.DataFrame) -> tuple[Ridge, StandardScaler, pd.DataFrame]:
    feature_cols = ["bull_strength", "bear_strength", "signed_strength",
                    "n_bull_carry", "n_bear_carry", "n_articles_carry"]
    X = val_feats.loc[val_resid.index, feature_cols].values
    y = val_resid.values
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    ridge = Ridge(alpha=5.0, random_state=RANDOM_STATE).fit(Xs, y)
    coefs = pd.DataFrame({
        "feature": feature_cols,
        "mean": scaler.mean_,
        "scale": scaler.scale_,
        "coef": ridge.coef_,
    })
    coefs.loc[len(coefs)] = {"feature": "intercept", "mean": np.nan, "scale": np.nan, "coef": ridge.intercept_}
    log.info("ridge fit: intercept=%.3f, score_in_sample=%.4f",
             ridge.intercept_, ridge.score(Xs, y))
    return ridge, scaler, coefs


def metrics(actual: pd.Series, pred: pd.Series, label: str) -> dict[str, float]:
    err = pred - actual
    rmse = float(np.sqrt((err ** 2).mean()))
    mae = float(err.abs().mean())
    mape = float((err.abs() / actual.abs()).mean() * 100)
    smape = float((2 * err.abs() / (actual.abs() + pred.abs())).mean() * 100)
    diffs_actual = actual.diff().dropna()
    diffs_pred = pred.diff().dropna()
    direction = (np.sign(diffs_actual) == np.sign(diffs_pred)).mean() * 100 if len(diffs_actual) else float("nan")
    return {"label": label, "rmse": rmse, "mae": mae, "mape_pct": mape,
            "smape_pct": smape, "directional_accuracy_pct": float(direction)}


def plot_paths(actual: pd.Series, bilstm: pd.Series, combined: pd.Series,
               train_tail: pd.Series, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(train_tail.index, train_tail.values, label="train/val actual (tail)",
            color="#666", linewidth=1.5)
    ax.plot(actual.index, actual.values, label="actual 2025-2026",
            color="black", linewidth=2.0)
    ax.plot(bilstm.index, bilstm.values, label="BiLSTM baseline",
            color="#1f77b4", linewidth=1.5, linestyle="--")
    ax.plot(combined.index, combined.values, label="BiLSTM + text (combined)",
            color="#d62728", linewidth=1.5, linestyle="--")
    ax.axvline(FORECAST_START, color="#999", linestyle=":", alpha=0.6)
    ax.set_title("Cocoa (PCOCOUSDM) — forecast vs actual, 2025-01 → 2026-09")
    ax.set_ylabel("USD per metric ton")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-end", default="2024-12",
                   help="Last month BiLSTM fit_B sees (YYYY-MM). Default 2024-12.")
    p.add_argument("--val-months", type=int, default=24,
                   help="Validation window in months (ridge training). Default 24.")
    p.add_argument("--out-dir", default="cocoaArticles/lstm_forecast/artifacts",
                   help="Output directory (relative to project root).")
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

    log.info("splits: train_A=%d, train_B=%d, val=%d, oos=%d",
             len(train_A), len(train_B), len(val_actual), len(oos_actual))

    val_preds_arr = fit_and_forecast(train_A, horizon=args.val_months, label="fit_A_val")
    val_bilstm = pd.Series(val_preds_arr, index=val_actual.index, name="bilstm_pred")

    horizon_B = len(oos_actual) if len(oos_actual) > 0 else 24
    fcst_preds_arr = fit_and_forecast(train_B, horizon=horizon_B, label="fit_B_oos")
    oos_bilstm = pd.Series(fcst_preds_arr,
                           index=pd.date_range(forecast_start, periods=horizon_B, freq="MS"),
                           name="bilstm_pred")

    articles = load_article_scores()
    feats_start = min(pd.Timestamp("2022-01-01"), val_start - pd.DateOffset(months=12))
    feats_index = pd.date_range(feats_start, oos_bilstm.index[-1], freq="MS")
    feats = build_monthly_features(articles, feats_index)
    feats.to_csv(out_dir / "monthly_text_features.csv")

    val_resid = val_actual - val_bilstm
    val_resid.index.name = "date"
    ridge, scaler, coefs = fit_ridge(val_resid, feats)
    coefs.to_csv(out_dir / "ridge_coefficients.csv", index=False)

    feature_cols = ["bull_strength", "bear_strength", "signed_strength",
                    "n_bull_carry", "n_bear_carry", "n_articles_carry"]
    X_oos = scaler.transform(feats.loc[oos_bilstm.index, feature_cols].values)
    text_correction = pd.Series(ridge.predict(X_oos),
                                index=oos_bilstm.index, name="text_correction")
    combined = (oos_bilstm + text_correction).rename("combined_prediction")

    pd.DataFrame({
        "date": val_bilstm.index,
        "actual": val_actual.values,
        "bilstm_prediction": val_bilstm.values,
        "residual": val_resid.values,
    }).to_csv(out_dir / "bilstm_validation_forecasts.csv", index=False)

    fc_name = f"bilstm_forecast_{forecast_start:%Y_%m}_onwards.csv"
    pd.DataFrame({
        "date": oos_bilstm.index,
        "actual": [oos_actual.get(d, np.nan) for d in oos_bilstm.index],
        "bilstm_prediction": oos_bilstm.values,
        "text_correction": text_correction.values,
        "combined_prediction": combined.values,
    }).to_csv(out_dir / fc_name, index=False)

    common = oos_actual.index.intersection(oos_bilstm.index)
    if len(common) >= 2:
        m_baseline = metrics(oos_actual.loc[common], oos_bilstm.loc[common], "bilstm_baseline")
        m_combined = metrics(oos_actual.loc[common], combined.loc[common], "bilstm_plus_text")
        m_naive = metrics(oos_actual.loc[common],
                          pd.Series(train_B.iloc[-1], index=common), "naive_last_train")
        out = {"n_months_evaluated": int(len(common)),
               "coverage_start": str(common[0].date()),
               "coverage_end": str(common[-1].date()),
               "metrics": [m_baseline, m_combined, m_naive]}
        (out_dir / "evaluation_metrics.json").write_text(json.dumps(out, indent=2))
        log.info("metrics BiLSTM: rmse=%.1f smape=%.2f%% direction=%.1f%%",
                 m_baseline["rmse"], m_baseline["smape_pct"], m_baseline["directional_accuracy_pct"])
        log.info("metrics +TEXT:  rmse=%.1f smape=%.2f%% direction=%.1f%%",
                 m_combined["rmse"], m_combined["smape_pct"], m_combined["directional_accuracy_pct"])
        log.info("metrics NAIVE:  rmse=%.1f smape=%.2f%% direction=%.1f%%",
                 m_naive["rmse"], m_naive["smape_pct"], m_naive["directional_accuracy_pct"])
    else:
        log.warning("not enough actuals in forecast window (%d months) to compute metrics", len(common))

    log.info("done. artifacts in %s", out_dir)


if __name__ == "__main__":
    main()
