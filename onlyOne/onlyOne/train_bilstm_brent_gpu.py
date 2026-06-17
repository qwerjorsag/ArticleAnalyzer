from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from awtapm.data.loader import load_fred_csv
from awtapm.forecasting.benchmark import build_series_split
from awtapm.forecasting.frequency import build_future_index, default_rolling_step, one_year_horizon
from awtapm.forecasting.metrics import compute_metrics


@dataclass(frozen=True, slots=True)
class SweepConfig:
    window: int
    hidden_size: int
    num_layers: int
    dense_units: int
    dropout: float
    batch_size: int
    learning_rate: float
    epochs: int
    patience: int
    validation_fraction: float
    gradient_clip_norm: float
    weight_decay: float


@dataclass(frozen=True, slots=True)
class TrialResult:
    trial_number: int
    periodic_year_smape: float
    periodic_year_rmse: float
    periodic_year_mase: float
    validation_score: float
    periodic_fit_seconds: float
    device: str
    epochs_trained: int
    early_stopped: bool
    config: dict[str, float | int]


@dataclass(frozen=True, slots=True)
class FinalEvaluation:
    mode: str
    metrics: dict[str, float]
    fit_seconds: float
    predict_seconds: float
    predictions: list[float]
    actual: list[float]
    forecast_index: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU BiLSTM sweep for Brent crude time series.")
    parser.add_argument(
        "--input-path",
        default=str(PROJECT_ROOT / "onlyOne" / "onlyOne" / "raw_data" / "fred" / "brent_crude" / "series.csv"),
        help="Path to Brent FRED CSV. Default: onlyOne/onlyOne/raw_data/fred/brent_crude/series.csv",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "onlyOne" / "onlyOne" / "bilstm_gpu"),
        help="Output directory for sweep and evaluation artifacts.",
    )
    parser.add_argument("--horizon", type=int, default=24, help="Test horizon. Default: 24")
    parser.add_argument("--validation-horizon", type=int, default=24, help="Validation horizon. Default: 24")
    parser.add_argument("--rolling-step", type=int, default=1, help="Periodic-year refill step. Default: 1")
    parser.add_argument("--max-configs", type=int, default=24, help="Maximum sweep configurations. Default: 24")
    parser.add_argument("--seed", type=int, default=42, help="Random seed. Default: 42")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow fallback to CPU if CUDA is unavailable.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch = _import_torch()
    device = _resolve_device(torch=torch, allow_cpu=args.allow_cpu)
    print(f"[setup] device={device}")

    record = load_fred_csv(Path(args.input_path))
    resolved_horizon = args.horizon or (one_year_horizon(record.frequency) * 2)
    resolved_validation_horizon = args.validation_horizon or (one_year_horizon(record.frequency) * 2)
    resolved_rolling_step = args.rolling_step or default_rolling_step(record.frequency)
    split = build_series_split(
        series=record.series,
        frequency=record.frequency,
        test_horizon=resolved_horizon,
        validation_horizon=resolved_validation_horizon,
    )
    print(
        "[data] "
        f"series={record.series_id} train={len(split.train)} validation={len(split.validation)} "
        f"test={len(split.test)} frequency={record.frequency.label}"
    )

    configs = build_default_sweep_configs(max_configs=args.max_configs)
    print(f"[sweep] trial_count={len(configs)}")

    trial_results: list[TrialResult] = []
    best_trial: TrialResult | None = None

    for trial_number, config in enumerate(configs, start=1):
        print(
            "[trial] "
            f"{trial_number}/{len(configs)} "
            f"window={config.window} hidden={config.hidden_size} layers={config.num_layers} "
            f"dense={config.dense_units} batch={config.batch_size} dropout={config.dropout} "
            f"lr={config.learning_rate} epochs={config.epochs}"
        )
        result = run_validation_trial(
            torch=torch,
            device=device,
            config=config,
            train_series=split.train,
            validation_series=split.validation,
            rolling_step=resolved_rolling_step,
            seed=args.seed + trial_number,
        )
        trial_results.append(result)
        print(
            "[trial-result] "
            f"{trial_number}/{len(configs)} "
            f"periodic_smape={result.periodic_year_smape:.4f} "
            f"score={result.validation_score:.4f} "
            f"epochs={result.epochs_trained} early_stopped={result.early_stopped}"
        )
        if best_trial is None or result.validation_score < best_trial.validation_score:
            best_trial = result
            print(f"[best] trial={trial_number} score={result.validation_score:.4f}")

    if best_trial is None:
        raise SystemExit("No BiLSTM trial completed successfully.")

    print("[final] retraining best config on train+validation and evaluating on test")
    full_train = pd.concat([split.train, split.validation])
    best_config = SweepConfig(**best_trial.config)
    periodic_eval = evaluate_periodic_year(
        torch=torch,
        device=device,
        config=best_config,
        train_series=full_train,
        holdout_series=split.test,
        rolling_step=resolved_rolling_step,
        seed=args.seed + 1000,
    )
    future_periodic = forecast_future_periodic_year(
        torch=torch,
        device=device,
        config=best_config,
        train_series=record.series,
        horizon=resolved_horizon,
        rolling_step=resolved_rolling_step,
        seed=args.seed + 2000,
        frequency=record.frequency,
    )

    save_outputs(
        output_dir=output_dir,
        record=record,
        split=split,
        trial_results=trial_results,
        best_trial=best_trial,
        periodic_eval=periodic_eval,
        future_periodic=future_periodic,
        device=str(device),
        horizon=resolved_horizon,
        validation_horizon=resolved_validation_horizon,
        rolling_step=resolved_rolling_step,
    )
    print(f"[done] outputs={output_dir.resolve()}")


def build_default_sweep_configs(max_configs: int) -> list[SweepConfig]:
    if max_configs < 1:
        raise ValueError("max_configs must be at least 1.")

    windows = [12, 24, 36]
    hidden_sizes = [32, 64]
    num_layers_values = [1, 2]
    dense_units_values = [16, 32]
    dropout_values = [0.10, 0.20]
    batch_sizes = [16, 32]
    learning_rates = [5e-4, 1e-3]
    epochs_values = [80]

    configs: list[SweepConfig] = []
    for window, hidden_size, num_layers, dense_units, dropout, batch_size, learning_rate, epochs in itertools.product(
        windows,
        hidden_sizes,
        num_layers_values,
        dense_units_values,
        dropout_values,
        batch_sizes,
        learning_rates,
        epochs_values,
    ):
        configs.append(
            SweepConfig(
                window=window,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dense_units=dense_units,
                dropout=dropout,
                batch_size=batch_size,
                learning_rate=learning_rate,
                epochs=epochs,
                patience=12,
                validation_fraction=0.20,
                gradient_clip_norm=1.0,
                weight_decay=1e-4,
            )
        )
        if len(configs) >= max_configs:
            break
    return configs


def run_validation_trial(
    *,
    torch,
    device,
    config: SweepConfig,
    train_series: pd.Series,
    validation_series: pd.Series,
    rolling_step: int,
    seed: int,
) -> TrialResult:
    periodic_eval = evaluate_periodic_year(
        torch=torch,
        device=device,
        config=config,
        train_series=train_series,
        holdout_series=validation_series,
        rolling_step=rolling_step,
        seed=seed,
    )
    validation_score = float(periodic_eval.metrics["smape"])
    return TrialResult(
        trial_number=0,
        periodic_year_smape=float(periodic_eval.metrics["smape"]),
        periodic_year_rmse=float(periodic_eval.metrics["rmse"]),
        periodic_year_mase=float(periodic_eval.metrics["mase"]),
        validation_score=float(validation_score),
        periodic_fit_seconds=float(periodic_eval.fit_seconds),
        device=str(device),
        epochs_trained=int(periodic_eval.metrics["_epochs_trained"]),
        early_stopped=bool(periodic_eval.metrics["_early_stopped"]),
        config=asdict(config),
    )


def evaluate_periodic_year(
    *,
    torch,
    device,
    config: SweepConfig,
    train_series: pd.Series,
    holdout_series: pd.Series,
    rolling_step: int,
    seed: int,
) -> FinalEvaluation:
    history = train_series.copy()
    predictions: list[float] = []
    fit_seconds = 0.0
    predict_seconds = 0.0
    last_model: dict[str, object] | None = None

    for block_start in range(0, len(holdout_series), rolling_step):
        block = holdout_series.iloc[block_start: block_start + rolling_step]
        fit_started = time.perf_counter()
        model = train_model(
            torch=torch,
            device=device,
            train_series=history,
            config=config,
            seed=seed + block_start,
        )
        last_model = model
        fit_seconds += time.perf_counter() - fit_started

        predict_started = time.perf_counter()
        block_predictions = recursive_predict(
            torch=torch,
            device=device,
            model=model,
            history=history.to_numpy(dtype=float),
            horizon=len(block),
        )
        predict_seconds += time.perf_counter() - predict_started
        predictions.extend(float(value) for value in block_predictions)
        history = pd.concat([history, block])

    actual = holdout_series.to_numpy(dtype=float)
    previous_values = np.concatenate(([float(train_series.iloc[-1])], actual[:-1]))
    if last_model is None:
        raise ValueError("Periodic evaluation did not train any model.")
    metrics = compute_metrics(
        actual=actual,
        predicted=np.asarray(predictions, dtype=float),
        train_values=train_series.to_numpy(dtype=float),
        previous_values=previous_values,
    )
    metrics["_epochs_trained"] = float(last_model["epochs_trained"])
    metrics["_early_stopped"] = 1.0 if last_model["early_stopped"] else 0.0
    return FinalEvaluation(
        mode="periodic_year",
        metrics=metrics,
        fit_seconds=fit_seconds,
        predict_seconds=predict_seconds,
        predictions=predictions,
        actual=holdout_series.to_list(),
        forecast_index=[value.isoformat() for value in holdout_series.index.to_pydatetime()],
    )


def forecast_future_periodic_year(
    *,
    torch,
    device,
    config: SweepConfig,
    train_series: pd.Series,
    horizon: int,
    rolling_step: int,
    seed: int,
    frequency,
) -> dict[str, object]:
    history = train_series.copy()
    predictions: list[float] = []
    forecast_index: list[str] = []
    while len(predictions) < horizon:
        step = min(rolling_step, horizon - len(predictions))
        model = train_model(torch=torch, device=device, train_series=history, config=config, seed=seed + len(predictions))
        block = recursive_predict(torch=torch, device=device, model=model, history=history.to_numpy(dtype=float), horizon=step)
        block_index = build_future_index(history.index, step, frequency)
        block_series = pd.Series(block, index=block_index, name=history.name)
        history = pd.concat([history, block_series])
        predictions.extend(float(value) for value in block)
        forecast_index.extend(value.isoformat() for value in block_index.to_pydatetime())
    return {
        "mode": "periodic_year_future",
        "predictions": predictions,
        "forecast_index": forecast_index,
    }


def train_model(*, torch, device, train_series: pd.Series, config: SweepConfig, seed: int) -> dict[str, object]:
    _seed_everything(torch=torch, seed=seed)
    values = train_series.to_numpy(dtype=np.float32)
    x_train, y_train = build_lag_matrix(values=values, window=config.window)
    if len(x_train) < 16:
        raise ValueError(f"Not enough lagged samples for window={config.window}.")

    mean = float(values.mean())
    std = float(values.std()) or 1.0
    x_scaled = ((x_train - mean) / std).astype(np.float32)
    y_scaled = ((y_train - mean) / std).astype(np.float32)
    train_x, train_y, val_x, val_y = split_train_validation(
        x_scaled=x_scaled,
        y_scaled=y_scaled,
        validation_fraction=config.validation_fraction,
    )

    class SequenceRegressor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = torch.nn.LSTM(
                input_size=1,
                hidden_size=config.hidden_size,
                num_layers=config.num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=config.dropout if config.num_layers > 1 else 0.0,
            )
            output_width = config.hidden_size * 2
            self.norm = torch.nn.LayerNorm(output_width)
            self.head = torch.nn.Sequential(
                torch.nn.Linear(output_width, config.dense_units),
                torch.nn.GELU(),
                torch.nn.Dropout(config.dropout),
                torch.nn.Linear(config.dense_units, 1),
            )

        def forward(self, x):  # type: ignore[override]
            output, _ = self.lstm(x)
            last_state = self.norm(output[:, -1, :])
            return self.head(last_state).squeeze(-1)

    model = SequenceRegressor().to(device)
    criterion = torch.nn.HuberLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(1, config.patience // 2),
    )

    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(train_x).to(dtype=torch.float32),
        torch.from_numpy(train_y).to(dtype=torch.float32),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=min(config.batch_size, len(dataset)),
        shuffle=True,
        drop_last=False,
    )
    val_x_tensor = torch.from_numpy(val_x).to(dtype=torch.float32, device=device).unsqueeze(-1)
    val_y_tensor = torch.from_numpy(val_y).to(dtype=torch.float32, device=device)

    best_state = None
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    epochs_trained = 0
    early_stopped = False

    for epoch in range(1, config.epochs + 1):
        epochs_trained = epoch
        model.train()
        total_train_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device=device).unsqueeze(-1)
            batch_y = batch_y.to(device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x)
            loss = criterion(prediction, batch_y)
            loss.backward()
            if config.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            total_train_loss += float(loss.item()) * len(batch_x)

        model.eval()
        with torch.no_grad():
            validation_prediction = model(val_x_tensor)
            validation_loss = float(criterion(validation_prediction, val_y_tensor).item())
        scheduler.step(validation_loss)

        average_train_loss = total_train_loss / len(dataset)
        print(
            "[epoch] "
            f"{epoch}/{config.epochs} "
            f"window={config.window} hidden={config.hidden_size} "
            f"train_loss={average_train_loss:.6f} val_loss={validation_loss:.6f}"
        )

        if validation_loss < (best_val_loss - 1e-4):
            best_val_loss = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                early_stopped = True
                break

    if best_state is None:
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "mean": mean,
        "std": std,
        "window": config.window,
        "epochs_trained": epochs_trained,
        "early_stopped": early_stopped,
        "device": str(device),
    }


def recursive_predict(*, torch, device, model: dict[str, object], history: np.ndarray, horizon: int) -> list[float]:
    network = model["model"]
    mean = float(model["mean"])
    std = float(model["std"])
    window = int(model["window"])

    history_values = history.astype(np.float32).tolist()
    forecasts: list[float] = []
    with torch.inference_mode():
        for _ in range(horizon):
            window_values = np.asarray(history_values[-window:], dtype=np.float32).reshape(1, window, 1)
            window_scaled = ((window_values - mean) / std).astype(np.float32)
            input_tensor = torch.from_numpy(window_scaled).to(device=device)
            scaled_prediction = float(network(input_tensor).detach().cpu().item())
            next_value = scaled_prediction * std + mean
            history_values.append(next_value)
            forecasts.append(next_value)
    return forecasts


def build_lag_matrix(*, values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    if len(values) <= window:
        raise ValueError(f"Series length {len(values)} is too short for window={window}.")
    x_rows = []
    y_rows = []
    for index in range(window, len(values)):
        x_rows.append(values[index - window:index])
        y_rows.append(values[index])
    return np.asarray(x_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.float32)


def split_train_validation(*, x_scaled: np.ndarray, y_scaled: np.ndarray, validation_fraction: float):
    total = len(x_scaled)
    validation_size = max(1, int(round(total * validation_fraction)))
    validation_size = min(validation_size, total - 4)
    train_size = total - validation_size
    if train_size < 4:
        raise ValueError("Training split is too small for BiLSTM validation.")
    return (
        x_scaled[:train_size],
        y_scaled[:train_size],
        x_scaled[train_size:],
        y_scaled[train_size:],
    )


def save_outputs(
    *,
    output_dir: Path,
    record,
    split,
    trial_results: list[TrialResult],
    best_trial: TrialResult,
    periodic_eval: FinalEvaluation,
    future_periodic: dict[str, object],
    device: str,
    horizon: int,
    validation_horizon: int,
    rolling_step: int,
) -> None:
    for stale_name in (
        "test_whole_year_predictions.csv",
        "future_whole_year_predictions.csv",
        "test_whole_year_plot.png",
    ):
        stale_path = output_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    trials_payload = []
    for index, trial in enumerate(trial_results, start=1):
        trial_payload = asdict(trial)
        trial_payload["trial_number"] = index
        trials_payload.append(trial_payload)

    summary_payload = {
        "series_id": record.series_id,
        "series_title": record.title,
        "series_slug": record.slug,
        "source_path": str(record.source_path),
        "device": device,
        "horizon": horizon,
        "validation_horizon": validation_horizon,
        "rolling_step": rolling_step,
        "train_size": len(split.train),
        "validation_size": len(split.validation),
        "test_size": len(split.test),
        "best_trial": trials_payload[min(range(len(trials_payload)), key=lambda idx: trials_payload[idx]["validation_score"])],
        "test_periodic_year": {
            "metrics": periodic_eval.metrics,
            "fit_seconds": periodic_eval.fit_seconds,
            "predict_seconds": periodic_eval.predict_seconds,
        },
        "future_periodic_year": future_periodic,
    }

    (output_dir / "sweep_results.json").write_text(json.dumps(trials_payload, indent=2), encoding="utf-8")
    pd.DataFrame(trials_payload).to_csv(output_dir / "sweep_results.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    save_prediction_frame(periodic_eval, output_dir / "test_periodic_year_predictions.csv")
    pd.DataFrame(
        {
            "timestamp": future_periodic["forecast_index"],
            "forecast": future_periodic["predictions"],
        }
    ).to_csv(output_dir / "future_periodic_year_predictions.csv", index=False)
    save_prediction_plot(periodic_eval, output_dir / "test_periodic_year_plot.png", "BiLSTM Brent - Periodic Year Test")
    save_full_history_plot(
        full_series=record.series,
        split=split,
        evaluation=periodic_eval,
        future_forecast=future_periodic,
        output_path=output_dir / "full_history_periodic_year_plot.png",
        title="BiLSTM Brent - Full History With Periodic Predictions",
    )


def save_prediction_frame(evaluation: FinalEvaluation, output_path: Path) -> None:
    pd.DataFrame(
        {
            "timestamp": evaluation.forecast_index,
            "actual": evaluation.actual,
            "prediction": evaluation.predictions,
        }
    ).to_csv(output_path, index=False)


def save_prediction_plot(evaluation: FinalEvaluation, output_path: Path, title: str) -> None:
    timestamps = pd.to_datetime(evaluation.forecast_index)
    plt.figure(figsize=(12, 6))
    plt.plot(timestamps, evaluation.actual, label="Actual", linewidth=2)
    plt.plot(timestamps, evaluation.predictions, label="Prediction", linewidth=2)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_full_history_plot(
    *,
    full_series: pd.Series,
    split,
    evaluation: FinalEvaluation,
    future_forecast: dict[str, object],
    output_path: Path,
    title: str,
) -> None:
    actual_index = pd.to_datetime(full_series.index)
    test_index = pd.to_datetime(evaluation.forecast_index)
    future_index = pd.to_datetime(future_forecast["forecast_index"])

    plt.figure(figsize=(16, 7))
    plt.plot(actual_index, full_series.to_numpy(dtype=float), label="Actual series", linewidth=1.8, color="#2f3b52")
    plt.plot(test_index, evaluation.predictions, label="Test prediction", linewidth=2.2, color="#d95f02")
    plt.plot(
        future_index,
        future_forecast["predictions"],
        label="Future forecast",
        linewidth=2.0,
        linestyle="--",
        color="#1b9e77",
    )

    validation_start = pd.to_datetime(split.validation.index[0])
    validation_end = pd.to_datetime(split.validation.index[-1])
    test_start = pd.to_datetime(split.test.index[0])
    test_end = pd.to_datetime(split.test.index[-1])
    plt.axvspan(validation_start, validation_end, color="#7570b3", alpha=0.10, label="Validation window")
    plt.axvspan(test_start, test_end, color="#e7298a", alpha=0.10, label="Test window")
    plt.axvline(test_start, color="#e7298a", linestyle=":", linewidth=1.3)

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is not installed. Install torch with CUDA support, for example "
            "`pip install torch --index-url https://download.pytorch.org/whl/cu128`."
        ) from exc
    return torch


def _resolve_device(*, torch, allow_cpu: bool):
    if torch.cuda.is_available():
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise SystemExit("CUDA GPU is not available. Re-run with --allow-cpu only if you explicitly want CPU training.")


def _seed_everything(*, torch, seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
