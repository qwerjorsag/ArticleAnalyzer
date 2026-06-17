from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

from awtapm.forecasting.base import BaseForecaster, ForecastingError
from awtapm.forecasting.frequency import FrequencyInfo
from awtapm.forecasting.ml import _build_lag_matrix, _resolve_lags


@dataclass(frozen=True, slots=True)
class DeepModelConfig:
    hidden_size: int = 64
    num_layers: int = 2
    dense_units: int = 32
    dropout: float = 0.15
    epochs: int = 60
    batch_size: int = 32
    learning_rate: float = 5e-4
    patience: int = 10
    validation_fraction: float = 0.2
    gradient_clip_norm: float = 1.0
    lags: int | None = None
    weight_decay: float = 1e-4
    early_stopping_min_delta: float = 1e-4
    tuning_patience: int = 4
    tuning_min_improvement: float = 1e-3

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dense_units": self.dense_units,
            "dropout": self.dropout,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "patience": self.patience,
            "validation_fraction": self.validation_fraction,
            "gradient_clip_norm": self.gradient_clip_norm,
            "lags": self.lags,
            "weight_decay": self.weight_decay,
            "early_stopping_min_delta": self.early_stopping_min_delta,
            "tuning_patience": self.tuning_patience,
            "tuning_min_improvement": self.tuning_min_improvement,
        }


class TorchSequenceForecasterBase(BaseForecaster):
    def __init__(
        self,
        name: str,
        bidirectional: bool,
        random_state: int = 42,
        config: DeepModelConfig | None = None,
    ) -> None:
        self.name = name
        self.bidirectional = bidirectional
        self.random_state = random_state
        self.config = config or DeepModelConfig()

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "TorchSequenceForecasterBase":
        try:
            import torch
            from torch import nn
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError as exc:
            raise ForecastingError(
                "PyTorch is not installed. Install torch with CUDA support, for example: "
                "`pip install torch --index-url https://download.pytorch.org/whl/cu128`."
            ) from exc

        self._torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _configure_torch_runtime(torch, self.device)
        _seed_torch(torch, self.random_state)

        self.resolved_lags = _resolve_lags(series, frequency, self.config.lags)
        values = series.to_numpy(dtype=np.float32)
        x_train, y_train = _build_lag_matrix(values, self.resolved_lags)
        if len(x_train) < 8:
            raise ForecastingError("Not enough lagged rows for deep forecasting.")

        self.scale_mean = float(values.mean())
        self.scale_std = float(values.std()) or 1.0
        x_train_scaled = _scale_values(x_train, self.scale_mean, self.scale_std)
        y_train_scaled = _scale_values(y_train, self.scale_mean, self.scale_std)

        train_x, train_y, val_x, val_y = _split_train_validation(
            torch,
            x_train_scaled,
            y_train_scaled,
            self.config.validation_fraction,
        )
        val_x = val_x.to(dtype=torch.float32, device=self.device).unsqueeze(-1)
        val_y = val_y.to(dtype=torch.float32, device=self.device)

        class _SequenceRegressor(nn.Module):
            def __init__(
                self,
                input_size: int,
                hidden_size: int,
                dense_units: int,
                num_layers: int,
                dropout: float,
                bidirectional: bool,
            ) -> None:
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    bidirectional=bidirectional,
                    dropout=dropout if num_layers > 1 else 0.0,
                )
                output_width = hidden_size * (2 if bidirectional else 1)
                self.norm = nn.LayerNorm(output_width)
                self.head = nn.Sequential(
                    nn.Linear(output_width, dense_units),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(dense_units, 1),
                )

            def forward(self, x):  # type: ignore[override]
                output, _ = self.lstm(x)
                last_state = self.norm(output[:, -1, :])
                return self.head(last_state).squeeze(-1)

        self.model = _SequenceRegressor(
            input_size=1,
            hidden_size=self.config.hidden_size,
            dense_units=self.config.dense_units,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout,
            bidirectional=self.bidirectional,
        ).to(self.device)
        criterion = nn.HuberLoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=max(1, self.config.patience // 2),
        )

        dataset = TensorDataset(train_x, train_y)
        batch_size = min(self.config.batch_size, len(dataset))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

        best_state: dict[str, object] | None = None
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        epoch_count = 0
        early_stopped = False

        for _ in range(self.config.epochs):
            epoch_count += 1
            self.model.train()
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(dtype=torch.float32, device=self.device).unsqueeze(-1)
                batch_y = batch_y.to(dtype=torch.float32, device=self.device)
                optimizer.zero_grad(set_to_none=True)
                prediction = self.model(batch_x)
                loss = criterion(prediction, batch_y)
                loss.backward()
                if self.config.gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_norm)
                optimizer.step()

            self.model.eval()
            with torch.no_grad():
                validation_prediction = self.model(val_x)
                validation_loss = criterion(validation_prediction, val_y)
                validation_value = float(validation_loss.item())
            scheduler.step(validation_value)

            if validation_value < (best_val_loss - self.config.early_stopping_min_delta):
                best_val_loss = validation_value
                best_state = copy.deepcopy(self.model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.config.patience:
                    early_stopped = True
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        self.history = values.astype(float).tolist()
        self.best_validation_loss = best_val_loss
        self.epochs_trained = epoch_count
        self.early_stopped = early_stopped
        self.stop_reason = "no_validation_improvement" if early_stopped else "completed_max_epochs"
        return self

    def predict(self, horizon: int) -> list[float]:
        if horizon < 1:
            return []
        history = self.history[:]
        forecasts: list[float] = []
        torch = self._torch

        self.model.eval()
        with torch.inference_mode():
            for _ in range(horizon):
                window = np.asarray(history[-self.resolved_lags:], dtype=np.float32).reshape(1, self.resolved_lags, 1)
                window = _scale_values(window, self.scale_mean, self.scale_std)
                x_window = torch.from_numpy(window).to(self.device)
                scaled_prediction = float(self.model(x_window).detach().cpu().item())
                next_value = scaled_prediction * self.scale_std + self.scale_mean
                history.append(next_value)
                forecasts.append(next_value)
        return forecasts


def _configure_torch_runtime(torch, device) -> None:
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def _seed_torch(torch, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _scale_values(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    scaled = (values - mean) / std
    return np.asarray(scaled, dtype=np.float32)


def _split_train_validation(torch, x_train: np.ndarray, y_train: np.ndarray, validation_fraction: float):
    if not 0.0 < validation_fraction < 1.0:
        raise ForecastingError("validation_fraction must be between 0 and 1.")

    total = len(x_train)
    validation_size = max(1, int(round(total * validation_fraction)))
    validation_size = min(validation_size, total - 1)
    train_size = total - validation_size
    if train_size < 4:
        validation_size = max(1, total - 4)
        train_size = total - validation_size
    if train_size < 1 or validation_size < 1:
        raise ForecastingError("Not enough samples to build a train/validation split for the deep model.")

    train_x = torch.from_numpy(x_train[:train_size]).to(dtype=torch.float32)
    train_y = torch.from_numpy(y_train[:train_size]).to(dtype=torch.float32)
    val_x = torch.from_numpy(x_train[train_size:]).to(dtype=torch.float32)
    val_y = torch.from_numpy(y_train[train_size:]).to(dtype=torch.float32)
    return train_x, train_y, val_x, val_y
