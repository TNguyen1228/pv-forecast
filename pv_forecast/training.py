"""Training and forecasting (Section 4.4)."""

import copy
import math

import numpy as np
import torch
from torch import nn

from .data import Samples
from .models import MODELS

BATCH_SIZE = 512
EPOCHS = {"lr": 400, "mlp": 400, "lstm": 600, "trn": 600}
COSINE_MODELS = ("lstm", "trn")  # the others use step decay and no early stopping
EARLY_STOPPING_PATIENCE = 50
WEIGHT_DECAY = 1e-5  # L2 strength is not given in the paper
MAX_GRADIENT_NORM = 1.0  # not in the paper; keeps the 1e-2 peak rate stable


def cosine_rate(epoch: int, epochs: int, peak: float = 1e-2, initial: float = 1e-6,
                minimum: float = 1e-8, warmup: int = 20, hold: int = 10) -> float:
    """Linear warm-up, constant hold, then cosine decay."""
    if epochs < 2 * (warmup + hold):  # short trial runs
        warmup, hold = epochs // 6, epochs // 12
    if epoch < warmup:
        return initial + (peak - initial) * epoch / warmup
    if epoch < warmup + hold:
        return peak
    progress = (epoch - warmup - hold) / max(1, epochs - 1 - warmup - hold)
    return minimum + (peak - minimum) * (1 + math.cos(math.pi * progress)) / 2


class Forecaster:
    """A model together with the input scaling learned from the training set."""

    def __init__(self, name: str, features: list[str], weather_names: list[str]):
        self.name, self.features, self.weather_names = name, features, weather_names
        self.model = MODELS[name](len(features))
        self.low = self.span = None

    def scale(self, x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(((x - self.low) / self.span).astype(np.float32))

    def fit(self, train: Samples, validation: Samples, epochs: int | None = None,
            batch_size: int = BATCH_SIZE, peak_rate: float = 1e-2, step_rate: float = 1e-4,
            seed: int = 0, device: str = "cpu", log=print) -> list[dict]:
        torch.manual_seed(seed)
        self.model = MODELS[self.name](len(self.features)).to(device)
        self.low = train.x.min(axis=(0, 1))
        span = train.x.max(axis=(0, 1)) - self.low
        self.span = np.where(span > 0, span, 1.0).astype(np.float32)
        x, y = self.scale(train.x).to(device), torch.from_numpy(train.y).to(device)
        x_val = self.scale(validation.x).to(device)
        y_val = torch.from_numpy(validation.y).to(device)

        cosine = self.name in COSINE_MODELS
        epochs = epochs or EPOCHS[self.name]
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=step_rate, weight_decay=WEIGHT_DECAY
        )
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=5, threshold=1e-4, threshold_mode="abs", min_lr=1e-8
        )
        loss_function = nn.MSELoss()
        best, best_state, best_epoch, history = math.inf, None, 0, []
        for epoch in range(epochs):
            if cosine:
                optimizer.param_groups[0]["lr"] = cosine_rate(epoch, epochs, peak_rate)
            rate = optimizer.param_groups[0]["lr"]
            self.model.train()
            total = 0.0
            for rows in torch.randperm(len(x), device=device).split(batch_size):
                if len(rows) == 1 and len(x) > 1:
                    continue  # batch normalisation needs at least two samples
                loss = loss_function(self.model(x[rows]), y[rows])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), MAX_GRADIENT_NORM)
                optimizer.step()
                total += loss.item() * len(rows)
            self.model.eval()
            with torch.no_grad():
                validation_loss = loss_function(self._forward(x_val), y_val).item()
            if not cosine:
                plateau.step(validation_loss)
            history.append({"epoch": epoch + 1, "learning_rate": rate,
                            "train_mse": total / len(x), "validation_mse": validation_loss})
            if validation_loss < best:
                best, best_epoch = validation_loss, epoch
                best_state = copy.deepcopy(self.model.state_dict())
            if epoch % 10 == 0 or epoch == epochs - 1:
                log(f"epoch {epoch + 1}/{epochs} train {total / len(x):.5f} "
                    f"validation {validation_loss:.5f}")
            if cosine and epoch - best_epoch >= EARLY_STOPPING_PATIENCE:
                log(f"early stop at epoch {epoch + 1}, best epoch {best_epoch + 1}")
                break
        if best_state is None:
            raise RuntimeError("training diverged: validation loss was never finite")
        self.model.load_state_dict(best_state)
        self.model.cpu().eval()
        return history

    def _forward(self, x: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        return torch.cat([self.model(part) for part in x.split(chunk)])

    def predict_kw(self, samples: Samples) -> np.ndarray:
        """Forecast power in kW, [samples, 24]; negative values are set to zero."""
        self.model.eval()
        with torch.no_grad():
            normalised = self._forward(self.scale(samples.x)).numpy()
        return normalised.clip(min=0) * samples.index["nominal_kwp"].to_numpy()[:, None]

    def save(self, path) -> None:
        torch.save(
            {"name": self.name, "features": self.features, "weather_names": self.weather_names,
             "low": torch.from_numpy(self.low), "span": torch.from_numpy(self.span),
             "state": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path) -> "Forecaster":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        forecaster = cls(saved["name"], saved["features"], saved["weather_names"])
        forecaster.low, forecaster.span = saved["low"].numpy(), saved["span"].numpy()
        forecaster.model.load_state_dict(saved["state"])
        return forecaster
