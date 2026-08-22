"""Phase 4C - LSTM / GRU sequence models.

## Architecture

One recurrent encoder over a 168-hour lookback feeds four horizon heads. The
heads share a trunk but each also receives the calendar covariates of *its own*
target hour, which are known arbitrarily far ahead and would otherwise be
unavailable to a model whose only input is past load.

The multi-head design is what keeps the deep branch comparable to the ML branch
under the constant-lead-time protocol in `cv.py`. For a window ending at
``i-1``, head ``h`` predicts ``y[i+h-1]``: the encoder sees data up to exactly
``target - h``, matching the information set a direct LightGBM model gets at the
same lead time. A single-output model would have had to be refit four times to
achieve the same thing.

The trade the design does make is capacity: one encoder must serve leads from
one hour to one month. That is a real handicap at short leads relative to four
separate networks, and it is worth naming when reading the results rather than
discovering later.

## Why normalisation is per-window, not global

The obvious approach - standardise by the training mean and standard deviation -
fails on this series, and fails quietly. Demand grows 7-10% a year, so the tail
of any training window sits well above the mean of the window as a whole. A
model trained on globally scaled targets learns the average level and is biased
low on everything recent; in testing, validation loss rose monotonically from
the first epoch while training loss fell, which reads like overfitting and is
in fact a level shift.

Each window is therefore standardised by its own mean and standard deviation,
and the target is predicted as a deviation from that local level. The network
then learns *shape* rather than *level*, which is both the right inductive bias
for a trending series and what lets one architecture serve regions whose scales
differ by a factor of twenty.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config as cfg

# Covariates supplied alongside past load, and again for each target hour.
CALENDAR_COLS = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "is_weekend", "is_holiday", "is_lockdown",
]

EPS = 1e-6


def build_calendar(index: pd.DatetimeIndex) -> np.ndarray:
    """Calendar covariate matrix aligned to ``index``."""
    from . import features

    frame = pd.DataFrame({"placeholder": np.zeros(len(index))}, index=index)
    frame = features.add_calendar_features(frame)
    frame = features.add_cyclical_features(frame)
    frame = features.add_holiday_features(frame)
    frame = features.add_covid_features(frame)
    return frame[CALENDAR_COLS].to_numpy(dtype=np.float32)


class MultiHorizonRNN(nn.Module):
    """Recurrent encoder with one head per forecast horizon."""

    def __init__(
        self,
        n_past_features: int,
        n_calendar: int,
        horizons: list[int],
        hidden: int = 64,
        layers: int = 1,
        cell: str = "gru",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.horizons = horizons
        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = rnn_cls(
            input_size=n_past_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden + n_calendar, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )
            for _ in horizons
        ])

    def forward(self, past: torch.Tensor, future_cal: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(past)
        enc = out[:, -1, :]
        return torch.cat(
            [head(torch.cat([enc, future_cal[:, i, :]], dim=1))
             for i, head in enumerate(self.heads)],
            dim=1,
        )


def make_windows(
    load: np.ndarray,
    calendar: np.ndarray,
    positions: np.ndarray,
    lookback: int,
    horizons: list[int],
    with_targets: bool = True,
) -> dict[str, np.ndarray]:
    """Assemble per-window-normalised tensors.

    ``positions`` holds the index ``i`` of the first *unseen* hour: the window
    covers ``[i - lookback, i - 1]`` and head ``k`` targets ``i + horizons[k] - 1``.
    Returned ``mu``/``sd`` are the per-window statistics needed to map a
    prediction back to megawatts.
    """
    offsets = np.arange(-lookback, 0)
    window_idx = positions[:, None] + offsets[None, :]

    raw = load[window_idx]
    mu = raw.mean(axis=1, keepdims=True)
    sd = raw.std(axis=1, keepdims=True) + EPS

    past_load = ((raw - mu) / sd)[:, :, None]
    past = np.concatenate([past_load, calendar[window_idx]], axis=2).astype(np.float32)

    target_idx = positions[:, None] + np.array(horizons)[None, :] - 1
    out = {
        "past": past,
        "future_cal": calendar[target_idx].astype(np.float32),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
    }
    if with_targets:
        out["target"] = ((load[target_idx] - mu) / sd).astype(np.float32)
    return out


def valid_positions(
    n: int, lookback: int, max_horizon: int, lo: int = 0, stride: int = 1
) -> np.ndarray:
    """Positions whose lookback and longest target both fit inside the array.

    ``stride`` thins the training set. Consecutive windows overlap in 167 of
    168 hours, so taking every second or third one costs almost no information
    and roughly halves epoch time.
    """
    start = max(lookback, lo)
    stop = n - max_horizon + 1
    return np.arange(start, stop, stride, dtype=int)


@dataclass
class TrainResult:
    model: MultiHorizonRNN
    epochs_run: int
    best_val: float
    fit_seconds: float
    history: list[dict]


def train_rnn(
    load: np.ndarray,
    calendar: np.ndarray,
    train_end: int,
    horizons: list[int],
    cell: str = "gru",
    lookback: int = cfg.SEQ_LOOKBACK,
    hidden: int = 64,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 2e-3,
    patience: int = 3,
    val_fraction: float = 0.1,
    stride: int = 2,
    seed: int = cfg.RANDOM_SEED,
    verbose: bool = False,
) -> TrainResult:
    """Fit one encoder on ``load[:train_end]`` with a held-out tail for stopping.

    The validation split is the *tail* of the training window, never a random
    subset: randomly held-out hours sit between their own neighbours in time and
    are trivially predictable from them, producing a validation curve that stops
    early on an illusion.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    started = time.time()

    max_h = max(horizons)
    positions = valid_positions(train_end, lookback, max_h, stride=stride)
    if len(positions) < 500:
        raise ValueError(f"only {len(positions)} training windows available")

    split = int(len(positions) * (1 - val_fraction))
    train_pos, val_pos = positions[:split], positions[split:]

    tr = make_windows(load, calendar, train_pos, lookback, horizons)
    va = make_windows(load, calendar, val_pos, lookback, horizons)

    model = MultiHorizonRNN(
        n_past_features=1 + calendar.shape[1],
        n_calendar=calendar.shape[1],
        horizons=horizons,
        hidden=hidden,
        cell=cell,
    )
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, factor=0.5, patience=1)
    loss_fn = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(*(torch.from_numpy(tr[k])
                        for k in ("past", "future_cal", "target"))),
        batch_size=batch_size,
        shuffle=True,
    )
    v_past = torch.from_numpy(va["past"])
    v_cal = torch.from_numpy(va["future_cal"])
    v_y = torch.from_numpy(va["target"])

    best_val, best_state, bad_epochs = float("inf"), None, 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for bp, bc, by in loader:
            optim.zero_grad()
            loss = loss_fn(model(bp, bc), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total += loss.item() * len(bp)
        train_loss = total / len(train_pos)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(v_past, v_cal), v_y).item()
        sched.step(val_loss)
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss})

        if verbose:
            print(f"    epoch {epoch:>2d}  train={train_loss:.5f}  val={val_loss:.5f}")

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return TrainResult(model, len(history), best_val, time.time() - started, history)


def predict_at_horizon(
    result: TrainResult,
    load: np.ndarray,
    calendar: np.ndarray,
    target_positions: np.ndarray,
    horizon_index: int,
    horizons: list[int],
    lookback: int = cfg.SEQ_LOOKBACK,
    batch_size: int = 1024,
) -> np.ndarray:
    """Predict at constant lead time for a set of target hours.

    ``target_positions`` are absolute indices of the hours to forecast. For lead
    ``h`` the encoder is fed the window ending at ``target - h``, so every
    prediction uses exactly the information available ``h`` hours earlier.
    """
    h = horizons[horizon_index]
    origins = target_positions - h + 1
    w = make_windows(load, calendar, origins, lookback, horizons, with_targets=False)

    past = torch.from_numpy(w["past"])
    cal = torch.from_numpy(w["future_cal"])

    outputs = []
    with torch.no_grad():
        for start in range(0, len(past), batch_size):
            chunk = result.model(past[start:start + batch_size],
                                 cal[start:start + batch_size])
            outputs.append(chunk[:, horizon_index].numpy())

    scaled = np.concatenate(outputs)
    return scaled * w["sd"].ravel() + w["mu"].ravel()
