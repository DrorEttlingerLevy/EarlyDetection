"""
LSTM Autoencoder on raw full-signal channels (combined.parquet).

One model per channel for all tanks:
  tank1 = Ch0, Ch1 | tank2 = Ch2, Ch3 | tank3 = Ch4, Ch5
Train/val on NON-feeding windows only (is_feeding == 0 for every step in the window).
Healthy period: time < HEALTHY_BEFORE.
Saves models + window scores under artifacts/ for later replotting.
Set PLOT_ONLY=True to load artifacts and plot without retraining.
"""

from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

DATA_PATH = r"C:\Users\dror\Projects\EarlyDetection\data\combined.parquet"
ARTIFACT_DIR = Path(r"C:\Users\dror\Projects\EarlyDetection\artifacts\full_signal_ae")

# Set True to skip training and only load saved results for plotting
# (must retrain after changing architecture — old checkpoints won't match)
PLOT_ONLY = False

TANK_CHANNELS = {
    1: ["Ch0", "Ch1"],
    2: ["Ch2", "Ch3"],
    3: ["Ch4", "Ch5"],
}
SCORE_TANKS = [1, 2, 3]

# Per-tank scheduled feed times (minutes past midnight)
TANK_FEED_MINUTES = {
    1: [8 * 60 + 20, 13 * 60 + 20, 15 * 60 + 20],  # 08:20, 13:20, 15:20
    2: [9 * 60 + 20, 13 * 60 + 20, 16 * 60 + 20],  # 09:20, 13:20, 16:20
    3: [8 * 60 + 20, 11 * 60 + 20, 17 * 60 + 20],  # 08:20, 11:20, 17:20
}
FEEDING_FLAG_HALF_WINDOW_MIN = 100  # ±65 min (±50 + 15 before/after)

# --- change these to set the healthy / sick cutoffs ---
# Train/val use only time < HEALTHY_BEFORE; everything from HEALTHY_BEFORE onward is unseen.
HEALTHY_BEFORE = pd.Timestamp("2025-04-01")
SICK_AFTER = pd.Timestamp("2025-04-10")  # used for sick-period metrics / plot marker only
# -------------------------------------------------------

SEQ_LEN = 256         # ~25.6 min at 6 s sampling
STRIDE = 10           # ~1 min between windows
N_FEATURES = 5        # signal + time_since_feeding + sin_time + cos_time + is_feeding
FEAT_NAMES = ["signal", "time_since_feeding", "sin_time", "cos_time", "is_feeding"]
IS_FEEDING_FEAT = FEAT_NAMES.index("is_feeding")
LSTM_HIDDEN_1 = 64
LSTM_HIDDEN_2 = 32
TRAIN_NON_FEEDING_ONLY = True  # train/val only on windows with is_feeding == 0 everywhere
# Also score/plot/export only non-feeding windows (same domain as training)
SCORE_NON_FEEDING_ONLY = True
EPOCHS = 1000
PATIENCE = 1000
BATCH_SIZE = 128
LR = 1e-3
RANDOM_STATE = 42
THRESHOLD_PERCENTILE = 0  # used for excess-AUC plot; recomputed from saved train scores (no retrain)
HIST_BINS = 60
# Sliding window for excess AUC time series (pandas offset alias, e.g. "6h", "24h", "1D")
EXCESS_SLIDING_WINDOW = "6h"
# Channels to show on the excess-AUC plot (one per tank)
PLOT_CHANNELS = ["Ch0", "Ch2", "Ch4"]
# Rolling mean over daily excess AUC points
ROLLING_DAYS = 3
FEATURE_PLOT_STRIDE = 10  # downsample for feature timeline plots
# Gaps larger than this (minutes) do not contribute to recon-error integrals
MAX_INTEGRAL_GAP_MIN = 5.0

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required — torch.cuda.is_available() is False (no CPU fallback).")
DEVICE = torch.device("cuda")
torch.manual_seed(RANDOM_STATE)
torch.cuda.manual_seed_all(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


class LSTMAutoencoder(nn.Module):
    """
    Keras-style seq2seq AE (multivariate):
      LSTM(64) -> LSTM(32) -> RepeatVector(T) -> LSTM(32) -> LSTM(64) -> Dense(F)
    """

    def __init__(
        self,
        seq_len: int,
        n_features: int = N_FEATURES,
        hidden1: int = LSTM_HIDDEN_1,
        hidden2: int = LSTM_HIDDEN_2,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.enc1 = nn.LSTM(n_features, hidden1, batch_first=True)
        self.enc2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.dec1 = nn.LSTM(hidden2, hidden2, batch_first=True)
        self.dec2 = nn.LSTM(hidden2, hidden1, batch_first=True)
        self.out = nn.Linear(hidden1, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1, _ = self.enc1(x)
        _, (h2, _) = self.enc2(h1)
        z = h2[-1]
        repeated = z.unsqueeze(1).expand(-1, self.seq_len, -1)
        d1, _ = self.dec1(repeated)
        d2, _ = self.dec2(d1)
        return self.out(d2)


def make_windows(x: np.ndarray, seq_len: int, stride: int) -> np.ndarray:
    """x: (N,) or (N, F) -> (n_windows, seq_len, F) float32."""
    if x.ndim == 1:
        x = x[:, None]
    n, f = x.shape
    if n < seq_len:
        return np.empty((0, seq_len, f), dtype=np.float32)
    windows = sliding_window_view(np.ascontiguousarray(x, dtype=np.float32), seq_len, axis=0)
    windows = windows[::stride]
    return np.transpose(windows, (0, 2, 1)).copy()


def window_start_indices(n_rows: int, seq_len: int, stride: int) -> np.ndarray:
    return np.arange(0, n_rows - seq_len + 1, stride)


def healthy_train_val_ends(times: pd.Series, healthy_before: pd.Timestamp, val_frac: float = 0.15):
    """
    Healthy period is time < healthy_before (train on healthy only).
    Hold out the last val_frac of healthy for early-stopping val; rest is train.
    Returns (t_train_end, t_val_end) where t_val_end == last healthy timestamp.
    """
    healthy = times[times < healthy_before].drop_duplicates().sort_values().reset_index(drop=True)
    if len(healthy) < 10:
        raise ValueError("Not enough healthy samples for train/val split")
    n_train = max(1, int(round((1.0 - val_frac) * len(healthy))))
    n_train = min(n_train, len(healthy) - 1)
    t_train_end = healthy.iloc[n_train - 1]
    t_val_end = healthy.iloc[-1]  # end of healthy (= just before HEALTHY_BEFORE)
    return t_train_end, t_val_end


def _minutes_since_midnight(ts: pd.Series) -> np.ndarray:
    return (
        ts.dt.hour.to_numpy(dtype=np.float64) * 60.0
        + ts.dt.minute.to_numpy(dtype=np.float64)
        + ts.dt.second.to_numpy(dtype=np.float64) / 60.0
    )


def is_feeding_within_window(
    times: pd.Series,
    feed_minutes: list[int],
    half_window_min: float,
) -> np.ndarray:
    """1 if clock time is within ±half_window_min of any scheduled feed (day wrap)."""
    total_min = _minutes_since_midnight(times)
    feeds = np.asarray(feed_minutes, dtype=np.float64)
    diff = np.abs(total_min[:, None] - feeds[None, :])
    circ = np.minimum(diff, 1440.0 - diff)
    return (circ.min(axis=1) <= half_window_min).astype(np.float32)


def to_long(df: pd.DataFrame, channels: list[str], is_feeding_col: str) -> pd.DataFrame:
    """
    Wide -> long: one block per channel (sorted by channel, then time).
    Same time / sin / cos / is_feeding; channel-specific signal + time_since_feeding.
    """
    parts = []
    for ch in channels:
        ch_idx = int(ch.replace("Ch", ""))
        feed_col = f"time_since_feeding_ch{ch_idx}"
        parts.append(
            pd.DataFrame(
                {
                    "time": df["time"].to_numpy(),
                    "channel": ch,
                    "signal": df[ch].astype(float).to_numpy(),
                    "time_since_feeding": df[feed_col].astype(float).to_numpy(),
                    "sin_time": df["sin_time"].astype(float).to_numpy(),
                    "cos_time": df["cos_time"].astype(float).to_numpy(),
                    "is_feeding": df[is_feeding_col].astype(np.float32).to_numpy(),
                }
            )
        )
    long = pd.concat(parts, ignore_index=True)
    long["channel"] = pd.Categorical(long["channel"], categories=channels, ordered=True)
    long = long.sort_values(["channel", "time"]).reset_index(drop=True)
    long["channel"] = long["channel"].astype(str)
    return long


def build_feat_mat(long: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    cont_cols = ["signal", "time_since_feeding", "sin_time", "cos_time"]
    cont_scaled = scaler.transform(long[cont_cols].to_numpy(dtype=float))
    return np.column_stack([cont_scaled, long["is_feeding"].to_numpy(dtype=np.float32)])


def window_is_non_feeding(X: np.ndarray) -> np.ndarray:
    """True for windows where is_feeding is 0 at every timestep."""
    return X[:, :, IS_FEEDING_FEAT].max(axis=1) <= 0.0


def load_feature_long(
    data_path: str | Path,
    tank_channels: dict[int, list[str]],
    score_tanks: list[int],
) -> pd.DataFrame:
    """Load combined.parquet and build long feature table for all score channels."""
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    for tank, feeds in TANK_FEED_MINUTES.items():
        col = f"is_feeding_tank{tank}"
        # Always recompute from schedule (parquet may have a narrower/stale flag)
        df[col] = is_feeding_within_window(df["time"], feeds, FEEDING_FLAG_HALF_WINDOW_MIN)
        print(
            f"{col} ±{FEEDING_FLAG_HALF_WINDOW_MIN} min around {feeds} "
            f"(ones={int(df[col].sum()):,} / {len(df):,})"
        )

    df = df[df["time"].dt.normalize() != pd.Timestamp("2025-03-28")].reset_index(drop=True)

    all_score_channels = [ch for t in score_tanks for ch in tank_channels[t]]
    for ch in all_score_channels:
        col = f"time_since_feeding_ch{int(ch.replace('Ch', ''))}"
        if col not in df.columns:
            raise KeyError(f"Missing column {col} in {data_path}")
        if ch not in df.columns:
            raise KeyError(f"Missing column {ch} in {data_path}")
    if "sin_time" not in df.columns or "cos_time" not in df.columns:
        raise KeyError(f"Missing sin_time/cos_time in {data_path}")

    print(f"Wide rows: {len(df):,} | {df['time'].min()} -> {df['time'].max()} (excluded 2025-03-28)")

    parts = []
    for tank in score_tanks:
        channels = tank_channels[tank]
        feed_col = f"is_feeding_tank{tank}"
        parts.append(to_long(df, channels, feed_col))
    long = pd.concat(parts, ignore_index=True)
    long = long.sort_values(["channel", "time"]).reset_index(drop=True)
    print(
        f"Long feature rows: {len(long):,} | channels={sorted(long['channel'].unique())} | "
        f"feats={FEAT_NAMES}"
    )
    return long


def plot_features(
    long: pd.DataFrame,
    channels: list[str] | None = None,
    stride: int = FEATURE_PLOT_STRIDE,
    healthy_before: pd.Timestamp = HEALTHY_BEFORE,
    sick_after: pd.Timestamp = SICK_AFTER,
) -> None:
    """Stacked subplots: one per feature, all channels overlaid vs time."""
    if channels is None:
        channels = sorted(long["channel"].astype(str).unique(), key=lambda c: int(c.replace("Ch", "")))
    colors = {
        "Ch0": "tab:blue",
        "Ch1": "deepskyblue",
        "Ch2": "tab:orange",
        "Ch3": "gold",
        "Ch4": "tab:green",
        "Ch5": "limegreen",
    }

    fig, axes = plt.subplots(
        len(FEAT_NAMES),
        1,
        figsize=(14, 2.4 * len(FEAT_NAMES)),
        sharex=True,
        constrained_layout=True,
    )
    if len(FEAT_NAMES) == 1:
        axes = [axes]

    for ax, feat in zip(axes, FEAT_NAMES):
        for ch in channels:
            sub = long.loc[long["channel"].astype(str) == ch, ["time", feat]].iloc[::stride]
            if sub.empty:
                continue
            ax.plot(
                sub["time"],
                sub[feat],
                "-",
                linewidth=0.7,
                alpha=0.85,
                color=colors.get(ch),
                label=ch,
            )
        ax.axvline(healthy_before, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.axvline(sick_after, color="red", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_ylabel(feat)
        ax.grid(True, alpha=0.3)
        if feat == FEAT_NAMES[0]:
            ax.legend(loc="upper right", fontsize=8, ncol=min(len(channels), 6))

    axes[-1].set_xlabel("time")
    fig.suptitle(
        f"Features ({', '.join(FEAT_NAMES)}) | stride={stride} | channels={', '.join(channels)}",
        fontsize=12,
    )
    fig.autofmt_xdate()
    plt.show()


def plot_non_feeding_signal(
    long: pd.DataFrame,
    channels: list[str] | None = None,
    stride: int = FEATURE_PLOT_STRIDE,
    healthy_before: pd.Timestamp = HEALTHY_BEFORE,
    sick_after: pd.Timestamp = SICK_AFTER,
) -> None:
    """Plot signal vs time for is_feeding == 0 only (one panel per channel)."""
    if channels is None:
        channels = sorted(long["channel"].astype(str).unique(), key=lambda c: int(c.replace("Ch", "")))
    colors = {
        "Ch0": "tab:blue",
        "Ch1": "deepskyblue",
        "Ch2": "tab:orange",
        "Ch3": "gold",
        "Ch4": "tab:green",
        "Ch5": "limegreen",
    }
    n = len(channels)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.2 * n), sharex=True, constrained_layout=True)
    if n == 1:
        axes = [axes]

    # Break line if consecutive kept samples are farther apart than this (covers feeding gaps)
    gap_break = pd.Timedelta(minutes=max(2.0, FEEDING_FLAG_HALF_WINDOW_MIN / 4.0))

    for ax, ch in zip(axes, channels):
        sub = long.loc[
            (long["channel"].astype(str) == ch)
            & (long["is_feeding"].to_numpy(dtype=float) == 0.0),
            ["time", "signal"],
        ].iloc[::stride]
        if sub.empty:
            ax.set_ylabel(ch)
            continue
        t = sub["time"].to_numpy()
        y = sub["signal"].to_numpy(dtype=float).copy()
        if len(t) > 1:
            dt = np.diff(t.astype("datetime64[ns]")).astype("timedelta64[ns]").astype(np.int64)
            gap_ns = gap_break.value
            y[1:][dt > gap_ns] = np.nan
        ax.plot(
            t,
            y,
            "-",
            linewidth=0.7,
            alpha=0.9,
            color=colors.get(ch, "tab:blue"),
        )
        ax.axvline(healthy_before, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.axvline(sick_after, color="red", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_ylabel(ch)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("time")
    fig.suptitle(
        f"Non-feeding signal only (is_feeding==0) | ±{FEEDING_FLAG_HALF_WINDOW_MIN} min feed mask | stride={stride}",
        fontsize=12,
    )
    fig.autofmt_xdate()
    plt.show()


def window_channel(
    times: pd.Series,
    feat_mat: np.ndarray,
) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Window one channel series. Returns X, end_times, start_row_indices."""
    X = make_windows(feat_mat, SEQ_LEN, STRIDE)
    if len(X) == 0:
        empty_x = np.empty((0, SEQ_LEN, N_FEATURES), dtype=np.float32)
        return empty_x, pd.DatetimeIndex([]), np.array([], dtype=int)
    starts = window_start_indices(len(times), SEQ_LEN, STRIDE)
    ends = starts + SEQ_LEN - 1
    t_end = pd.DatetimeIndex(times.iloc[ends].to_numpy())
    return X, t_end, starts


def _epoch_loss(model: LSTMAutoencoder, loader: DataLoader, loss_fn: nn.Module) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for (batch,) in loader:
            assert batch.is_cuda, "Batch not on CUDA"
            recon = model(batch)
            loss = loss_fn(recon, batch)
            total += loss.item() * len(batch)
            n += len(batch)
    return total / max(n, 1)


def train_ae(
    model: LSTMAutoencoder,
    X_train: np.ndarray,
    X_val: np.ndarray,
    epochs: int = EPOCHS,
    patience: int = PATIENCE,
) -> list[float]:
    assert next(model.parameters()).is_cuda, "Model is not on CUDA"
    X_tr = torch.from_numpy(X_train).to(DEVICE, non_blocking=True)
    X_va = torch.from_numpy(X_val).to(DEVICE, non_blocking=True)
    train_loader = DataLoader(TensorDataset(X_tr), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_va), batch_size=BATCH_SIZE, shuffle=False)

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    history: list[float] = []
    best_val = float("inf")
    best_state = None
    wait = 0

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"    params={n_params:,} | seq_len={model.seq_len} "
        f"({model.seq_len * 6 / 60:.1f} min) | features={model.n_features} | patience={patience}"
    )

    for ep in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for (batch,) in train_loader:
            assert batch.is_cuda, "Batch not on CUDA"
            opt.zero_grad(set_to_none=True)
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
            n += len(batch)
        train_loss = total / max(n, 1)
        val_loss = _epoch_loss(model, val_loader, loss_fn)
        history.append(val_loss)

        improved = val_loss < best_val - 1e-8
        if improved:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        if ep == 1 or ep % 10 == 0 or improved or wait >= patience:
            print(
                f"    epoch {ep:03d}/{epochs}  train={train_loss:.6f}  "
                f"val={val_loss:.6f}  best_val={best_val:.6f}  wait={wait}/{patience}"
            )

        if wait >= patience:
            print(f"    early stop at epoch {ep} (best val MSE={best_val:.6f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


@torch.no_grad()
def reconstruction_errors(
    model: LSTMAutoencoder,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-window overall MSE (n,) and per-feature MSE (n, F)."""
    model.eval()
    assert next(model.parameters()).is_cuda, "Model is not on CUDA"
    if len(X) == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty.reshape(0, model.n_features)
    X_t = torch.from_numpy(X).to(DEVICE, non_blocking=True)
    loader = DataLoader(TensorDataset(X_t), batch_size=BATCH_SIZE, shuffle=False)
    overall_list: list[np.ndarray] = []
    feat_list: list[np.ndarray] = []
    for (batch,) in loader:
        assert batch.is_cuda, "Batch not on CUDA"
        recon = model(batch)
        sq = (recon - batch) ** 2
        overall_list.append(sq.mean(dim=(1, 2)).cpu().numpy())
        feat_list.append(sq.mean(dim=1).cpu().numpy())
    return np.concatenate(overall_list), np.concatenate(feat_list, axis=0)


def daily_tank_recon_mse(results_by_ch: dict[str, pd.DataFrame], tank_channels: dict[int, list[str]]) -> pd.DataFrame:
    """Daily mean recon MSE per tank (average of that tank's channels)."""
    rows = []
    for tank, channels in tank_channels.items():
        parts = []
        for ch in channels:
            if ch not in results_by_ch:
                continue
            sub = results_by_ch[ch][["time", "recon_mse"]].copy()
            sub["day"] = pd.to_datetime(sub["time"]).dt.normalize()
            parts.append(sub)
        if not parts:
            continue
        all_ch = pd.concat(parts, ignore_index=True)
        daily = all_ch.groupby("day", as_index=False)["recon_mse"].mean()
        daily["tank"] = tank
        rows.append(daily)
    if not rows:
        return pd.DataFrame(columns=["day", "recon_mse", "tank"])
    return pd.concat(rows, ignore_index=True).sort_values(["tank", "day"]).reset_index(drop=True)


def daily_channel_recon_mse(results_by_ch: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Daily mean recon MSE per channel."""
    rows = []
    for ch, res in results_by_ch.items():
        sub = res[["time", "recon_mse"]].copy()
        sub["day"] = pd.to_datetime(sub["time"]).dt.normalize()
        daily = sub.groupby("day", as_index=False)["recon_mse"].mean()
        daily["channel"] = ch
        rows.append(daily)
    if not rows:
        return pd.DataFrame(columns=["day", "recon_mse", "channel"])
    return pd.concat(rows, ignore_index=True).sort_values(["channel", "day"]).reset_index(drop=True)


def _add_cutoff_lines(ax, healthy_before: pd.Timestamp, sick_after: pd.Timestamp, *, label: bool) -> None:
    ax.axvline(
        healthy_before,
        color="tab:green",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
        label=f"Healthy end ({healthy_before.date()})" if label else None,
    )
    ax.axvline(
        sick_after,
        color="tab:red",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
        label=f"Sick after ({sick_after.date()})" if label else None,
    )


def save_reconstruction_errors(
    artifact_dir: Path,
    results_by_ch: dict[str, pd.DataFrame],
) -> Path:
    """Save window reconstruction errors for later analysis (CSV + parquet)."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    results = pd.concat(results_by_ch.values(), ignore_index=True)
    cols = [
        c
        for c in [
            "time",
            "channel",
            "tank",
            "recon_mse",
            "signal_mse",
            "is_feeding_window",
            "split",
            "start_row_index",
        ]
        if c in results.columns
    ]
    recon = results[cols].copy()
    csv_path = artifact_dir / "reconstruction_errors.csv"
    parquet_path = artifact_dir / "reconstruction_errors.parquet"
    recon.to_csv(csv_path, index=False)
    recon.to_parquet(parquet_path, index=False)
    print(f"Saved reconstruction errors -> {csv_path} | rows={len(recon):,}")
    return csv_path


def save_artifacts(
    artifact_dir: Path,
    models: dict[str, LSTMAutoencoder],
    scalers: dict[str, StandardScaler],
    thresholds: dict[str, float],
    results_by_ch: dict[str, pd.DataFrame],
    meta: dict,
) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "models").mkdir(exist_ok=True)
    (artifact_dir / "scalers").mkdir(exist_ok=True)

    for ch, model in models.items():
        torch.save(
            {
                "state_dict": model.state_dict(),
                "seq_len": model.seq_len,
                "n_features": model.n_features,
                "hidden1": model.hidden1,
                "hidden2": model.hidden2,
            },
            artifact_dir / "models" / f"{ch}.pt",
        )
    for ch, scaler in scalers.items():
        with open(artifact_dir / "scalers" / f"{ch}.pkl", "wb") as f:
            pickle.dump(scaler, f)

    with open(artifact_dir / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)

    results = pd.concat(results_by_ch.values(), ignore_index=True)
    results.to_parquet(artifact_dir / "results.parquet", index=False)
    save_reconstruction_errors(artifact_dir, results_by_ch)

    with open(artifact_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"Saved artifacts -> {artifact_dir}")
    print(f"  models: {sorted(models)} | results rows: {len(results):,}")


def load_artifacts(
    artifact_dir: Path,
) -> tuple[dict[str, LSTMAutoencoder], dict[str, StandardScaler], dict[str, float], dict[str, pd.DataFrame], dict]:
    with open(artifact_dir / "thresholds.json", encoding="utf-8") as f:
        thresholds = {k: float(v) for k, v in json.load(f).items()}
    with open(artifact_dir / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    results_all = pd.read_parquet(artifact_dir / "results.parquet")
    results_all["time"] = pd.to_datetime(results_all["time"])
    results_by_ch = {
        ch: g.reset_index(drop=True) for ch, g in results_all.groupby("channel", sort=False)
    }

    models: dict[str, LSTMAutoencoder] = {}
    scalers: dict[str, StandardScaler] = {}
    for ch in results_by_ch:
        ckpt = torch.load(artifact_dir / "models" / f"{ch}.pt", map_location=DEVICE, weights_only=False)
        model = LSTMAutoencoder(
            int(ckpt["seq_len"]),
            int(ckpt["n_features"]),
            hidden1=int(ckpt.get("hidden1", LSTM_HIDDEN_1)),
            hidden2=int(ckpt.get("hidden2", LSTM_HIDDEN_2)),
        ).to(DEVICE)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        models[ch] = model
        with open(artifact_dir / "scalers" / f"{ch}.pkl", "rb") as f:
            scalers[ch] = pickle.load(f)

    print(f"Loaded artifacts <- {artifact_dir}")
    print(f"  channels: {sorted(results_by_ch)} | results rows: {len(results_all):,}")
    return models, scalers, thresholds, results_by_ch, meta


def thresholds_from_results(
    results_by_ch: dict[str, pd.DataFrame],
    percentile: float = THRESHOLD_PERCENTILE,
    split: str = "train",
) -> dict[str, float]:
    """Recompute per-channel thresholds from saved window scores (no retrain)."""
    out: dict[str, float] = {}
    for ch, res in results_by_ch.items():
        vals = res.loc[res["split"] == split, "recon_mse"].to_numpy(dtype=float)
        if len(vals) == 0:
            vals = res["recon_mse"].to_numpy(dtype=float)
        out[ch] = float(np.percentile(vals, percentile))
    return out


def results_for_plot(results_by_ch: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Drop feeding windows from results when SCORE_NON_FEEDING_ONLY (e.g. old artifacts)."""
    if not SCORE_NON_FEEDING_ONLY:
        return results_by_ch
    out: dict[str, pd.DataFrame] = {}
    for ch, res in results_by_ch.items():
        if "is_feeding_window" not in res.columns:
            out[ch] = res
            continue
        out[ch] = res.loc[res["is_feeding_window"].to_numpy(dtype=float) < 0.5].reset_index(drop=True)
    return out


def cumulative_integral_skip_gaps(
    times: pd.Series,
    values: np.ndarray,
    max_gap_min: float = MAX_INTEGRAL_GAP_MIN,
) -> tuple[pd.DatetimeIndex, np.ndarray, float, int]:
    """
    Cumulative trapezoid integral of values vs time.
    Intervals longer than max_gap_min contribute 0 (missing / feeding holes).
    Returns (times, cumulative_integral, total_integral, n_gaps_skipped).
    """
    t = pd.to_datetime(times)
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) == 0:
        return pd.DatetimeIndex([]), np.array([], dtype=np.float64), 0.0, 0
    if len(vals) == 1:
        return pd.DatetimeIndex(t), np.array([0.0], dtype=np.float64), 0.0, 0

    t_ns = t.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    dt_days = np.diff(t_ns) / (1e9 * 86400.0)
    dt_min = dt_days * (24.0 * 60.0)
    ok = dt_min <= max_gap_min
    n_skip = int((~ok).sum())
    avg = 0.5 * (vals[1:] + vals[:-1])
    step = np.where(ok, avg * dt_days, 0.0)
    cum = np.concatenate([[0.0], np.cumsum(step)])
    return pd.DatetimeIndex(t), cum, float(cum[-1]), n_skip


def plot_recon_error_integral(
    results_by_ch: dict[str, pd.DataFrame],
    thresholds: dict[str, float],
    healthy_before: pd.Timestamp,
    sick_after: pd.Timestamp,
    plot_channels: list[str] | None = None,
    train_end: pd.Timestamp | None = None,
    max_gap_min: float = MAX_INTEGRAL_GAP_MIN,
) -> None:
    """
    Cumulative integral of recon_mse (and excess above threshold) vs time.
    Large gaps contribute 0 area. Blue band = trained-on period.
    """
    ch_colors = {
        "Ch0": "tab:blue",
        "Ch1": "deepskyblue",
        "Ch2": "tab:orange",
        "Ch3": "gold",
        "Ch4": "tab:green",
        "Ch5": "limegreen",
    }
    if plot_channels is None:
        channels = sorted(results_by_ch.keys(), key=lambda c: int(c.replace("Ch", "")))
    else:
        channels = [ch for ch in plot_channels if ch in results_by_ch]
    if not channels:
        print("No channels for integral plot")
        return

    train_end_ts = pd.Timestamp(train_end) if train_end is not None else pd.Timestamp(healthy_before)
    fig, (ax_mse, ax_exc) = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True, constrained_layout=True)

    print(f"\n=== Cumulative recon_mse integral (gaps > {max_gap_min:g} min skipped) ===")
    day_min = None
    for ch in channels:
        res = results_by_ch[ch].sort_values("time").reset_index(drop=True)
        if res.empty:
            continue
        thr = float(thresholds.get(ch, 0.0))
        t = pd.to_datetime(res["time"])
        mse = res["recon_mse"].to_numpy(dtype=np.float64)
        excess = np.maximum(0.0, mse - thr)

        t_mse, cum_mse, tot_mse, n_skip = cumulative_integral_skip_gaps(t, mse, max_gap_min)
        _, cum_exc, tot_exc, _ = cumulative_integral_skip_gaps(t, excess, max_gap_min)
        color = ch_colors.get(ch, None)
        ax_mse.plot(t_mse, cum_mse, "-", linewidth=1.6, color=color, label=f"{ch} (total={tot_mse:.4f})")
        ax_exc.plot(t_mse, cum_exc, "-", linewidth=1.6, color=color, label=f"{ch} (total={tot_exc:.4f})")

        d0 = t.iloc[0].normalize()
        day_min = d0 if day_min is None else min(day_min, d0)
        print(
            f"  {ch}: n={len(res):,} | integral recon_mse={tot_mse:.6f} MSE*days | "
            f"integral excess={tot_exc:.6f} MSE*days | gaps_skipped={n_skip}"
        )

    for ax, ylab, title in (
        (ax_mse, "integral recon_mse (MSE * days)", "Cumulative reconstruction-error integral"),
        (
            ax_exc,
            f"integral max(0, recon_mse-P{THRESHOLD_PERCENTILE:g}) (MSE * days)",
            f"Cumulative excess integral above P{THRESHOLD_PERCENTILE:g}",
        ),
    ):
        if day_min is not None:
            ax.axvspan(day_min, train_end_ts, color="tab:blue", alpha=0.12, zorder=0, label="Trained-on")
        ax.axvline(healthy_before, color="gray", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.axvline(sick_after, color="red", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    ax_exc.set_xlabel("Time")
    fig.suptitle(
        f"LSTM AE — error integrals (non-feeding; gaps > {max_gap_min:g} min skipped)",
        fontsize=12,
    )
    fig.autofmt_xdate()
    plt.show()


def plot_all_channels_excess_auc(
    results_by_ch: dict[str, pd.DataFrame],
    thresholds: dict[str, float],
    tank_channels: dict[int, list[str]],
    healthy_before: pd.Timestamp,
    sick_after: pd.Timestamp,
    sliding_window: str = EXCESS_SLIDING_WINDOW,
    plot_channels: list[str] | None = None,
    rolling_days: int = ROLLING_DAYS,
    train_end: pd.Timestamp | None = None,
) -> None:
    """
    Figure:
      top — daily excess AUC (rolling) for selected channels
      then — one subplot per channel: reconstruction MSE vs time
    Blue background = trained-on days. No sick vertical line.
    """
    del sliding_window, sick_after  # sick vertical marker removed by request
    ch_colors = {
        "Ch0": "tab:blue",
        "Ch1": "deepskyblue",
        "Ch2": "tab:orange",
        "Ch3": "gold",
        "Ch4": "tab:green",
        "Ch5": "limegreen",
    }
    if plot_channels is None:
        channels = [ch for t in sorted(tank_channels) for ch in tank_channels[t]]
    else:
        channels = [ch for ch in plot_channels if ch in results_by_ch]
    if not channels:
        print("No channels to plot")
        return

    n_rows = 1 + len(channels)
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(14, 3.2 * n_rows),
        sharex=False,
        constrained_layout=True,
    )
    if n_rows == 1:
        axes = [axes]
    ax_auc = axes[0]

    train_end_ts = pd.Timestamp(train_end) if train_end is not None else pd.Timestamp(healthy_before)
    day_min = None
    day_max = None

    print(f"\nDaily excess AUC ({rolling_days}-day rolling) by channel:")
    for ch in channels:
        if ch not in thresholds:
            continue
        res = results_by_ch[ch].sort_values("time").reset_index(drop=True)
        thr = float(thresholds[ch])
        t = pd.to_datetime(res["time"])
        mse = res["recon_mse"].to_numpy(dtype=float)
        excess = np.maximum(0.0, mse - thr)

        t_ns = t.to_numpy(dtype="datetime64[ns]").astype(np.float64)
        dt_days = np.diff(t_ns, prepend=t_ns[0]) / (1e9 * 86400.0)
        dt_days[0] = float(np.median(dt_days[1:])) if len(dt_days) > 1 else 0.0
        contrib = excess * dt_days

        daily = (
            pd.DataFrame({"day": t.dt.normalize(), "excess_auc": contrib})
            .groupby("day", as_index=False)["excess_auc"]
            .sum()
            .sort_values("day")
        )
        daily["excess_auc_roll"] = (
            daily["excess_auc"].rolling(rolling_days, min_periods=1).mean()
        )
        if len(daily):
            d0, d1 = daily["day"].iloc[0], daily["day"].iloc[-1]
            day_min = d0 if day_min is None else min(day_min, d0)
            day_max = d1 if day_max is None else max(day_max, d1)

        color = ch_colors.get(ch, None)
        ax_auc.plot(
            daily["day"],
            daily["excess_auc_roll"],
            "-o",
            markersize=6,
            linewidth=2,
            color=color,
            label=f"{ch} (P{THRESHOLD_PERCENTILE:g}={thr:.3f})",
        )
        print(
            f"  {ch}: days={len(daily)} | max {rolling_days}d-roll AUC="
            f"{daily['excess_auc_roll'].max():.6f} | P{THRESHOLD_PERCENTILE:g} thr={thr:.4f}"
        )

    if day_min is not None:
        ax_auc.axvspan(
            day_min,
            train_end_ts,
            color="tab:blue",
            alpha=0.12,
            label="Trained-on days",
            zorder=0,
        )
    ax_auc.set_ylabel(f"Excess AUC ({rolling_days}d roll)")
    ax_auc.set_title(
        f"Daily Area Above P{THRESHOLD_PERCENTILE:g} | "
        f"{', '.join(channels)} | {rolling_days}-day rolling"
    )
    ax_auc.legend(loc="upper left", fontsize=8)
    ax_auc.grid(True, alpha=0.3)

    # Per-channel reconstruction error vs time (shared y-limits)
    mse_max = 0.0
    for ch in channels:
        vals = results_by_ch[ch]["recon_mse"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            mse_max = max(mse_max, float(np.max(vals)))
    y_lo, y_hi = 0.0, mse_max * 1.05 if mse_max > 0 else 1.0

    for i, ch in enumerate(channels):
        ax = axes[i + 1]
        res = results_by_ch[ch].sort_values("time")
        thr = float(thresholds[ch])
        color = ch_colors.get(ch, "tab:blue")
        t = pd.to_datetime(res["time"])
        mse = res["recon_mse"].to_numpy(dtype=float)

        if day_min is not None:
            ax.axvspan(day_min, train_end_ts, color="tab:blue", alpha=0.12, zorder=0)

        ax.plot(t, mse, "-", linewidth=0.7, alpha=0.85, color=color, label=f"{ch} recon MSE")
        ax.axhline(
            thr,
            color=color,
            linestyle=":",
            linewidth=1.4,
            label=f"P{THRESHOLD_PERCENTILE:g}={thr:.4f}",
        )
        above = mse > thr
        if np.any(above):
            ax.scatter(
                t.to_numpy()[above],
                mse[above],
                s=10,
                c="crimson",
                zorder=5,
                label=f"Above P{THRESHOLD_PERCENTILE:g} (n={int(above.sum()):,})",
            )
        ax.set_ylim(y_lo, y_hi)
        ax.set_ylabel("Recon MSE")
        ax.set_title(f"{ch} — reconstruction error vs time (non-feeding only)")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time")
    fig.suptitle(
        f"LSTM AE — excess AUC + per-channel recon MSE (non-feeding) | P{THRESHOLD_PERCENTILE:g}",
        fontsize=12,
    )
    fig.autofmt_xdate()
    plt.show()


def plot_recon_histograms(
    results_by_ch: dict[str, pd.DataFrame],
    thresholds: dict[str, float],
    tank_channels: dict[int, list[str]],
    sick_after: pd.Timestamp,
    bins: int = HIST_BINS,
) -> None:
    """
    Stacked subplots (one per tank): histograms of window recon MSE per channel.
    No rolling. Healthy-train vs sick overlaid where available.
    """
    ch_colors = {
        "Ch0": "tab:blue",
        "Ch1": "deepskyblue",
        "Ch2": "tab:orange",
        "Ch3": "gold",
        "Ch4": "tab:green",
        "Ch5": "limegreen",
    }
    tanks = sorted(tank_channels)
    fig, axes = plt.subplots(
        len(tanks),
        1,
        figsize=(12, 3.4 * len(tanks)),
        constrained_layout=True,
    )
    if len(tanks) == 1:
        axes = [axes]

    for ax, tank in zip(axes, tanks):
        chs = tank_channels[tank]
        vals_for_range = []
        for ch in chs:
            if ch in results_by_ch:
                vals_for_range.append(results_by_ch[ch]["recon_mse"].to_numpy())
        if not vals_for_range:
            ax.set_title(f"Tank{tank}: no data")
            continue
        xmax = float(np.nanpercentile(np.concatenate(vals_for_range), 99.5))
        xmax = max(xmax, 1e-6)
        bin_edges = np.linspace(0.0, xmax, bins + 1)

        for ch in chs:
            if ch not in results_by_ch:
                continue
            res = results_by_ch[ch]
            train_vals = res.loc[res["split"] == "train", "recon_mse"].to_numpy()
            sick_vals = res.loc[res["time"] >= sick_after, "recon_mse"].to_numpy()
            color = ch_colors.get(ch, "gray")
            if len(train_vals):
                ax.hist(
                    train_vals,
                    bins=bin_edges,
                    density=True,
                    histtype="step",
                    linewidth=1.8,
                    color=color,
                    label=f"{ch} train (n={len(train_vals):,})",
                )
            if len(sick_vals):
                ax.hist(
                    sick_vals,
                    bins=bin_edges,
                    density=True,
                    histtype="stepfilled",
                    alpha=0.35,
                    color=color,
                    label=f"{ch} sick>={sick_after.date()} (n={len(sick_vals):,})",
                )
            if ch in thresholds:
                ax.axvline(
                    thresholds[ch],
                    color=color,
                    linestyle=":",
                    linewidth=1.4,
                    label=f"{ch} P{THRESHOLD_PERCENTILE:g}={thresholds[ch]:.4f}",
                )

        ax.set_ylabel("Density")
        ax.set_title(f"Tank{tank} ({'+'.join(chs)}) — recon MSE histogram")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Reconstruction MSE")
    fig.suptitle(
        f"LSTM AE recon MSE histograms (no rolling) | P{THRESHOLD_PERCENTILE:g} thr | "
        f"train vs sick",
        fontsize=12,
    )
    plt.show()


def plot_daily_means_no_rolling(
    results_by_ch: dict[str, pd.DataFrame],
    thresholds: dict[str, float],
    tank_channels: dict[int, list[str]],
    healthy_before: pd.Timestamp,
    sick_after: pd.Timestamp,
) -> None:
    """
    Stacked subplots: raw daily mean recon MSE (no rolling).
    Top = tanks; then one subplot per tank for its channels.
    """
    daily_tank = daily_tank_recon_mse(results_by_ch, tank_channels)
    daily_ch = daily_channel_recon_mse(results_by_ch)
    tank_colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    ch_colors = {
        "Ch0": "tab:blue",
        "Ch1": "deepskyblue",
        "Ch2": "tab:orange",
        "Ch3": "gold",
        "Ch4": "tab:green",
        "Ch5": "limegreen",
    }
    tanks = sorted(tank_channels)
    n_rows = 1 + len(tanks)
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(14, 3.0 * n_rows),
        sharex=True,
        constrained_layout=True,
    )
    if n_rows == 1:
        axes = [axes]

    ax_tank = axes[0]
    for tank in tanks:
        chs = tank_channels[tank]
        sub = daily_tank[daily_tank["tank"] == tank].sort_values("day")
        if sub.empty:
            continue
        ax_tank.plot(
            sub["day"],
            sub["recon_mse"],
            "-o",
            markersize=3,
            linewidth=1.5,
            color=tank_colors.get(tank),
            label=f"Tank{tank} ({'+'.join(chs)})",
        )
        thr_vals = [thresholds[ch] for ch in chs if ch in thresholds]
        if thr_vals:
            ax_tank.axhline(
                float(np.mean(thr_vals)),
                color=tank_colors.get(tank, "gray"),
                linestyle=":",
                linewidth=1.2,
                alpha=0.7,
                label=f"Tank{tank} mean P{THRESHOLD_PERCENTILE:g}",
            )
    _add_cutoff_lines(ax_tank, healthy_before, sick_after, label=True)
    ax_tank.set_ylabel("Recon MSE")
    ax_tank.set_title("Tank average daily recon MSE (no rolling)")
    ax_tank.legend(loc="upper left", fontsize=8)
    ax_tank.grid(True, alpha=0.3)

    for i, tank in enumerate(tanks):
        ax = axes[i + 1]
        for ch in tank_channels[tank]:
            sub = daily_ch[daily_ch["channel"] == ch].sort_values("day")
            if sub.empty:
                continue
            ax.plot(
                sub["day"],
                sub["recon_mse"],
                "-o",
                markersize=3,
                linewidth=1.4,
                color=ch_colors.get(ch),
                label=ch,
            )
            if ch in thresholds:
                ax.axhline(
                    thresholds[ch],
                    color=ch_colors.get(ch, "gray"),
                    linestyle=":",
                    linewidth=1.1,
                    alpha=0.7,
                    label=f"{ch} P{THRESHOLD_PERCENTILE:g}",
                )
        _add_cutoff_lines(ax, healthy_before, sick_after, label=False)
        ax.set_ylabel("Recon MSE")
        ax.set_title(f"Tank{tank} channels — daily mean (no rolling)")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date")
    fig.suptitle("LSTM AE daily recon MSE (no rolling)", fontsize=12)
    fig.autofmt_xdate()
    plt.show()


# ---------------------------------------------------------------------------
# Load / train / plot
# ---------------------------------------------------------------------------
print(f"Device: {DEVICE} | GPU: {torch.cuda.get_device_name(0)}")
print(
    f"Config: LSTM({LSTM_HIDDEN_1})->LSTM({LSTM_HIDDEN_2})->Repeat->"
    f"LSTM({LSTM_HIDDEN_2})->LSTM({LSTM_HIDDEN_1}) | "
    f"SEQ_LEN={SEQ_LEN} ({SEQ_LEN * 6 / 60:.1f} min) | STRIDE={STRIDE} (~{STRIDE * 6 / 60:.1f} min) | "
    f"EPOCHS={EPOCHS} | PATIENCE={PATIENCE} | one model per channel | "
    f"tanks={SCORE_TANKS} | PLOT_ONLY={PLOT_ONLY}"
)
print(
    f"Date cutoffs (from HEALTHY_BEFORE / SICK_AFTER vars): "
    f"healthy train/val = time < {HEALTHY_BEFORE} | "
    f"unseen >= {HEALTHY_BEFORE} | sick marker >= {SICK_AFTER}"
)

tank_channels_plot = {t: TANK_CHANNELS[t] for t in SCORE_TANKS}
all_plot_channels = [ch for t in SCORE_TANKS for ch in TANK_CHANNELS[t]]

# Always build/plot input features (even when PLOT_ONLY skips training)
print("\n=== Building feature table for plotting ===")
feat_long = load_feature_long(DATA_PATH, TANK_CHANNELS, SCORE_TANKS)
print("Plotting non-feeding signal...")
plot_non_feeding_signal(feat_long, channels=all_plot_channels)

if PLOT_ONLY:
    models, scalers, thresholds, results_by_ch, meta = load_artifacts(ARTIFACT_DIR)
else:
    df = pd.read_parquet(DATA_PATH)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    for tank, feeds in TANK_FEED_MINUTES.items():
        col = f"is_feeding_tank{tank}"
        df[col] = is_feeding_within_window(df["time"], feeds, FEEDING_FLAG_HALF_WINDOW_MIN)
        print(
            f"{col} ±{FEEDING_FLAG_HALF_WINDOW_MIN} min around {feeds} "
            f"(ones={int(df[col].sum()):,} / {len(df):,})"
        )

    df = df[df["time"].dt.normalize() != pd.Timestamp("2025-03-28")].reset_index(drop=True)

    all_score_channels = [ch for t in SCORE_TANKS for ch in TANK_CHANNELS[t]]
    for ch in all_score_channels:
        col = f"time_since_feeding_ch{int(ch.replace('Ch', ''))}"
        if col not in df.columns:
            raise KeyError(f"Missing column {col} in {DATA_PATH}")
        if ch not in df.columns:
            raise KeyError(f"Missing column {ch} in {DATA_PATH}")

    print(f"Wide rows: {len(df):,} | {df['time'].min()} -> {df['time'].max()} (excluded 2025-03-28)")

    t_train_end, t_val_end = healthy_train_val_ends(df["time"], HEALTHY_BEFORE)
    print(
        f"Healthy-only train (time < {HEALTHY_BEFORE}): "
        f"train <= {t_train_end} | val ({t_train_end} , {t_val_end}] | "
        f"score/rest >= {HEALTHY_BEFORE} (sick after {SICK_AFTER})"
    )

    cont_cols = ["signal", "time_since_feeding", "sin_time", "cos_time"]
    models: dict[str, LSTMAutoencoder] = {}
    scalers: dict[str, StandardScaler] = {}
    thresholds: dict[str, float] = {}
    results_by_ch: dict[str, pd.DataFrame] = {}

    for tank in SCORE_TANKS:
        channels = TANK_CHANNELS[tank]
        feed_col = f"is_feeding_tank{tank}"
        long_tank = to_long(df, channels, feed_col)
        print(f"\n######## Tank{tank} {channels} ########")

        for ch in channels:
            print(f"\n=== Channel {ch} (own scaler + AE, non-feeding train/val) ===")
            ch_df = long_tank.loc[long_tank["channel"] == ch].reset_index(drop=True)
            times_ch = ch_df["time"]
            row_non_feed = ch_df["is_feeding"].to_numpy(dtype=float) < 0.5

            train_sample_mask = (times_ch <= t_train_end).to_numpy() & row_non_feed
            if train_sample_mask.sum() < 10:
                raise RuntimeError(f"Too few non-feeding train samples for {ch}")
            scaler = StandardScaler()
            scaler.fit(ch_df.loc[train_sample_mask, cont_cols].to_numpy(dtype=float))
            feat_ch = build_feat_mat(ch_df, scaler)

            X_ch, t_ch, start_ch = window_channel(times_ch, feat_ch)
            nf_win = window_is_non_feeding(X_ch) if TRAIN_NON_FEEDING_ONLY else np.ones(len(X_ch), dtype=bool)
            print(
                f"  {ch} windows: {len(X_ch):,} | non-feeding={int(nf_win.sum()):,} "
                f"({100.0 * nf_win.mean():.1f}%)"
            )

            train_mask = (t_ch <= t_train_end) & nf_win
            val_mask = (t_ch > t_train_end) & (t_ch <= t_val_end) & nf_win
            unseen_mask = (t_ch >= HEALTHY_BEFORE) & nf_win

            X_train = X_ch[train_mask]
            X_val = X_ch[val_mask]
            print(
                f"  windows: train(non-feed)={len(X_train):,} | val(non-feed)={len(X_val):,} | "
                f"unseen(non-feed)={int(unseen_mask.sum()):,} | all={len(X_ch):,}"
            )
            if len(X_train) < 10 or len(X_val) < 5:
                raise RuntimeError(f"Too few non-feeding windows in train/val for {ch}")

            model = LSTMAutoencoder(SEQ_LEN, N_FEATURES).to(DEVICE)
            print(f"  training {ch} on non-feeding windows only ...")
            train_ae(model, X_train, X_val)
            models[ch] = model
            scalers[ch] = scaler

            # Inference on non-feeding only — do not reconstruct feeding peaks
            score_mask = nf_win if SCORE_NON_FEEDING_ONLY else np.ones(len(X_ch), dtype=bool)
            X_score = X_ch[score_mask]
            overall, feat_mse = reconstruction_errors(model, X_score)
            train_mask_s = train_mask[score_mask]
            val_mask_s = val_mask[score_mask]
            unseen_mask_s = unseen_mask[score_mask]
            thr = float(np.percentile(overall[train_mask_s], THRESHOLD_PERCENTILE))
            thresholds[ch] = thr
            print(f"  {ch} threshold P{THRESHOLD_PERCENTILE:g} train(non-feed) = {thr:.6f}")

            sig = feat_mse[:, FEAT_NAMES.index("signal")]
            res = pd.DataFrame(
                {
                    "time": t_ch[score_mask],
                    "start_row_index": start_ch[score_mask],
                    "channel": ch,
                    "tank": tank,
                    "recon_mse": overall,
                    "signal_mse": sig,
                    "is_feeding_window": (~nf_win[score_mask]).astype(np.float32),
                    "split": np.where(
                        train_mask_s,
                        "train",
                        np.where(val_mask_s, "val", np.where(unseen_mask_s, "unseen", "other")),
                    ),
                }
            )
            results_by_ch[ch] = res

            print(f"  Scores (signal MSE, {ch}, non-feeding only={SCORE_NON_FEEDING_ONLY}):")
            for name in ("train", "val", "unseen"):
                m = res["split"] == name
                vals = res.loc[m, "signal_mse"].to_numpy()
                if len(vals) == 0:
                    print(f"    {name:6s} n=0")
                    continue
                print(f"    {name:6s} n={len(vals):,} | signal MSE={vals.mean():.6f}")
            sick_m = (res["time"] >= SICK_AFTER).to_numpy()
            if sick_m.any():
                print(
                    f"    sick  n={int(sick_m.sum()):,} | "
                    f"signal MSE={res.loc[sick_m, 'signal_mse'].mean():.6f} (time >= {SICK_AFTER})"
                )

    save_artifacts(
        ARTIFACT_DIR,
        models,
        scalers,
        thresholds,
        results_by_ch,
        meta={
            "HEALTHY_BEFORE": str(HEALTHY_BEFORE),
            "SICK_AFTER": str(SICK_AFTER),
            "SEQ_LEN": SEQ_LEN,
            "STRIDE": STRIDE,
            "THRESHOLD_PERCENTILE": THRESHOLD_PERCENTILE,
            "LSTM_HIDDEN_1": LSTM_HIDDEN_1,
            "LSTM_HIDDEN_2": LSTM_HIDDEN_2,
            "TRAIN_NON_FEEDING_ONLY": TRAIN_NON_FEEDING_ONLY,
            "SCORE_NON_FEEDING_ONLY": SCORE_NON_FEEDING_ONLY,
            "SCORE_TANKS": SCORE_TANKS,
            "TANK_CHANNELS": TANK_CHANNELS,
            "t_train_end": str(t_train_end),
            "t_val_end": str(t_val_end),
        },
    )

# ---------------------------------------------------------------------------
# Plots from saved (or freshly trained) results
# ---------------------------------------------------------------------------
# Recompute threshold percentile from saved train recon MSE (no retrain needed)
plot_thresholds = thresholds_from_results(results_by_ch, THRESHOLD_PERCENTILE, split="train")
print(
    f"\n=== Plot {PLOT_CHANNELS}: daily excess AUC @ P{THRESHOLD_PERCENTILE:g} "
    f"(recomputed from saved train scores) ==="
)
for ch in PLOT_CHANNELS:
    saved = thresholds.get(ch, float("nan"))
    print(
        f"  {ch}: P{THRESHOLD_PERCENTILE:g} thr={plot_thresholds[ch]:.6f} "
        f"(saved artifact thr was {saved:.6f})"
    )

plot_results = results_for_plot(results_by_ch)
for tank in SCORE_TANKS:
    chs = [ch for ch in TANK_CHANNELS[tank] if ch in PLOT_CHANNELS]
    if not chs:
        continue
    n_anom = sum(int((plot_results[ch]["recon_mse"] > plot_thresholds[ch]).sum()) for ch in chs)
    n_win = sum(len(plot_results[ch]) for ch in chs)
    print(
        f"  tank{tank} {chs}: windows={n_win:,} | "
        f"anomalies={n_anom:,} ({100.0 * n_anom / max(n_win, 1):.2f}%) | "
        f"thrs={[round(plot_thresholds[ch], 4) for ch in chs]}"
    )

# Resolve train-end for blue "trained-on" background (from meta when PLOT_ONLY)
if PLOT_ONLY:
    plot_train_end = pd.Timestamp(meta.get("t_train_end", HEALTHY_BEFORE))
else:
    plot_train_end = t_train_end

plot_all_channels_excess_auc(
    plot_results,
    plot_thresholds,
    tank_channels_plot,
    healthy_before=HEALTHY_BEFORE,
    sick_after=SICK_AFTER,
    plot_channels=PLOT_CHANNELS,
    train_end=plot_train_end,
)

plot_recon_error_integral(
    plot_results,
    plot_thresholds,
    healthy_before=HEALTHY_BEFORE,
    sick_after=SICK_AFTER,
    plot_channels=PLOT_CHANNELS,
    train_end=plot_train_end,
)

# Always export reconstruction errors CSV (also when PLOT_ONLY loads existing artifacts)
if PLOT_ONLY:
    save_reconstruction_errors(ARTIFACT_DIR, plot_results)

print("\nDone.")
print(f"PLOT_ONLY={PLOT_ONLY} | artifacts: {ARTIFACT_DIR} | plot thr=P{THRESHOLD_PERCENTILE:g}")
