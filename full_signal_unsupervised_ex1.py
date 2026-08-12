"""
LSTM Autoencoder on precomputed ex1_features.parquet (from ex1.py).

Does NOT compute feeding / time features — expects columns already present:
  channel, signal, time_since_feeding, sin_time, cos_time, is_feeding, time
Train/val on NON-feeding windows only (is_feeding == 0 for every step in the window).
Train period = first TRAIN_DAYS calendar days; save under artifacts/ex1.
Set PLOT_ONLY=True to load artifacts and plot recon MSE (blue train band) without retraining.
Set PLOT_SIGNAL_ONLY=True to plot raw non-feeding signal only.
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

DATA_PATH = r"C:\Users\dror\Projects\EarlyDetection\ex1_features.parquet"
ARTIFACT_DIR = Path(r"C:\Users\dror\Projects\EarlyDetection\artifacts\ex1")

# PLOT_SIGNAL_ONLY: raw non-feeding signal only (no AE plot)
# PLOT_ONLY: load artifacts/ex1 and plot recon MSE (incl. train band), no retrain
PLOT_SIGNAL_ONLY = False
PLOT_ONLY = True
SAVE_ARTIFACTS = True
FEATURE_PLOT_STRIDE = 1

TANK_CHANNELS = {
    1: ["Ch1", "Ch2"],
    2: ["Ch3", "Ch4"],
    3: ["Ch5", "Ch6"],
}
SCORE_TANKS = [1, 2, 3]

# Train on the first N calendar days present in the data; rest is unseen.
TRAIN_DAYS = 5
SICK_AFTER = pd.Timestamp("2024-11-10")  # plot marker only (ex1 window ends ~2024-11-13)
# HEALTHY_BEFORE is set after load from first TRAIN_DAYS (plot cutoff).
# -------------------------------------------------------

SEQ_LEN = 256         # ~25.6 min at 6 s sampling
STRIDE = 10           # ~1 min between windows
N_FEATURES = 5        # signal + time_since_feeding + sin_time + cos_time + is_feeding
FEAT_NAMES = ["signal", "time_since_feeding", "sin_time", "cos_time", "is_feeding"]
IS_FEEDING_FEAT = FEAT_NAMES.index("is_feeding")
TRAIN_NON_FEEDING_ONLY = True  # train/val only on windows with is_feeding == 0 everywhere
# Also score/plot/export only non-feeding windows (same domain as training)
SCORE_NON_FEEDING_ONLY = True
# Widen each is_feeding==1 region by this many minutes on both sides
IS_FEEDING_PAD_MIN = 15
EPOCHS = 600
PATIENCE = 400
BATCH_SIZE = 128
LR = 1e-3
RANDOM_STATE = 42
THRESHOLD_PERCENTILE = 0  # used for excess-AUC plot; recomputed from train scores
HIST_BINS = 60
# Sliding window for excess AUC time series (pandas offset alias, e.g. "6h", "24h", "1D")
EXCESS_SLIDING_WINDOW = "6h"
# Channels to show on the excess-AUC plot (one per tank)
PLOT_CHANNELS = ["Ch1", "Ch3", "Ch5"]
# Rolling mean over daily excess AUC points
ROLLING_DAYS = 3

DEVICE: torch.device | None = None
np.random.seed(RANDOM_STATE)


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required — torch.cuda.is_available() is False (no CPU fallback).")
    torch.manual_seed(RANDOM_STATE)
    torch.cuda.manual_seed_all(RANDOM_STATE)
    return torch.device("cuda")


class LSTMAutoencoder(nn.Module):
    """
    Keras-style seq2seq AE (multivariate):
      LSTM(64) -> LSTM(32) -> RepeatVector(T) -> LSTM(32) -> LSTM(64) -> Dense(F)
    """

    def __init__(self, seq_len: int, n_features: int = N_FEATURES):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.enc1 = nn.LSTM(n_features, 64, batch_first=True)
        self.enc2 = nn.LSTM(64, 32, batch_first=True)
        self.dec1 = nn.LSTM(32, 32, batch_first=True)
        self.dec2 = nn.LSTM(32, 64, batch_first=True)
        self.out = nn.Linear(64, n_features)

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


def first_n_days_train_val_ends(
    times: pd.Series,
    n_days: int = TRAIN_DAYS,
    val_frac: float = 0.15,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """
    Use the first n_days calendar days present in `times` as the train/val period.
    Hold out the last val_frac of that period for early-stopping val; rest is train.
    Returns (t_train_end, t_val_end, healthy_before) where healthy_before is the
    start of the first day after the n-day window (exclusive cutoff for unseen).
    """
    days = pd.Index(sorted(pd.to_datetime(times).dt.normalize().unique()))
    if len(days) < n_days:
        raise ValueError(f"Need at least {n_days} calendar days, found {len(days)}")
    train_days = days[:n_days]
    healthy_before = train_days[-1] + pd.Timedelta(days=1)
    healthy = (
        times[times.dt.normalize().isin(train_days)]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    if len(healthy) < 10:
        raise ValueError("Not enough samples in first train days for train/val split")
    n_train = max(1, int(round((1.0 - val_frac) * len(healthy))))
    n_train = min(n_train, len(healthy) - 1)
    t_train_end = healthy.iloc[n_train - 1]
    t_val_end = healthy.iloc[-1]
    return t_train_end, t_val_end, pd.Timestamp(healthy_before)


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


def build_feat_mat(long: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    """Scale continuous cols from precomputed parquet; keep is_feeding as-is (0/1)."""
    cont_cols = ["signal", "time_since_feeding", "sin_time", "cos_time"]
    cont_scaled = scaler.transform(long[cont_cols].to_numpy(dtype=float))
    return np.column_stack([cont_scaled, long["is_feeding"].to_numpy(dtype=np.float32)])


def window_is_non_feeding(X: np.ndarray) -> np.ndarray:
    """True for windows where is_feeding is 0 at every timestep."""
    return X[:, :, IS_FEEDING_FEAT].max(axis=1) <= 0.0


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
        ckpt = {
            "state_dict": model.state_dict(),
            "seq_len": model.seq_len,
            "n_features": model.n_features,
            "feat_names": FEAT_NAMES,
            "channel": ch,
        }
        torch.save(ckpt, artifact_dir / "models" / f"{ch}.pt")
    for ch, scaler in scalers.items():
        with open(artifact_dir / "scalers" / f"{ch}.pkl", "wb") as f:
            pickle.dump(scaler, f)

    with open(artifact_dir / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)

    results = pd.concat(results_by_ch.values(), ignore_index=True)
    results.to_parquet(artifact_dir / "results.parquet", index=False)
    # Explicit reconstruction-error export for later analysis
    recon_cols = [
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
    recon = results[recon_cols].copy()
    recon.to_parquet(artifact_dir / "reconstruction_errors_ex1.parquet", index=False)
    recon.to_csv(artifact_dir / "reconstruction_errors_ex1.csv", index=False)

    with open(artifact_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"Saved artifacts -> {artifact_dir}")
    print(f"  models: {[f'models/{ch}.pt' for ch in sorted(models)]}")
    print(f"  recon errors: reconstruction_errors.csv/.parquet | rows={len(results):,}")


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
        model = LSTMAutoencoder(int(ckpt["seq_len"]), int(ckpt["n_features"])).to(DEVICE)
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


def expand_is_feeding(long: pd.DataFrame, pad_min: float = IS_FEEDING_PAD_MIN) -> pd.DataFrame:
    """Set is_feeding=1 for any sample within ±pad_min of an existing feeding sample (per channel)."""
    if pad_min <= 0:
        return long
    out = long["is_feeding"].to_numpy(dtype=np.float32).copy()
    pad_s = float(pad_min) * 60.0

    for _, g in long.groupby(long["channel"].astype(str), sort=False):
        idx = g.index.to_numpy()
        times = g["time"].to_numpy(dtype="datetime64[ns]")
        feed = g["is_feeding"].to_numpy(dtype=float) >= 0.5
        if not feed.any():
            continue
        f = times[feed]
        i = np.searchsorted(f, times, side="left")
        best = np.full(len(times), np.inf, dtype=np.float64)
        right = i < len(f)
        best[right] = np.minimum(
            best[right],
            np.abs((times[right] - f[i[right]]).astype("timedelta64[s]").astype(np.float64)),
        )
        left = i > 0
        best[left] = np.minimum(
            best[left],
            np.abs((times[left] - f[i[left] - 1]).astype("timedelta64[s]").astype(np.float64)),
        )
        out[idx] = np.maximum(out[idx], (best <= pad_s).astype(np.float32))

    long = long.copy()
    long["is_feeding"] = out
    return long


def plot_non_feeding_signal(
    long: pd.DataFrame,
    channels: list[str],
    stride: int = FEATURE_PLOT_STRIDE,
    sick_after: pd.Timestamp = SICK_AFTER,
) -> None:
    """Plot signal vs time for is_feeding == 0 only (one panel per channel)."""
    colors = {
        "Ch1": "tab:blue",
        "Ch2": "deepskyblue",
        "Ch3": "tab:orange",
        "Ch4": "gold",
        "Ch5": "tab:green",
        "Ch6": "limegreen",
    }
    n = len(channels)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.2 * n), sharex=True, constrained_layout=True)
    if n == 1:
        axes = [axes]

    for ax, ch in zip(axes, channels):
        sub = long.loc[
            (long["channel"].astype(str) == ch) & (long["is_feeding"].to_numpy(dtype=float) < 0.5),
            ["time", "signal"],
        ].iloc[::stride]
        if sub.empty:
            ax.set_ylabel(ch)
            continue
        ax.plot(
            sub["time"],
            sub["signal"],
            "-",
            linewidth=0.7,
            alpha=0.9,
            color=colors.get(ch, "tab:blue"),
        )
        ax.axvline(sick_after, color="red", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_ylabel(ch)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("time")
    fig.suptitle(f"Non-feeding signal only | stride={stride}", fontsize=12)
    fig.autofmt_xdate()
    plt.show()


# ---------------------------------------------------------------------------
# Load / train / plot
# ---------------------------------------------------------------------------
# Precomputed long features from ex1.py — no feeding / time feature engineering here
print(f"Loading precomputed features: {DATA_PATH}")
df = pd.read_parquet(DATA_PATH)
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values(["channel", "time"]).reset_index(drop=True)

required_cols = ["channel", "signal", "time_since_feeding", "sin_time", "cos_time", "is_feeding", "time"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise KeyError(f"Missing columns in {DATA_PATH}: {missing}")

all_score_channels = [ch for t in SCORE_TANKS for ch in TANK_CHANNELS[t]]
missing_ch = [ch for ch in all_score_channels if ch not in set(df["channel"].astype(str))]
if missing_ch:
    raise KeyError(f"Missing channels in {DATA_PATH}: {missing_ch}")

print(
    f"Feature rows: {len(df):,} | channels={sorted(df['channel'].unique())} | "
    f"{df['time'].min()} -> {df['time'].max()}"
)
n_feed_raw = int((df["is_feeding"].to_numpy(dtype=float) >= 0.5).sum())
print(f"is_feeding ones (from parquet)={n_feed_raw:,} / {len(df):,}")
if IS_FEEDING_PAD_MIN > 0:
    df = expand_is_feeding(df, IS_FEEDING_PAD_MIN)
    n_feed_pad = int((df["is_feeding"].to_numpy(dtype=float) >= 0.5).sum())
    print(
        f"is_feeding ones after ±{IS_FEEDING_PAD_MIN:g} min pad={n_feed_pad:,} / {len(df):,} "
        f"(+{n_feed_pad - n_feed_raw:,})"
    )

if PLOT_SIGNAL_ONLY:
    print("PLOT_SIGNAL_ONLY=True — plotting non-feeding signal, skipping train/AE plot.")
    plot_non_feeding_signal(df, channels=all_score_channels)
    print("Done.")
    raise SystemExit(0)

tank_channels_plot = {t: TANK_CHANNELS[t] for t in SCORE_TANKS}
DEVICE = _require_cuda()
print(f"Device: {DEVICE} | GPU: {torch.cuda.get_device_name(0)}")
print(
    f"Config: LSTM(64)->LSTM(32)->Repeat->LSTM(32)->LSTM(64) | "
    f"SEQ_LEN={SEQ_LEN} ({SEQ_LEN * 6 / 60:.1f} min) | STRIDE={STRIDE} (~{STRIDE * 6 / 60:.1f} min) | "
    f"EPOCHS={EPOCHS} | PATIENCE={PATIENCE} | features={FEAT_NAMES} | "
    f"tanks={SCORE_TANKS} | TRAIN_DAYS={TRAIN_DAYS} | PLOT_ONLY={PLOT_ONLY}"
)

if PLOT_ONLY:
    models, scalers, thresholds, results_by_ch, meta = load_artifacts(ARTIFACT_DIR)
    HEALTHY_BEFORE = pd.Timestamp(meta.get("HEALTHY_BEFORE", SICK_AFTER))
    t_train_end = pd.Timestamp(meta.get("t_train_end", HEALTHY_BEFORE))
    t_val_end = pd.Timestamp(meta.get("t_val_end", HEALTHY_BEFORE))
    print(
        f"PLOT_ONLY: train <= {t_train_end} | val end {t_val_end} | "
        f"unseen >= {HEALTHY_BEFORE} | sick marker >= {SICK_AFTER}"
    )
else:
    t_train_end, t_val_end, HEALTHY_BEFORE = first_n_days_train_val_ends(df["time"], TRAIN_DAYS)
    print(
        f"Train on first {TRAIN_DAYS} calendar days | features={FEAT_NAMES}: "
        f"train <= {t_train_end} | val ({t_train_end} , {t_val_end}] | "
        f"unseen >= {HEALTHY_BEFORE} | sick marker >= {SICK_AFTER}"
    )

    cont_cols = ["signal", "time_since_feeding", "sin_time", "cos_time"]
    models: dict[str, LSTMAutoencoder] = {}
    scalers: dict[str, StandardScaler] = {}
    thresholds: dict[str, float] = {}
    results_by_ch: dict[str, pd.DataFrame] = {}

    for tank in SCORE_TANKS:
        channels = TANK_CHANNELS[tank]
        print(f"\n######## Tank{tank} {channels} ########")
        for ch in channels:
            print(f"\n=== Channel {ch} (own scaler + AE, non-feeding train/val) ===")
            ch_df = df.loc[df["channel"].astype(str) == ch].reset_index(drop=True)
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
            else:
                print(f"    sick  n=0 (no samples with time >= {SICK_AFTER})")

    if SAVE_ARTIFACTS:
        save_artifacts(
            ARTIFACT_DIR,
            models,
            scalers,
            thresholds,
            results_by_ch,
            meta={
                "run": "ex1",
                "DATA_PATH": DATA_PATH,
                "TRAIN_DAYS": TRAIN_DAYS,
                "TRAIN_NON_FEEDING_ONLY": TRAIN_NON_FEEDING_ONLY,
                "SCORE_NON_FEEDING_ONLY": SCORE_NON_FEEDING_ONLY,
                "HEALTHY_BEFORE": str(HEALTHY_BEFORE),
                "SICK_AFTER": str(SICK_AFTER),
                "SEQ_LEN": SEQ_LEN,
                "STRIDE": STRIDE,
                "N_FEATURES": N_FEATURES,
                "FEAT_NAMES": FEAT_NAMES,
                "THRESHOLD_PERCENTILE": THRESHOLD_PERCENTILE,
                "SCORE_TANKS": SCORE_TANKS,
                "TANK_CHANNELS": TANK_CHANNELS,
                "t_train_end": str(t_train_end),
                "t_val_end": str(t_val_end),
            },
        )
    else:
        print("\nSkipping artifact save.")

# ---------------------------------------------------------------------------
# Plots (shared for train + PLOT_ONLY)
# ---------------------------------------------------------------------------
plot_thresholds = thresholds_from_results(results_by_ch, THRESHOLD_PERCENTILE, split="train")
print(
    f"\n=== Plot {PLOT_CHANNELS}: daily excess AUC @ P{THRESHOLD_PERCENTILE:g} "
    f"(from train scores) ==="
)
for ch_plot in PLOT_CHANNELS:
    print(f"  {ch_plot}: P{THRESHOLD_PERCENTILE:g} thr={plot_thresholds[ch_plot]:.6f}")

plot_results = results_for_plot(results_by_ch)
for tank in SCORE_TANKS:
    chs = [c for c in TANK_CHANNELS[tank] if c in PLOT_CHANNELS]
    if not chs:
        continue
    n_anom = sum(int((plot_results[c]["recon_mse"] > plot_thresholds[c]).sum()) for c in chs)
    n_win = sum(len(plot_results[c]) for c in chs)
    print(
        f"  tank{tank} {chs}: windows={n_win:,} | "
        f"anomalies={n_anom:,} ({100.0 * n_anom / max(n_win, 1):.2f}%) | "
        f"thrs={[round(plot_thresholds[c], 4) for c in chs]}"
    )

plot_all_channels_excess_auc(
    plot_results,
    plot_thresholds,
    tank_channels_plot,
    healthy_before=HEALTHY_BEFORE,
    sick_after=SICK_AFTER,
    plot_channels=PLOT_CHANNELS,
    train_end=t_train_end,
)

print("\nDone.")
print(
    f"PLOT_ONLY={PLOT_ONLY} | data={DATA_PATH} | features={FEAT_NAMES} | "
    f"TRAIN_DAYS={TRAIN_DAYS} | artifacts={ARTIFACT_DIR}"
)
