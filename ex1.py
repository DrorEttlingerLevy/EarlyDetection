"""
Build per-channel feature tables for ex1 training.

Input parquet columns: Ch1..Ch6, time
Feeding peaks: ex1_detected_signal_peaks.csv with columns channel, time, signal
  (e.g. Ch1, 2024-10-30 17:21:36, 131.0)

Output long DF columns (ready for full_signal_unsupervised_ex1.py):
  channel, signal, time_since_feeding, sin_time, cos_time, is_feeding, time
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIGNAL_PATH = Path(r"C:\Users\dror\Projects\AquaHealthAI\data\sliding_windows\ex1.parquet")
FEEDING_PATH = Path(r"C:\Users\dror\Projects\EarlyDetection\ex1_detected_signal_peaks.csv")
OUT_PATH = Path(r"C:\Users\dror\Projects\EarlyDetection\ex1_features.parquet")
OUT_CSV_PATH = Path(r"C:\Users\dror\Projects\EarlyDetection\ex1_features.csv")

FEAT_NAMES = ["signal", "time_since_feeding", "sin_time", "cos_time", "is_feeding"]
CHANNEL_COLS = [f"Ch{i}" for i in range(1, 7)]  # Ch1..Ch6 in signal parquet
FEEDING_HALF_WINDOW_MIN = 50
MINUTES_PER_DAY = 24 * 60
PLOT_STRIDE = 10  # plot every Nth sample (~1 min at 6 s sampling)


def load_feeding_times(path: Path) -> dict[str, pd.DatetimeIndex]:
    """Map 'Ch1'..'ChN' -> sorted feeding timestamps from detected peaks CSV."""
    peaks = pd.read_csv(path)
    need = ["channel", "time"]
    missing = [c for c in need if c not in peaks.columns]
    if missing:
        raise KeyError(f"Missing columns in {path}: {missing}")

    peaks = peaks[need].dropna().copy()
    peaks["channel"] = peaks["channel"].astype(str).str.strip()
    peaks["time"] = pd.to_datetime(peaks["time"])

    out: dict[str, pd.DatetimeIndex] = {}
    for ch, g in peaks.groupby("channel", sort=False):
        out[str(ch)] = pd.DatetimeIndex(g["time"].sort_values().unique())
    return out


def minutes_since_midnight(times: pd.Series) -> np.ndarray:
    return (
        times.dt.hour.to_numpy(dtype=np.float64) * 60.0
        + times.dt.minute.to_numpy(dtype=np.float64)
        + times.dt.second.to_numpy(dtype=np.float64) / 60.0
    )


def is_feeding_flag(times: pd.Series, feed_times: pd.DatetimeIndex, half_window_min: float) -> np.ndarray:
    """1 if within ±half_window_min of any real feeding peak (vectorized)."""
    if len(feed_times) == 0:
        return np.zeros(len(times), dtype=np.float32)

    t = times.to_numpy(dtype="datetime64[ns]")
    f = feed_times.to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(f, t, side="left")

    best = np.full(len(t), np.inf, dtype=np.float64)
    # distance to next feed
    right = idx < len(f)
    best[right] = np.minimum(
        best[right],
        np.abs((t[right] - f[idx[right]]).astype("timedelta64[s]").astype(np.float64)) / 60.0,
    )
    # distance to previous feed
    left = idx > 0
    best[left] = np.minimum(
        best[left],
        np.abs((t[left] - f[idx[left] - 1]).astype("timedelta64[s]").astype(np.float64)) / 60.0,
    )
    return (best <= half_window_min).astype(np.float32)


def time_since_feeding_min(times: pd.Series, feed_times: pd.DatetimeIndex) -> np.ndarray:
    """Minutes since previous feeding peak; NaN before the first feed."""
    out = np.full(len(times), np.nan, dtype=np.float64)
    if len(feed_times) == 0:
        return out

    t = times.to_numpy(dtype="datetime64[ns]")
    f = feed_times.to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(f, t, side="right") - 1
    valid = idx >= 0
    out[valid] = (t[valid] - f[idx[valid]]).astype("timedelta64[s]").astype(np.float64) / 60.0
    return out


def build_channel_features(
    wide: pd.DataFrame,
    channel: str,
    feed_times: pd.DatetimeIndex,
) -> pd.DataFrame:
    times = wide["time"]
    minutes = minutes_since_midnight(times)
    return pd.DataFrame(
        {
            "channel": channel,
            "signal": wide[channel].astype(float).to_numpy(),
            "time_since_feeding": time_since_feeding_min(times, feed_times),
            "sin_time": np.sin(2 * np.pi * minutes / MINUTES_PER_DAY),
            "cos_time": np.cos(2 * np.pi * minutes / MINUTES_PER_DAY),
            "is_feeding": is_feeding_flag(times, feed_times, FEEDING_HALF_WINDOW_MIN),
            "time": times.to_numpy(),
        }
    )


def plot_all_features(
    df: pd.DataFrame,
    feeds_by_ch: dict[str, pd.DatetimeIndex],
    stride: int = PLOT_STRIDE,
) -> None:
    """One stacked subplot per feature; all channels overlaid vs time."""
    channels = list(dict.fromkeys(df["channel"].astype(str).tolist()))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(channels), 1)))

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
        for i, ch in enumerate(channels):
            sub = df.loc[df["channel"] == ch, ["time", feat]].iloc[::stride]
            ax.plot(
                sub["time"],
                sub[feat],
                "-",
                linewidth=0.7,
                alpha=0.85,
                color=colors[i],
                label=ch,
            )
            # Mark detected feeding peaks on signal / is_feeding panels
            if feat in ("signal", "is_feeding") and ch in feeds_by_ch:
                peaks = feeds_by_ch[ch]
                t_min, t_max = sub["time"].min(), sub["time"].max()
                peaks = peaks[(peaks >= t_min) & (peaks <= t_max)]
                if len(peaks):
                    # snap peak markers to nearest feature value on this channel
                    ch_full = df.loc[df["channel"] == ch, ["time", feat]]
                    idx = np.searchsorted(ch_full["time"].to_numpy(), peaks.to_numpy())
                    idx = np.clip(idx, 0, len(ch_full) - 1)
                    y = ch_full[feat].to_numpy()[idx]
                    ax.scatter(
                        peaks,
                        y,
                        s=18,
                        color=colors[i],
                        edgecolors="k",
                        linewidths=0.3,
                        zorder=5,
                        label=None,
                    )
        ax.set_ylabel(feat)
        ax.grid(True, alpha=0.3)
        if feat == FEAT_NAMES[0]:
            ax.legend(loc="upper right", fontsize=8, ncol=min(len(channels), 5))

    axes[-1].set_xlabel("time")
    fig.suptitle(
        f"ex1 features (stride={stride}) | channels={', '.join(channels)}",
        fontsize=12,
    )
    fig.autofmt_xdate()
    plt.show()


def main() -> None:
    print(f"Loading signals: {SIGNAL_PATH}")
    wide = pd.read_parquet(SIGNAL_PATH)
    wide["time"] = pd.to_datetime(wide["time"])
    wide = wide.sort_values("time").reset_index(drop=True)

    missing_ch = [c for c in CHANNEL_COLS if c not in wide.columns]
    if missing_ch:
        raise KeyError(f"Missing channel columns in parquet: {missing_ch}")
    if "time" not in wide.columns:
        raise KeyError("Missing 'time' column in parquet")

    print(f"Wide rows: {len(wide):,} | {wide['time'].min()} -> {wide['time'].max()}")
    print(f"Channels: {CHANNEL_COLS}")

    print(f"Loading feeding peaks: {FEEDING_PATH}")
    feeds_by_ch = load_feeding_times(FEEDING_PATH)
    channels = [ch for ch in CHANNEL_COLS if ch in wide.columns]
    if not channels:
        raise RuntimeError("No channel columns found in signal parquet")

    # Fallback for channels missing from peaks CSV (e.g. Ch6): use union of all peaks
    all_peak_times = pd.DatetimeIndex([])
    if feeds_by_ch:
        all_peak_times = pd.DatetimeIndex(
            sorted({t for times in feeds_by_ch.values() for t in times})
        )

    resolved_feeds: dict[str, pd.DatetimeIndex] = {}
    for ch in channels:
        if ch in feeds_by_ch and len(feeds_by_ch[ch]) > 0:
            resolved_feeds[ch] = feeds_by_ch[ch]
            src = "own peaks"
        elif len(all_peak_times) > 0:
            resolved_feeds[ch] = all_peak_times
            src = "fallback=union of other channels' peaks"
        else:
            raise RuntimeError(f"No feeding peaks available for {ch}")
        print(
            f"  {ch}: {len(resolved_feeds[ch])} feeding peaks ({src}) | "
            f"first={resolved_feeds[ch][0]} last={resolved_feeds[ch][-1]}"
        )

    parts = []
    for ch in channels:
        parts.append(build_channel_features(wide, ch, resolved_feeds[ch]))

    df = pd.concat(parts, ignore_index=True)
    df["channel"] = pd.Categorical(df["channel"], categories=channels, ordered=True)
    df = df.sort_values(["channel", "time"]).reset_index(drop=True)
    df["channel"] = df["channel"].astype(str)

    # Drop rows with no previous feeding (time_since_feeding NaN) — cannot train on them
    n_before = len(df)
    df = df.dropna(subset=["time_since_feeding"]).reset_index(drop=True)
    print(f"Dropped {n_before - len(df):,} rows with no prior feeding event")

    print("\n=== Feature DF ===")
    print(f"shape: {df.shape}")
    print(f"columns: {df.columns.tolist()}")
    print(f"channels: {sorted(df['channel'].unique())}")
    print(f"time range: {df['time'].min()} -> {df['time'].max()}")
    print("\nhead:")
    print(df.head(10).to_string(index=False))
    print("\nper-channel summary:")
    summary = (
        df.groupby("channel", sort=False)
        .agg(
            n=("signal", "size"),
            signal_mean=("signal", "mean"),
            feed_ones=("is_feeding", "sum"),
            tsf_mean=("time_since_feeding", "mean"),
            t_min=("time", "min"),
            t_max=("time", "max"),
        )
        .reset_index()
    )
    print(summary.to_string(index=False))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    df.to_csv(OUT_CSV_PATH, index=False)
    print(f"\nSaved -> {OUT_PATH}")
    print(f"Saved -> {OUT_CSV_PATH}")

    print("\nPlotting all features...")
    plot_all_features(df, resolved_feeds)


if __name__ == "__main__":
    main()
