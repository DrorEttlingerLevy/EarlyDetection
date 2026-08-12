"""
Compare reconstruction errors: ex1 vs full_signal_ae (ex2).

ex1 channel labels are offset: Ch1==real Ch0, ..., Ch6==real Ch5.
Integrals / timelines are computed separately per run (different calendars).
Only NOT-feeding windows; large time gaps (missing data / skipped feeding) do NOT
contribute to the integral.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EX1_ERR_PATH = Path(
    r"C:\Users\dror\Projects\EarlyDetection\artifacts\ex1\ex1_reconstruction_errors.csv"
)
EX2_ERR_PATH = Path(
    r"C:\Users\dror\Projects\EarlyDetection\artifacts\full_signal_ae\reconstruction_errors.csv"
)
EX1_FEAT_PATH = Path(r"C:\Users\dror\Projects\EarlyDetection\ex1_features.parquet")
EX2_DATA_PATH = Path(r"C:\Users\dror\Projects\EarlyDetection\data\combined.parquet")

EX2_CH_TO_FEED_COL = {
    "Ch0": "is_feeding_tank1",
    "Ch1": "is_feeding_tank1",
    "Ch2": "is_feeding_tank2",
    "Ch3": "is_feeding_tank2",
    "Ch4": "is_feeding_tank3",
    "Ch5": "is_feeding_tank3",
}

PLOT_STRIDE = 5
# Nominal window spacing is STRIDE*6s ≈ 60s; gaps larger than this are treated as breaks
# (missing data or skipped feeding blocks) and do not add area to the integral.
MAX_INTEGRAL_GAP_MIN = 5.0


def remap_ex1_channel(ch: str) -> str:
    """ex1 Ch1->Ch0, Ch2->Ch1, ..., Ch6->Ch5."""
    s = str(ch).strip()
    if not s.startswith("Ch"):
        return s
    n = int(s.replace("Ch", ""))
    return f"Ch{n - 1}"


def channel_sort_key(ch: str) -> int:
    return int(str(ch).replace("Ch", ""))


def load_errors(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    df["channel"] = df["channel"].astype(str)
    df["run"] = label
    print(f"{label}: {len(df):,} rows | {df['time'].min()} -> {df['time'].max()}")
    print(f"  channels (file)={sorted(df['channel'].unique())}")
    return df


def attach_is_feeding_ex1(err: pd.DataFrame, feat_path: Path) -> pd.DataFrame:
    feat = pd.read_parquet(feat_path, columns=["channel", "time", "is_feeding"])
    feat["time"] = pd.to_datetime(feat["time"])
    feat["channel"] = feat["channel"].astype(str)
    feat = feat.sort_values(["channel", "time"]).reset_index(drop=True)

    parts = []
    for ch, g in err.groupby("channel", sort=False):
        f = feat.loc[feat["channel"] == ch, ["time", "is_feeding"]].sort_values("time")
        g = g.sort_values("time")
        merged = pd.merge_asof(
            g,
            f,
            on="time",
            direction="nearest",
            tolerance=pd.Timedelta("30s"),
        )
        parts.append(merged)
    out = pd.concat(parts, ignore_index=True)
    missing = int(out["is_feeding"].isna().sum())
    if missing:
        print(f"  ex1: {missing:,} windows without nearest is_feeding match")
    out["is_feeding"] = out["is_feeding"].fillna(0).astype(np.float32)
    return out


def attach_is_feeding_ex2(err: pd.DataFrame, data_path: Path) -> pd.DataFrame:
    wide = pd.read_parquet(data_path)
    wide["time"] = pd.to_datetime(wide["time"])
    need = ["time", *sorted(set(EX2_CH_TO_FEED_COL.values()))]
    missing_cols = [c for c in need if c not in wide.columns]
    if missing_cols:
        raise KeyError(f"Missing columns in {data_path}: {missing_cols}")

    wide = wide[need].sort_values("time").reset_index(drop=True)
    parts = []
    for ch, g in err.groupby("channel", sort=False):
        feed_col = EX2_CH_TO_FEED_COL.get(ch)
        if feed_col is None:
            g = g.copy()
            g["is_feeding"] = 0.0
            parts.append(g)
            continue
        f = wide[["time", feed_col]].rename(columns={feed_col: "is_feeding"}).copy()
        g = g.sort_values("time")
        merged = pd.merge_asof(
            g,
            f,
            on="time",
            direction="nearest",
            tolerance=pd.Timedelta("30s"),
        )
        parts.append(merged)
    out = pd.concat(parts, ignore_index=True)
    missing = int(out["is_feeding"].isna().sum())
    if missing:
        print(f"  ex2: {missing:,} windows without nearest is_feeding match")
    out["is_feeding"] = out["is_feeding"].fillna(0).astype(np.float32)
    return out


def _integral_skip_gaps(
    times: pd.Series,
    values: np.ndarray,
    max_gap_min: float = MAX_INTEGRAL_GAP_MIN,
) -> tuple[float, float, int]:
    """
    Trapezoid integral of values vs time, skipping intervals longer than max_gap_min.
    Returns (integral_mse_days, integrated_span_days, n_gaps_skipped).
    """
    if len(values) < 2:
        return 0.0, 0.0, 0

    t = pd.to_datetime(times).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    dt_days = np.diff(t) / (1e9 * 86400.0)
    dt_min = dt_days * (24.0 * 60.0)
    ok = dt_min <= max_gap_min
    n_skip = int((~ok).sum())

    # trapezoid on continuous segments only
    avg = 0.5 * (values[1:] + values[:-1])
    contrib = np.where(ok, avg * dt_days, 0.0)
    integ = float(contrib.sum())
    span = float(dt_days[ok].sum())
    return integ, span, n_skip


def recon_integral_not_feeding(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Per-channel NOT-feeding recon_mse integral; large gaps contribute 0 area."""
    rows = []
    sub = df.loc[df["is_feeding"] < 0.5].copy()
    for ch, g in sub.groupby("channel", sort=False):
        g = g.sort_values("time")
        mse = g["recon_mse"].to_numpy(dtype=np.float64)
        integ, span, n_skip = _integral_skip_gaps(g["time"], mse)
        rows.append(
            {
                "run": label,
                "channel": ch,
                "n": len(g),
                "recon_mse_mean": float(mse.mean()) if len(mse) else np.nan,
                "recon_mse_integral": integ,
                "integrated_span_days": span,
                "gaps_skipped": n_skip,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["_n"] = out["channel"].str.replace("Ch", "", regex=False).astype(int)
        out = out.sort_values("_n").drop(columns="_n").reset_index(drop=True)
    return out


def plot_integral_bars(i1: pd.DataFrame, i2: pd.DataFrame, out_dir: Path) -> None:
    """Bar compare of per-run integrals (not a shared timeline)."""
    integ = pd.concat([i1, i2], ignore_index=True)
    print("\n=== NOT-feeding recon_mse integral (gaps skipped) ===", flush=True)
    print(integ.to_string(index=False), flush=True)
    integ.to_csv(out_dir / "recon_mse_integral_not_feeding.csv", index=False)

    overlap = sorted(set(i1["channel"]) & set(i2["channel"]), key=channel_sort_key)
    if not overlap:
        print("No overlapping channels for bar plot.", flush=True)
        return

    a = i1.set_index("channel").loc[overlap, "recon_mse_integral"]
    b = i2.set_index("channel").loc[overlap, "recon_mse_integral"]
    x = np.arange(len(overlap))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    ax.bar(x - w / 2, a.to_numpy(), width=w, label="ex1", color="tab:blue")
    ax.bar(x + w / 2, b.to_numpy(), width=w, label="ex2", color="tab:orange")
    ax.set_xticks(x)
    ax.set_xticklabels(overlap)
    ax.set_ylabel("recon_mse integral (MSE · days)")
    ax.set_xlabel("channel")
    ax.set_title(
        f"NOT-feeding recon_mse integral (gaps > {MAX_INTEGRAL_GAP_MIN:g} min skipped)"
    )
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    path = out_dir / "recon_mse_integral_not_feeding.png"
    fig.savefig(path, dpi=140)
    print(f"Saved plot -> {path}", flush=True)
    plt.show()
    plt.close(fig)


def plot_not_feeding_timeline(df: pd.DataFrame, label: str, out_dir: Path) -> None:
    """Own calendar timeline per run (NOT feeding only); breaks shown as gaps."""
    channels = sorted(df["channel"].unique(), key=channel_sort_key)
    n = len(channels)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.3 * n), sharex=False, constrained_layout=True)
    if n == 1:
        axes = [axes]

    color = "tab:blue" if label == "ex1" else "tab:orange"
    for ax, ch in zip(axes, channels):
        sub = (
            df.loc[(df["channel"] == ch) & (df["is_feeding"] < 0.5)]
            .sort_values("time")
            .copy()
        )
        if sub.empty:
            ax.set_title(f"{label} | {ch}: no not-feeding rows")
            continue

        # Split into continuous segments so missing-data jumps are not drawn as lines
        t = sub["time"].to_numpy()
        y = sub["recon_mse"].to_numpy(dtype=float)
        dt_min = np.diff(t.astype("datetime64[ns]").astype(np.int64)) / (1e9 * 60.0)
        breaks = np.where(dt_min > MAX_INTEGRAL_GAP_MIN)[0] + 1
        starts = np.r_[0, breaks]
        ends = np.r_[breaks, len(sub)]

        for s, e in zip(starts, ends):
            seg = sub.iloc[s:e:PLOT_STRIDE]
            ax.plot(seg["time"], seg["recon_mse"], lw=0.85, color=color)

        y_lo = float(np.nanpercentile(y, 0))
        y_hi = float(np.nanmax(y))
        if not np.isfinite(y_hi) or y_hi <= y_lo:
            y_hi = y_lo + 1e-6
        ax.set_ylim(y_lo, y_hi)
        ax.set_ylabel(f"{ch}\nrecon_mse")
        ax.set_title(f"{label} | {ch} | NOT feeding (gaps not connected)")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("time")
    fig.suptitle(f"{label} — NOT-feeding recon_mse (own timeline)")
    fig.autofmt_xdate()
    path = out_dir / f"{label}_recon_mse_not_feeding_timeline.png"
    fig.savefig(path, dpi=140)
    print(f"Saved plot -> {path}", flush=True)
    plt.show()
    plt.close(fig)


def main() -> None:
    out_dir = Path(r"C:\Users\dror\Projects\EarlyDetection\artifacts\error_compare")
    print("Loading error CSVs...", flush=True)
    df_ex1 = load_errors(EX1_ERR_PATH, "ex1")
    df_ex2 = load_errors(EX2_ERR_PATH, "ex2")

    print("\nAttaching is_feeding...", flush=True)
    df_ex1 = attach_is_feeding_ex1(df_ex1, EX1_FEAT_PATH)
    df_ex1["channel_file"] = df_ex1["channel"]
    df_ex1["channel"] = df_ex1["channel"].map(remap_ex1_channel)
    print(
        f"  ex1 remapped: {sorted(df_ex1['channel_file'].unique())} "
        f"-> {sorted(df_ex1['channel'].unique())}",
        flush=True,
    )
    df_ex2 = attach_is_feeding_ex2(df_ex2, EX2_DATA_PATH)

    for label, df in [("ex1", df_ex1), ("ex2", df_ex2)]:
        n_feed = int((df["is_feeding"] >= 0.5).sum())
        n_not = int((df["is_feeding"] < 0.5).sum())
        print(
            f"  {label}: feeding={n_feed:,} | not_feeding={n_not:,} | "
            f"channels={sorted(df['channel'].unique())}",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    df_ex1.loc[df_ex1["is_feeding"] < 0.5].to_csv(out_dir / "ex1_errors_not_feeding.csv", index=False)
    df_ex2.loc[df_ex2["is_feeding"] < 0.5].to_csv(out_dir / "ex2_errors_not_feeding.csv", index=False)

    i1 = recon_integral_not_feeding(df_ex1, "ex1")
    i2 = recon_integral_not_feeding(df_ex2, "ex2")
    plot_integral_bars(i1, i2, out_dir)

    # Separate timelines — do not overlay different calendars
    plot_not_feeding_timeline(df_ex1, "ex1", out_dir)
    plot_not_feeding_timeline(df_ex2, "ex2", out_dir)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
