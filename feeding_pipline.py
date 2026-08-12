import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb

from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from datetime import time

def extract_mountain_features(
    df_window,
    value_col="Ch1",
    time_col="time",
    plateau_threshold=0.90,
    slope_fraction=0.0,
    toe_fraction=0.05,
    ax=None
):
    y = df_window[value_col].to_numpy(dtype=float)
    y = pd.Series(y).interpolate().bfill().ffill().to_numpy()
    idx = np.arange(len(y))
    x = pd.to_datetime(df_window[time_col]).to_numpy()

    if len(y) < 5:
        return {}

    y_smooth = gaussian_filter1d(y, sigma=2)

    # Baseline
    n_base = max(3, int(0.05 * len(y)))
    baseline = min(
        np.mean(y_smooth[:n_base]),
        np.mean(y_smooth[-n_base:])
    )

    # Peak
    peak_index = int(np.argmax(y_smooth))
    peak_height = float(y[peak_index])
    amplitude = peak_height - baseline

    if amplitude <= 0:
        return {}

    half_level = baseline + 0.50 * amplitude
    plateau_level = baseline + plateau_threshold * amplitude
    toe_level = baseline + toe_fraction * amplitude

    # Plateau first (anchors the mountain core)
    rise_90 = np.where(y_smooth[: peak_index + 1] >= plateau_level)[0]
    plateau_start = int(rise_90[0]) if len(rise_90) else peak_index

    fall_90 = np.where(y_smooth[peak_index:] < plateau_level)[0]
    plateau_end = (
        peak_index + int(fall_90[0])
        if len(fall_90)
        else len(y) - 1
    )

    # Flanks: expand from dominant rise/fall slopes while slope keeps
    # the same sign, but stop at the mountain toe so baseline tails
    # are not included.
    dy = gaussian_filter1d(np.gradient(y_smooth), sigma=1.5)

    i_rise = int(np.argmax(dy[: peak_index + 1]))
    i_fall = peak_index + int(np.argmin(dy[peak_index:]))

    rise_eps = slope_fraction * dy[i_rise] if dy[i_rise] > 0 else 0.0
    fall_eps = slope_fraction * dy[i_fall] if dy[i_fall] < 0 else 0.0

    mountain_start = i_rise
    while mountain_start > 0 and dy[mountain_start - 1] > rise_eps:
        mountain_start -= 1
        if y_smooth[mountain_start] <= toe_level:
            break

    mountain_end = i_fall
    while mountain_end < len(y) - 1 and dy[mountain_end] < fall_eps:
        mountain_end += 1
        if y_smooth[mountain_end] <= toe_level:
            break

    mountain_start = min(mountain_start, plateau_start)
    mountain_end = max(mountain_end, plateau_end)

    # FWHM
    rise_50 = np.where(
        y_smooth[mountain_start:peak_index + 1] >= half_level
    )[0]

    fall_50 = np.where(
        y_smooth[peak_index:mountain_end + 1] < half_level
    )[0]

    half_start = (
        mountain_start + int(rise_50[0])
        if len(rise_50)
        else np.nan
    )

    half_end = (
        peak_index + int(fall_50[0])
        if len(fall_50)
        else np.nan
    )

    fwhm = (
        half_end - half_start
        if np.isfinite(half_start) and np.isfinite(half_end)
        else np.nan
    )

    def fit_gradient(start, end):
        if end <= start:
            return np.nan, np.nan

        section_x = idx[start:end + 1]
        section_y = y[start:end + 1]

        slope, intercept = np.polyfit(section_x, section_y, 1)
        fitted = slope * section_x + intercept

        ss_res = np.sum((section_y - fitted) ** 2)
        ss_tot = np.sum((section_y - np.mean(section_y)) ** 2)

        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        return slope, r2

    # Gradients
    rise_gradient, rise_r2 = fit_gradient(
        mountain_start, plateau_start
    )

    plateau_gradient, plateau_r2 = fit_gradient(
        plateau_start, plateau_end
    )

    plateau_rise_gradient, plateau_rise_r2 = fit_gradient(
        plateau_start, peak_index
    )

    plateau_fall_gradient, plateau_fall_r2 = fit_gradient(
        peak_index, plateau_end
    )

    fall_gradient, fall_r2 = fit_gradient(
        plateau_end, mountain_end
    )

    # Sections
    mountain_y = y[mountain_start:mountain_end + 1]
    rise_y = y[mountain_start:plateau_start + 1]
    plateau_y = y[plateau_start:plateau_end + 1]
    plateau_rise_y = y[plateau_start:peak_index + 1]
    plateau_fall_y = y[peak_index:plateau_end + 1]
    fall_y = y[plateau_end:mountain_end + 1]

    def corrected_auc(values):
        return np.trapezoid(np.maximum(values - baseline, 0))

    # AUC
    mountain_auc = corrected_auc(mountain_y)
    rise_auc = corrected_auc(rise_y)
    plateau_auc = corrected_auc(plateau_y)
    plateau_rise_auc = corrected_auc(plateau_rise_y)
    plateau_fall_auc = corrected_auc(plateau_fall_y)
    fall_auc = corrected_auc(fall_y)

    # Durations
    mountain_duration = mountain_end - mountain_start
    rise_duration = plateau_start - mountain_start
    plateau_duration = plateau_end - plateau_start
    plateau_rise_duration = peak_index - plateau_start
    plateau_fall_duration = plateau_end - peak_index
    fall_duration = mountain_end - plateau_end

    # Instantaneous gradients
    dy = np.diff(y)

    rise_dy = dy[mountain_start:plateau_start]
    plateau_dy = dy[plateau_start:plateau_end]
    plateau_rise_dy = dy[plateau_start:peak_index]
    plateau_fall_dy = dy[peak_index:plateau_end]
    fall_dy = dy[plateau_end:mountain_end]

    max_rise_gradient = (
        np.max(rise_dy) if len(rise_dy) else np.nan
    )

    max_fall_gradient = (
        np.min(fall_dy) if len(fall_dy) else np.nan
    )

    max_plateau_rise_gradient = (
        np.max(plateau_rise_dy)
        if len(plateau_rise_dy)
        else np.nan
    )

    max_plateau_fall_gradient = (
        np.min(plateau_fall_dy)
        if len(plateau_fall_dy)
        else np.nan
    )

    mean_absolute_plateau_gradient = (
        np.mean(np.abs(plateau_dy))
        if len(plateau_dy)
        else np.nan
    )

    # Plateau statistics
    plateau_mean = np.mean(plateau_y)
    plateau_std = np.std(plateau_y)
    plateau_range = np.ptp(plateau_y)

    plateau_cv = (
        plateau_std / plateau_mean
        if plateau_mean != 0
        else np.nan
    )

    plateau_rise_change = peak_height - y[plateau_start]
    plateau_fall_change = y[plateau_end] - peak_height
    plateau_total_change = y[plateau_end] - y[plateau_start]

    # Ratios
    symmetry_ratio = (
        rise_duration / fall_duration
        if fall_duration > 0
        else np.nan
    )

    rise_fall_gradient_ratio = (
        abs(rise_gradient / fall_gradient)
        if np.isfinite(fall_gradient) and fall_gradient != 0
        else np.nan
    )

    plateau_fraction = (
        plateau_duration / mountain_duration
        if mountain_duration > 0
        else np.nan
    )

    def auc_fraction(value):
        return value / mountain_auc if mountain_auc > 0 else np.nan

    features = {
        # Mountain
        "mountain_start": mountain_start,
        "mountain_end": mountain_end,
        "mountain_duration": mountain_duration,
        "baseline": baseline,
        "peak_index": peak_index,
        "peak_height": peak_height,
        "response_amplitude": amplitude,
        "FWHM": fwhm,
        "mountain_AUC": mountain_auc,
        "mean_mountain_height": (
            mountain_auc / mountain_duration
            if mountain_duration > 0
            else np.nan
        ),

        # Rise
        "rise_duration": rise_duration,
        "rise_gradient": rise_gradient,
        "rise_gradient_R2": rise_r2,
        "max_rise_gradient": max_rise_gradient,
        "rise_AUC": rise_auc,
        "rise_AUC_fraction": auc_fraction(rise_auc),

        # Plateau overview
        "plateau_start": plateau_start,
        "plateau_end": plateau_end,
        "plateau_duration": plateau_duration,
        "plateau_gradient": plateau_gradient,
        "plateau_gradient_R2": plateau_r2,
        "plateau_mean": plateau_mean,
        "plateau_std": plateau_std,
        "plateau_range": plateau_range,
        "plateau_cv": plateau_cv,
        "plateau_total_change": plateau_total_change,
        "mean_absolute_plateau_gradient":
            mean_absolute_plateau_gradient,
        "plateau_AUC": plateau_auc,
        "plateau_AUC_fraction": auc_fraction(plateau_auc),
        "plateau_fraction": plateau_fraction,

        # Plateau rise
        "plateau_rise_duration": plateau_rise_duration,
        "plateau_rise_change": plateau_rise_change,
        "plateau_rise_gradient": plateau_rise_gradient,
        "plateau_rise_gradient_R2": plateau_rise_r2,
        "max_plateau_rise_gradient":
            max_plateau_rise_gradient,
        "plateau_rise_AUC": plateau_rise_auc,

        # Plateau fall
        "plateau_fall_duration": plateau_fall_duration,
        "plateau_fall_change": plateau_fall_change,
        "plateau_fall_gradient": plateau_fall_gradient,
        "plateau_fall_gradient_R2": plateau_fall_r2,
        "max_plateau_fall_gradient":
            max_plateau_fall_gradient,
        "plateau_fall_AUC": plateau_fall_auc,

        # Fall
        "fall_duration": fall_duration,
        "fall_gradient": fall_gradient,
        "fall_gradient_R2": fall_r2,
        "max_fall_gradient": max_fall_gradient,
        "fall_AUC": fall_auc,
        "fall_AUC_fraction": auc_fraction(fall_auc),

        # Shape ratios
        "symmetry_ratio": symmetry_ratio,
        "rise_fall_gradient_ratio":
            rise_fall_gradient_ratio
    }

    # Plot
    if ax is not None:
        minutes = (
            pd.to_datetime(x) - pd.to_datetime(x[0])
        ).total_seconds() / 60

        ax.plot(
            minutes,
            y,
            alpha=0.25,
            label="Full signal"
        )

        ax.plot(
            minutes[mountain_start:plateau_start + 1],
            rise_y,
            linewidth=2.5,
            label="Rise"
        )

        ax.plot(
            minutes[plateau_start:peak_index + 1],
            plateau_rise_y,
            linewidth=2.5,
            label="Plateau rise"
        )

        ax.plot(
            minutes[peak_index:plateau_end + 1],
            plateau_fall_y,
            linewidth=2.5,
            label="Plateau fall"
        )

        ax.plot(
            minutes[plateau_end:mountain_end + 1],
            fall_y,
            linewidth=2.5,
            label="Fall"
        )

        ax.fill_between(
            minutes[mountain_start:mountain_end + 1],
            baseline,
            mountain_y,
            alpha=0.18,
            label="Mountain AUC"
        )

        ax.axhline(
            baseline,
            linestyle="--",
            alpha=0.7,
            label="Baseline"
        )

        ax.axhline(
            plateau_level,
            linestyle=":",
            alpha=0.5,
            label="90% level"
        )

        # Symbols for detected stages
        stage_points = [
            ("Mountain start", mountain_start, "v"),
            ("Plateau start", plateau_start, "o"),
            ("Peak", peak_index, "^"),
            ("Plateau end", plateau_end, "s"),
            ("Mountain end", mountain_end, "X")
        ]

        for label, position, marker in stage_points:
            ax.scatter(
                minutes[position],
                y[position],
                marker=marker,
                s=45,
                zorder=6,
                label=label
            )

        # Vertical lines
        for position in [
            mountain_start,
            plateau_start,
            peak_index,
            plateau_end,
            mountain_end
        ]:
            ax.axvline(
                minutes[position],
                linestyle=":",
                alpha=0.45
            )

    return features


# ---------------------------------------------------------
# Prepare dataframe
# ---------------------------------------------------------

#df = pd.read_parquet(r"C:\Users\dror\Desktop\AquaHealthAI\data\sliding_windows\Ch0.parquet")
df = pd.read_parquet(r"C:\Users\dror\Projects\AquaHealthAI\data\sliding_windows\Ch0_window_3_min.parquet")

df = df.copy()

df["time"] = pd.to_datetime(df["time"])
df["date"] = df["time"].dt.date
df["time_only"] = df["time"].dt.time

time_windows = [
    (time(8, 10), time(8, 40)),
    (time(13, 10), time(13, 40)),
    (time(15, 10), time(15, 40))
]

window_labels = [
    f"{start.strftime('%H:%M')}-{end.strftime('%H:%M')}"
    for start, end in time_windows
]

unique_dates = sorted(df["date"].unique())

num_days = len(unique_dates)
num_windows = len(time_windows)

fig, axs = plt.subplots(
    num_days,
    num_windows,
    figsize=(num_windows * 5, num_days * 2.8),
    sharex=True,
    sharey=True,
    squeeze=False
)

all_feature_rows = []

for row, day in enumerate(unique_dates):

    for col, ((start_t, end_t), label) in enumerate(
        zip(time_windows, window_labels)
    ):
        mask = (
            (df["date"] == day) &
            (df["time_only"] >= start_t) &
            (df["time_only"] <= end_t)
        )

        df_window = (
            df.loc[mask]
            .sort_values("time")
            .copy()
        )

        ax = axs[row, col]

        window_minutes = (
            pd.Timestamp.combine(pd.Timestamp(day), end_t)
            - pd.Timestamp.combine(pd.Timestamp(day), start_t)
        ).total_seconds() / 60

        ax.set_title(f"{day} {label}")
        ax.set_xlabel("Minutes in window")
        ax.set_ylabel("Ch1")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, window_minutes)

        if df_window.empty:
            ax.text(
                0.5,
                0.5,
                "No Data",
                ha="center",
                va="center",
                transform=ax.transAxes
            )
            continue

        features = extract_mountain_features(
            df_window,
            value_col="Ch1",
            time_col="time",
            plateau_threshold=0.90,
            ax=ax
        )

        if not features:
            continue

        feature_row = {
            "date": day,
            "feeding_window": label,
            "feeding_datetime": pd.Timestamp.combine(
                pd.Timestamp(day),
                start_t
            ),
            **features
        }

        all_feature_rows.append(feature_row)

        # Show legend only on first subplot
        if row == 0 and col == 0:
            ax.legend(
                fontsize=7,
                ncol=2,
                loc="best"
            )

fig.tight_layout()
plt.show()


# ---------------------------------------------------------
# Output: one row per feeding window
# ---------------------------------------------------------

features_df = pd.DataFrame(all_feature_rows)

features_df = features_df.sort_values(
    ["date", "feeding_datetime"]
).reset_index(drop=True)

print(features_df)

#features_df.to_parquet(
    #r"C:\Users\dror\Projects\EarlyDetection\data\features_feeding\Ch0_10min.parquet",
    #index=False
#)


# ---------------------------------------------------------
# Plot: morning feeding on 07-04 only (from df)
# ---------------------------------------------------------

target_day = pd.Timestamp("2025-04-07").date()
morning_start, morning_end = time_windows[0]
morning_label = window_labels[0]

mask_morning = (
    (df["date"] == target_day)
    & (df["time_only"] >= morning_start)
    & (df["time_only"] <= morning_end)
)

df_morning = (
    df.loc[mask_morning]
    .sort_values("time")
    .copy()
)

fig_morning, ax_morning = plt.subplots(figsize=(8, 4))
ax_morning.set_title(f"Morning feeding — 07-04 ({target_day}) {morning_label}")
ax_morning.set_xlabel("Minutes in window")
ax_morning.set_ylabel("Ch1")
ax_morning.grid(True, alpha=0.3)
ax_morning.set_xlim(
    0,
    (
        pd.Timestamp.combine(pd.Timestamp(target_day), morning_end)
        - pd.Timestamp.combine(pd.Timestamp(target_day), morning_start)
    ).total_seconds()
    / 60,
)

if df_morning.empty:
    ax_morning.text(
        0.5,
        0.5,
        "No Data",
        ha="center",
        va="center",
        transform=ax_morning.transAxes,
    )
else:
    extract_mountain_features(
        df_morning,
        value_col="Ch1",
        time_col="time",
        plateau_threshold=0.90,
        ax=ax_morning,
    )
    ax_morning.legend(fontsize=7, ncol=2, loc="best")

fig_morning.tight_layout()
plt.show()