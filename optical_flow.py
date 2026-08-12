from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import time

# List all mp4 files starting with D01 under ex_2_sick_fish (recursive)
VIDEO_ROOT = Path(r"D:\Fishbain et al\ex_2_sick_fish")
d01_mp4s = sorted(
    p for p in VIDEO_ROOT.rglob("D01*.mp4")
    if p.is_file()
)
print(f"Found {len(d01_mp4s)} mp4 files starting with D01 under {VIDEO_ROOT}:")
for p in d01_mp4s:
    print(p)

# Load the data
df2 = pd.read_parquet(r"C:\Users\dror\Desktop\AquaHealthAI\data\optical_flow\tank_2_optical_flow_data.parquet").copy()
df3 = pd.read_parquet(r"C:\Users\dror\Desktop\AquaHealthAI\data\optical_flow\tank_3_optical_flow_data.parquet").copy()

# Format reference:
# row_time, avg_velocity, avg_acceleration, sliding_sum_avg_velocity

# Range X:10–X:40 around each feeding time
# Tank 2: 9:20, 13:20, 16:20
# Tank 3: 8:20, 11:20, 17:20
time_windows_df2 = [
    (time(9, 10), time(9, 40)),
    (time(13, 10), time(13, 40)),
    (time(16, 10), time(16, 40)),
]
time_windows_df3 = [
    (time(8, 10), time(8, 40)),
    (time(11, 10), time(11, 40)),
    (time(17, 10), time(17, 40)),
]


def summarize_daily(df, time_windows):
    df = df.copy()
    df["row_time"] = pd.to_datetime(df["row_time"])
    df["date"] = df["row_time"].dt.date
    df["time_only"] = df["row_time"].dt.time

    results = []
    for day in sorted(df["date"].unique()):
        day_mask = df["date"] == day
        window_mask = False
        for start_t, end_t in time_windows:
            window_mask = window_mask | (
                (df["time_only"] >= start_t) & (df["time_only"] <= end_t)
            )
        df_day = df.loc[day_mask & window_mask]
        if df_day.empty:
            continue
        results.append({
            "date": day,
            "avg_velocity": df_day["avg_velocity"].mean(),
            "avg_acceleration": df_day["avg_acceleration"].mean(),
        })
    return pd.DataFrame(results).sort_values("date")


summary_df2 = summarize_daily(df2, time_windows_df2)
summary_df3 = summarize_daily(df3, time_windows_df3)

for col in ("avg_velocity", "avg_acceleration"):
    summary_df2[f"{col}_roll3"] = summary_df2[col].rolling(window=3, min_periods=1).mean()
    summary_df3[f"{col}_roll3"] = summary_df3[col].rolling(window=3, min_periods=1).mean()


def plot_metric(metric, ylabel, title):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(summary_df2["date"], summary_df2[metric], marker="o", alpha=0.4, color="C0", label="Tank 2")
    ax.plot(summary_df3["date"], summary_df3[metric], marker="s", alpha=0.4, color="C1", label="Tank 3")
    ax.plot(summary_df2["date"], summary_df2[f"{metric}_roll3"], linewidth=2, color="C0", label="Tank 2 (3-day roll)")
    ax.plot(summary_df3["date"], summary_df3[f"{metric}_roll3"], linewidth=2, color="C1", label="Tank 3 (3-day roll)")

    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.xticks(rotation=45, ha="right")
    ax.legend()
    ax.grid(alpha=0.4)
    plt.tight_layout()
    plt.show()


plot_metric("avg_velocity", "Avg Velocity", "Daily Average Velocity (Feeding Windows)")
plot_metric("avg_acceleration", "Avg Acceleration", "Daily Average Acceleration (Feeding Windows)")
