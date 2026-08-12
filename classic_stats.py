"""Tank 3, peak_height: histogram + KDE of healthy vs sick groups."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = r"C:\Users\dror\Projects\EarlyDetection\data\features_feeding"
CHANNELS = [0, 1, 2, 3, 4, 5]
HEALTHY_BEFORE = pd.Timestamp("2025-04-10")
SICK_AFTER = pd.Timestamp("2025-04-10")

dfs = []
for ch in CHANNELS:
    d = pd.read_parquet(f"{DATA_DIR}\\Ch{ch}_10min.parquet")
    d["channel"] = ch
    d["date"] = pd.to_datetime(d["date"])
    dfs.append(d)
df = pd.concat(dfs, ignore_index=True)
df["day"] = df["date"].dt.normalize()

healthy = df.loc[df["day"] <= HEALTHY_BEFORE, "peak_height"].dropna().to_numpy()
sick = df.loc[df["day"] >= SICK_AFTER, "peak_height"].dropna().to_numpy()

t_stat, p = stats.ttest_ind(healthy, sick, equal_var=False)
print(f"healthy n={len(healthy)}  sick n={len(sick)}")
print(f"t-test: t={t_stat:.4g}  p={p:.4g}")

x = np.linspace(
    min(healthy.min(), sick.min()),
    max(healthy.max(), sick.max()),
    200,
)

plt.figure(figsize=(5, 4.5))
plt.hist(healthy, bins=15, density=True, alpha=0.4, color="tab:blue", label="healthy")
plt.hist(sick, bins=15, density=True, alpha=0.4, color="tab:red", label="sick")
plt.plot(x, stats.gaussian_kde(healthy)(x), color="tab:blue", linewidth=2, label="healthy KDE")
plt.plot(x, stats.gaussian_kde(sick)(x), color="tab:red", linewidth=2, label="sick KDE")
plt.xlabel("peak_height (feeding intensity)")
plt.ylabel("density")
plt.title(f"Tank 3 — peak_height: healthy vs sick  (t={t_stat:.3g}, p={p:.3g})")
plt.legend()
plt.tight_layout()
plt.show()

# p-value for every day split — tanks (avg of paired channels) on one graph
TANKS = {
    "Tank 1": [0, 1],
    "Tank 2": [2, 3],
    "Tank 3": [4, 5],
}

plt.figure(figsize=(10, 4.5))
for tank_name, chs in TANKS.items():
    # average the two channels at each day + feeding_window
    sub = (
        df[df["channel"].isin(chs)]
        .groupby(["day", "feeding_window"], as_index=False)["peak_height"]
        .mean()
    )
    days = sorted(sub["day"].unique())
    split_days = days[:-1]
    pvals = []
    print(f"\n{tank_name} (Ch{chs[0]}+Ch{chs[1]})")
    for split in split_days:
        before = sub.loc[sub["day"] <= split, "peak_height"].dropna()
        after = sub.loc[sub["day"] > split, "peak_height"].dropna()
        _, p_split = stats.ttest_ind(before, after, equal_var=False)
        pvals.append(p_split)
        print(f"  split {split.date()}  before n={len(before)}  after n={len(after)}  p={p_split:.4g}")
    plt.plot(split_days, pvals, "-o", label=tank_name)

plt.ylabel("p-value")
plt.xlabel("split day")
plt.title("t-test p-value for every day split (peak_height, tank average)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# one-way ANOVA: does peak_height differ across days? (per tank)
print("\nANOVA (peak_height ~ day)")
anova_p = []
anova_f = []
tank_names = list(TANKS.keys())
for tank_name, chs in TANKS.items():
    sub = (
        df[df["channel"].isin(chs)]
        .groupby(["day", "feeding_window"], as_index=False)["peak_height"]
        .mean()
    )
    groups = [g["peak_height"].dropna().to_numpy() for _, g in sub.groupby("day")]
    groups = [g for g in groups if len(g) > 0]
    f_stat, p_anova = stats.f_oneway(*groups)
    anova_f.append(f_stat)
    anova_p.append(p_anova)
    print(f"  {tank_name}: F={f_stat:.4g}  p={p_anova:.4g}")

plt.figure(figsize=(6, 4))
plt.bar(tank_names, anova_p, color=["tab:blue", "tab:orange", "tab:green"])
plt.ylabel("p-value")
plt.title("ANOVA p-value (peak_height across days)")
plt.tight_layout()
plt.show()
