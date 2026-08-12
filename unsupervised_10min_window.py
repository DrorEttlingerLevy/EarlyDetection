"""
Unsupervised anomaly detection — One-Class SVM.

Train ONLY on healthy samples. Score ONLY unseen rows (unknown + sick).
Sklearn native decision_function: positive = inlier, negative = outlier.
anomaly_score = -decision_function (HIGHER = more anomalous).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

DATA_DIR = r"C:\Users\dror\Projects\EarlyDetection\data\features_feeding"
HEALTHY_BEFORE = pd.Timestamp("2025-04-05")
SICK_AFTER = pd.Timestamp("2025-04-10")
CORR_THRESHOLD = 0.8
EXCLUDE_COLS = {"date", "feeding_window", "feeding_datetime", "channel", "label", "tank"}
N_CHANNELS = 6
# Tank grouping: Ch0+Ch1 → Tank1, Ch2+Ch3 → Tank2, Ch4+Ch5 → Tank3
TANK_CHANNELS = {1: [0, 1], 2: [2, 3], 3: [4, 5]}

# nu ≈ upper bound on fraction of *training* (healthy) points allowed outside the
# boundary / lower bound on fraction of support vectors.
OCSVM_NU = 0.1
# gamma='scale' → 1 / (n_features * X.var()); after StandardScaler, var≈1 so
# gamma ≈ 1/n_features.
OCSVM_GAMMA = "scale"
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def load_channel(ch: int) -> pd.DataFrame:
    df = pd.read_parquet(f"{DATA_DIR}\\Ch{ch}_10min.parquet").copy()
    df["channel"] = ch
    df["date"] = pd.to_datetime(df["date"])
    return df


def assign_labels(df: pd.DataFrame) -> pd.Series:
    """0 = healthy (train), 1 = sick (eval only), NaN = unknown (score only)."""
    label = pd.Series(np.nan, index=df.index, dtype="float64")
    ch, d = df["channel"], df["date"]
    label.loc[ch.isin([0]) & (d <= HEALTHY_BEFORE)] = 0.0
    label.loc[ch.isin([4]) & (d >= SICK_AFTER)] = 1.0  # never used for fit()
    return label


def drop_correlated_features(X: pd.DataFrame, threshold: float = CORR_THRESHOLD):
    """Select columns using healthy train only (no leakage from test)."""
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > threshold)]
    kept = [c for c in X.columns if c not in to_drop]
    print(f"Correlation filter |r|>{threshold}: drop {len(to_drop)} / keep {len(kept)}")
    if to_drop:
        print("  dropped:", to_drop)
    return kept


def channel_to_tank(ch: int) -> int:
    for tank, channels in TANK_CHANNELS.items():
        if ch in channels:
            return tank
    raise ValueError(f"channel {ch} not mapped to a tank")


def daily_tank_scores(df: pd.DataFrame, score_col: str = "anomaly_z") -> pd.DataFrame:
    """Average score across channels in each tank, per day."""
    tmp = df.copy()
    tmp["day"] = tmp["date"].dt.normalize()
    tmp["tank"] = tmp["channel"].map(channel_to_tank)
    return tmp.groupby(["tank", "day"], as_index=False)[score_col].mean()


# ---------------------------------------------------------------------------
# Load + labels
# ---------------------------------------------------------------------------
dfs = [load_channel(ch) for ch in range(N_CHANNELS)]
all_df = pd.concat(dfs, ignore_index=True)
all_df["label"] = assign_labels(all_df)
all_df["tank"] = all_df["channel"].map(channel_to_tank)

feature_cols = [c for c in all_df.columns if c not in EXCLUDE_COLS]
healthy = all_df["label"] == 0          # train only
unseen = all_df["label"] != 0           # unknown (NaN) + sick (1) — never fit on these
sick = all_df["label"] == 1

X_raw = all_df[feature_cols].copy()

# Impute with healthy-train medians only, then apply to all (same columns)
medians = X_raw.loc[healthy].median(numeric_only=True)
X_raw = X_raw.fillna(medians)

# Feature selection on healthy train only
kept_cols = drop_correlated_features(X_raw.loc[healthy], CORR_THRESHOLD)

# Scaler fit on healthy train only; same transform for train and unseen
scaler = StandardScaler()
X_train = scaler.fit_transform(X_raw.loc[healthy, kept_cols])
X_unseen = scaler.transform(X_raw.loc[unseen, kept_cols])

print(
    f"Train (healthy) n={len(X_train)} | unseen n={len(X_unseen)} "
    f"(sick={int(sick.sum())}, unknown={int((all_df['label'].isna()).sum())}) | "
    f"features={len(kept_cols)}"
)

# ---------------------------------------------------------------------------
# One-Class SVM — fit ONLY on healthy train
# ---------------------------------------------------------------------------
ocsvm = OneClassSVM(kernel="rbf", gamma=OCSVM_GAMMA, nu=OCSVM_NU)
ocsvm.fit(X_train)  # never fit on unseen / sick / unknown

# Sklearn: decision_function > 0 -> inlier (+1), < 0 -> outlier (-1)
# anomaly_score = -decision_function  =>  HIGHER = more anomalous
train_decision = ocsvm.decision_function(X_train)
unseen_decision = ocsvm.decision_function(X_unseen)
train_pred = ocsvm.predict(X_train)
unseen_pred = ocsvm.predict(X_unseen)

train_anomaly = -train_decision
unseen_anomaly = -unseen_decision

# Calibrate z-score from TRAIN healthy scores only; apply to unseen
h_mean = float(np.mean(train_anomaly))
h_std = float(np.std(train_anomaly)) or 1.0
train_z = (train_anomaly - h_mean) / h_std  # diagnostic only
unseen_z = (unseen_anomaly - h_mean) / h_std

all_df["anomaly_score"] = np.nan
all_df["anomaly_z"] = np.nan
all_df["ocsvm_pred"] = np.nan
all_df["decision"] = np.nan

all_df.loc[healthy, "decision"] = train_decision
all_df.loc[healthy, "anomaly_score"] = train_anomaly
all_df.loc[healthy, "anomaly_z"] = train_z
all_df.loc[healthy, "ocsvm_pred"] = train_pred

all_df.loc[unseen, "decision"] = unseen_decision
all_df.loc[unseen, "anomaly_score"] = unseen_anomaly
all_df.loc[unseen, "anomaly_z"] = unseen_z
all_df.loc[unseen, "ocsvm_pred"] = unseen_pred

print(
    "Unseen predict counts (+1 inlier / -1 outlier):",
    pd.Series(unseen_pred).value_counts().to_dict(),
)
print(
    f"Native decision (unseen): min={unseen_decision.min():.4f} max={unseen_decision.max():.4f} "
    f"(negative => outlier)"
)
print(
    f"anomaly_z unseen: mean={unseen_z.mean():.2f} max={unseen_z.max():.2f} | "
    f"sick mean z={all_df.loc[sick, 'anomaly_z'].mean() if sick.any() else float('nan'):.2f}"
)

# ---------------------------------------------------------------------------
# Plot 1 — tank-average anomaly_z (3-day rolling of daily tank mean)
# ---------------------------------------------------------------------------
daily_tank = daily_tank_scores(all_df, "anomaly_z")

fig, ax = plt.subplots(figsize=(14, 5))
for tank in sorted(TANK_CHANNELS):
    chs = TANK_CHANNELS[tank]
    sub = daily_tank[daily_tank["tank"] == tank].sort_values("day").copy()
    if sub.empty:
        continue
    roll = sub["anomaly_z"].rolling(3, min_periods=1).mean()
    ax.plot(sub["day"], roll, "-", linewidth=2, label=f"Tank{tank} (Ch{chs[0]}+Ch{chs[1]})")
ax.axhline(0.0, color="gray", linestyle="--", linewidth=1, label="healthy mean (z=0)")
ax.axhline(2.0, color="tab:red", linestyle=":", linewidth=1, alpha=0.8, label="z = +2")
ax.set_xlabel("date")
ax.set_ylabel("anomaly z-score")
ax.set_title("One-Class SVM — tank average (3-day rolling)")
ax.legend(loc="upper left", fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()

# ---------------------------------------------------------------------------
# Plot 2 — each channel anomaly_z (3-day rolling of daily mean)
# ---------------------------------------------------------------------------
daily_ch = (
    all_df.dropna(subset=["anomaly_z"])
    .assign(day=lambda d: d["date"].dt.normalize())
    .groupby(["channel", "day"], as_index=False)["anomaly_z"]
    .mean()
)

fig, ax = plt.subplots(figsize=(14, 5))
for ch in range(N_CHANNELS):
    sub = daily_ch[daily_ch["channel"] == ch].sort_values("day").copy()
    if sub.empty:
        continue
    roll = sub["anomaly_z"].rolling(3, min_periods=1).mean()
    ax.plot(sub["day"], roll, "-", linewidth=2, label=f"Ch{ch}")
ax.axhline(0.0, color="gray", linestyle="--", linewidth=1, label="healthy mean (z=0)")
ax.axhline(2.0, color="tab:red", linestyle=":", linewidth=1, alpha=0.8, label="z = +2")
ax.set_xlabel("date")
ax.set_ylabel("anomaly z-score")
ax.set_title("One-Class SVM — each channel (3-day rolling)")
ax.legend(loc="upper left", ncol=4, fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()

print("Done.")
