"""
Unsupervised anomaly detection — One-Class SVM (3-min windows).

Train ONLY on healthy samples. Score ONLY unseen rows (unknown + sick).
Sklearn native decision_function: positive = inlier, negative = outlier.
anomaly_score = -decision_function (HIGHER = more anomalous).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA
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
    df = pd.read_parquet(f"{DATA_DIR}\\Ch{ch}.parquet").copy()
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
# PCA(2) + train ellipsoid (Mahalanobis) + 2D OC-SVM boundary
# ---------------------------------------------------------------------------
PCA_PLOT_ABS_MAX = 40  # hide plot outliers with |PC1| or |PC2| > this
ELLIPSOID_N_SIGMA = 2.0  # outside if Mahalanobis distance > this

pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
Z_train = pca2.fit_transform(X_train)
Z_unseen = pca2.transform(X_unseen)

# Train covariance ellipsoid in PCA space
mean_xy = Z_train.mean(axis=0)
cov = np.cov(Z_train, rowvar=False)
cov_inv = np.linalg.pinv(cov)

def mahalanobis_dist(Z: np.ndarray) -> np.ndarray:
    d = Z - mean_xy
    return np.sqrt(np.einsum("ij,jk,ik->i", d, cov_inv, d))

# 2D OC-SVM on PCA coords (same as plotted boundary)
ocsvm_2d = OneClassSVM(kernel="rbf", gamma=OCSVM_GAMMA, nu=OCSVM_NU)
ocsvm_2d.fit(Z_train)

# Store PCA / ellipsoid metrics on all rows
all_df["pc1"] = np.nan
all_df["pc2"] = np.nan
all_df["maha_pca"] = np.nan
all_df["outside_ellipsoid"] = False
all_df["dist_beyond_ellipsoid"] = np.nan  # max(0, maha - nσ)
all_df["decision_2d"] = np.nan
all_df["outside_ocsvm_2d"] = False

all_df.loc[healthy, "pc1"] = Z_train[:, 0]
all_df.loc[healthy, "pc2"] = Z_train[:, 1]
all_df.loc[unseen, "pc1"] = Z_unseen[:, 0]
all_df.loc[unseen, "pc2"] = Z_unseen[:, 1]

maha_train = mahalanobis_dist(Z_train)
maha_unseen = mahalanobis_dist(Z_unseen)
all_df.loc[healthy, "maha_pca"] = maha_train
all_df.loc[unseen, "maha_pca"] = maha_unseen
all_df["outside_ellipsoid"] = all_df["maha_pca"] > ELLIPSOID_N_SIGMA
all_df["dist_beyond_ellipsoid"] = (all_df["maha_pca"] - ELLIPSOID_N_SIGMA).clip(lower=0.0)

dec2_train = ocsvm_2d.decision_function(Z_train)
dec2_unseen = ocsvm_2d.decision_function(Z_unseen)
all_df.loc[healthy, "decision_2d"] = dec2_train
all_df.loc[unseen, "decision_2d"] = dec2_unseen
all_df["outside_ocsvm_2d"] = all_df["decision_2d"] < 0.0
# Signed distance proxy to OC-SVM boundary: -decision ( >0 => outside)
all_df["dist_beyond_ocsvm_2d"] = (-all_df["decision_2d"]).clip(lower=0.0)

# ---------------------------------------------------------------------------
# Analysis — points outside the train PCA ellipsoid
# ---------------------------------------------------------------------------
outside = all_df.loc[all_df["outside_ellipsoid"]].copy()
outside["day"] = outside["date"].dt.normalize()
outside["role"] = np.where(
    outside["label"] == 0, "train",
    np.where(outside["label"] == 1, "sick", "unknown"),
)

print("\n" + "=" * 72)
print(f"OUTSIDE {ELLIPSOID_N_SIGMA:g}-sigma PCA ELLIPSOID - analysis")
print("=" * 72)
print(
    f"Total outside: {len(outside)} / {all_df['maha_pca'].notna().sum()} "
    f"(train={int((outside['label'] == 0).sum())}, "
    f"unknown={int(outside['label'].isna().sum())}, "
    f"sick={int((outside['label'] == 1).sum())})"
)
print(
    f"Also outside 2D OC-SVM boundary: "
    f"{int(outside['outside_ocsvm_2d'].sum())} / {len(outside)}"
)

print("\n--- Counts by tank ---")
by_tank = (
    outside.groupby("tank")
    .agg(
        n=("maha_pca", "size"),
        mean_maha=("maha_pca", "mean"),
        max_maha=("maha_pca", "max"),
        mean_beyond=("dist_beyond_ellipsoid", "mean"),
        mean_anomaly_z=("anomaly_z", "mean"),
        first_day=("day", "min"),
        last_day=("day", "max"),
    )
    .sort_index()
)
print(by_tank.to_string())

print("\n--- Counts by channel ---")
by_ch = (
    outside.groupby("channel")
    .agg(
        n=("maha_pca", "size"),
        mean_maha=("maha_pca", "mean"),
        max_maha=("maha_pca", "max"),
        mean_beyond=("dist_beyond_ellipsoid", "mean"),
        mean_anomaly_z=("anomaly_z", "mean"),
    )
    .sort_index()
)
print(by_ch.to_string())

print("\n--- Counts by day × tank ---")
by_day_tank = (
    outside.groupby(["day", "tank"])
    .agg(
        n=("maha_pca", "size"),
        mean_maha=("maha_pca", "mean"),
        max_maha=("maha_pca", "max"),
        mean_beyond=("dist_beyond_ellipsoid", "mean"),
        mean_anomaly_z=("anomaly_z", "mean"),
    )
    .reset_index()
    .sort_values(["day", "tank"])
)
print(by_day_tank.to_string(index=False))

print("\n--- Outside points (sorted by Mahalanobis distance) ---")
cols = [
    "date", "tank", "channel", "role",
    "maha_pca", "dist_beyond_ellipsoid",
    "decision_2d", "dist_beyond_ocsvm_2d",
    "anomaly_z", "anomaly_score", "ocsvm_pred",
    "pc1", "pc2",
]
detail = outside[cols].sort_values("maha_pca", ascending=False)
with pd.option_context("display.max_rows", 200, "display.width", 160, "display.float_format", "{:.3f}".format):
    print(detail.to_string(index=False))

out_path = Path(r"C:\Users\dror\Projects\EarlyDetection\artifacts\ocsvm_3min_outside_ellipsoid.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)
detail.to_csv(out_path, index=False)
print(f"\nSaved outside-point table -> {out_path}")

# ---------------------------------------------------------------------------
# Plot 1 — PCA(2): black ellipsoid only; color tank 3
# ---------------------------------------------------------------------------
unseen_tanks = all_df.loc[unseen, "tank"].to_numpy()

def _pca_mask(Z: np.ndarray, lim: float = PCA_PLOT_ABS_MAX) -> np.ndarray:
    if len(Z) == 0:
        return np.array([], dtype=bool)
    return (np.abs(Z[:, 0]) <= lim) & (np.abs(Z[:, 1]) <= lim)

train_m = _pca_mask(Z_train)
unseen_m = _pca_mask(Z_unseen)
print(
    f"PCA plot: hiding {(~train_m).sum() + (~unseen_m).sum()} points "
    f"with |PC| > {PCA_PLOT_ABS_MAX}"
)

Z_train_plot = Z_train[train_m]
Z_unseen_plot = Z_unseen[unseen_m]
tanks_plot = unseen_tanks[unseen_m]
tank3_mask = tanks_plot == 3
other_mask = ~tank3_mask

evals, evecs = np.linalg.eigh(cov)
order = evals.argsort()[::-1]
evals, evecs = evals[order], evecs[:, order]
angle = np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0]))
ell_w = 2 * ELLIPSOID_N_SIGMA * np.sqrt(evals[0])
ell_h = 2 * ELLIPSOID_N_SIGMA * np.sqrt(evals[1])

fig, ax = plt.subplots(figsize=(8, 7))
ax.add_patch(
    Ellipse(
        xy=mean_xy,
        width=ell_w,
        height=ell_h,
        angle=angle,
        facecolor="none",
        edgecolor="black",
        linewidth=2.0,
        linestyle="-",
        label=f"train ellipsoid {ELLIPSOID_N_SIGMA:g}σ",
        zorder=1,
    )
)

if other_mask.any():
    ax.scatter(
        Z_unseen_plot[other_mask, 0], Z_unseen_plot[other_mask, 1],
        c="0.7", s=22, alpha=0.55, zorder=2, label="tank 1+2",
    )
if tank3_mask.any():
    ax.scatter(
        Z_unseen_plot[tank3_mask, 0], Z_unseen_plot[tank3_mask, 1],
        c="tab:red", s=32, alpha=0.8, edgecolors="k", linewidths=0.3, zorder=3,
        label="tank 3",
    )
ax.scatter(
    Z_train_plot[:, 0], Z_train_plot[:, 1],
    c="tab:blue", s=40, edgecolors="k", linewidths=0.4, zorder=4, label="train (healthy)",
)

pad = 0.8
parts = [Z_train_plot]
if len(Z_unseen_plot):
    parts.append(Z_unseen_plot)
Z_vis = np.vstack(parts)
x_min, x_max = Z_vis[:, 0].min() - pad, Z_vis[:, 0].max() + pad
y_min, y_max = Z_vis[:, 1].min() - pad, Z_vis[:, 1].max() + pad

var = pca2.explained_variance_ratio_
ax.set_xlabel(f"PC1 ({100 * var[0]:.1f}% var)")
ax.set_ylabel(f"PC2 ({100 * var[1]:.1f}% var)")
ax.set_title(
    f"PCA(2) — {ELLIPSOID_N_SIGMA:g}σ ellipsoid; tank 3 colored "
    f"(|PC|≤{PCA_PLOT_ABS_MAX})"
)
ax.legend(loc="best", fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_aspect("equal", adjustable="box")
fig.tight_layout()
plt.show()

# ---------------------------------------------------------------------------
# Plot 2 — histogram of distance beyond ellipsoid (by tank)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
for tank in sorted(TANK_CHANNELS):
    sub = outside[outside["tank"] == tank]
    if sub.empty:
        continue
    ax.hist(
        sub["dist_beyond_ellipsoid"],
        bins=20, alpha=0.45, label=f"Tank{tank}",
    )
ax.set_xlabel(f"distance beyond {ELLIPSOID_N_SIGMA:g}σ (Mahalanobis)")
ax.set_ylabel("count")
ax.set_title("Outside ellipsoid — distance beyond boundary")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()

print("Done.")
