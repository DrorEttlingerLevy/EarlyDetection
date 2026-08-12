"""
Supervised binary classification with XGBoost: healthy (0) vs sick (1).

Leave-one-out evaluation on all labeled data (each sample is tested once).
Final model fit on all labeled rows, then score unlabeled with P(sick).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut
from xgboost import XGBClassifier

DATA_DIR = r"C:\Users\dror\Projects\EarlyDetection\data\features_feeding"
HEALTHY_BEFORE = pd.Timestamp("2025-04-06")
SICK_AFTER = pd.Timestamp("2025-04-10")
CORR_THRESHOLD = 0.8
EXCLUDE_COLS = {"date", "feeding_window", "feeding_datetime", "channel", "label"}
N_CHANNELS = 6
RANDOM_STATE = 42
PROBA_COL = "proba_sick"
np.random.seed(RANDOM_STATE)


def load_channel(ch: int) -> pd.DataFrame:
    df = pd.read_parquet(f"{DATA_DIR}\\Ch{ch}_10min.parquet").copy()
    df["channel"] = ch
    df["date"] = pd.to_datetime(df["date"])
    return df


def assign_labels(df: pd.DataFrame) -> pd.Series:
    """0 = healthy, 1 = sick, NaN = unlabeled (score with P(sick) only)."""
    label = pd.Series(np.nan, index=df.index, dtype="float64")
    ch, d = df["channel"], df["date"]
    label.loc[ch.isin([0, 1, 2, 3]) & (d <= HEALTHY_BEFORE)] = 0.0
    label.loc[ch.isin([4, 5]) & (d >= SICK_AFTER)] = 1.0
    return label


def drop_correlated_features(X: pd.DataFrame, threshold: float = CORR_THRESHOLD):
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > threshold)]
    kept = [c for c in X.columns if c not in to_drop]
    print(f"Correlation filter |r|>{threshold}: drop {len(to_drop)} / keep {len(kept)}")
    if to_drop:
        print("  dropped:", to_drop)
    return kept


def leave_one_out_proba(model, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Out-of-fold P(sick) via Leave-One-Out (each row tested once)."""
    loo = LeaveOneOut()
    oof = np.empty(len(y), dtype=float)
    X_np = X.to_numpy()
    y_np = y.to_numpy()
    n = len(y)
    for i, (train_idx, test_idx) in enumerate(loo.split(X_np)):
        if (i + 1) % 25 == 0 or i == 0 or i == n - 1:
            print(f"    LOO fold {i + 1}/{n}", flush=True)
        m = clone(model)
        m.fit(X_np[train_idx], y_np[train_idx])
        oof[test_idx[0]] = m.predict_proba(X_np[test_idx])[:, 1][0]
    return oof


def daily_mean(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    tmp = df.copy()
    tmp["day"] = tmp["date"].dt.normalize()
    return tmp.groupby(["channel", "day"], as_index=False)[score_col].mean()


# ---------------------------------------------------------------------------
# Load + labels
# ---------------------------------------------------------------------------
dfs = [load_channel(ch) for ch in range(N_CHANNELS)]
all_df = pd.concat(dfs, ignore_index=True)
all_df["label"] = assign_labels(all_df)

feature_cols = [c for c in all_df.columns if c not in EXCLUDE_COLS]
labeled = all_df["label"].notna()
unlabeled = all_df["label"].isna()
idx_labeled = all_df.index[labeled].to_numpy()
idx_unlabeled = all_df.index[unlabeled].to_numpy()

X_raw = all_df[feature_cols].copy()
medians = X_raw.loc[labeled].median(numeric_only=True)
X_raw = X_raw.fillna(medians)
kept_cols = drop_correlated_features(X_raw.loc[labeled], CORR_THRESHOLD)
X = X_raw[kept_cols]

X_labeled = X.loc[idx_labeled].reset_index(drop=True)
y_labeled = all_df.loc[idx_labeled, "label"].astype(int).reset_index(drop=True)
X_unlabeled = X.loc[idx_unlabeled]

n_neg = int((y_labeled == 0).sum())
n_pos = int((y_labeled == 1).sum())
print(
    f"Labeled n={len(y_labeled)} (healthy={n_neg}, sick={n_pos}) | "
    f"unlabeled n={len(idx_unlabeled)} | features={len(kept_cols)}"
)
print(f"Leave-One-Out = {len(y_labeled)} folds (train on n-1, test the left-out sample)")

model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=n_neg / max(n_pos, 1),
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

# ---------------------------------------------------------------------------
# Leave-One-Out on all labeled data
# ---------------------------------------------------------------------------
print("\n" + "#" * 60)
print("LEAVE-ONE-OUT EVALUATION — XGBoost (all labeled samples)")
print("#" * 60)
print("Running Leave-One-Out...")
oof = leave_one_out_proba(model, X_labeled, y_labeled)
pred = (oof >= 0.5).astype(int)

auc = roc_auc_score(y_labeled, oof)
acc = accuracy_score(y_labeled, pred)
prec = precision_score(y_labeled, pred, zero_division=0)
rec = recall_score(y_labeled, pred, zero_division=0)
f1 = f1_score(y_labeled, pred, zero_division=0)
cm = confusion_matrix(y_labeled, pred, labels=[0, 1])

print(
    f"LOO metrics | AUC={auc:.3f}  accuracy={acc:.3f}  "
    f"precision={prec:.3f}  recall={rec:.3f}  f1={f1:.3f}"
)
print("Confusion matrix [[TN FP],[FN TP]]:")
print(cm)
print(classification_report(y_labeled, pred, target_names=["healthy", "sick"]))

# Final fit on ALL labeled → score unlabeled
final = clone(model)
final.fit(X_labeled, y_labeled)

imp = (
    pd.Series(final.feature_importances_, index=kept_cols, name="importance")
    .sort_values(ascending=False)
)
print("\nFeature importance (gain-based, final model on all labeled):")
print(imp.to_string())

all_df[PROBA_COL] = np.nan
all_df.loc[idx_labeled, PROBA_COL] = oof
if len(idx_unlabeled):
    all_df.loc[idx_unlabeled, PROBA_COL] = final.predict_proba(X_unlabeled)[:, 1]

print(
    f"Unlabeled P(sick): mean={all_df.loc[unlabeled, PROBA_COL].mean():.3f} "
    f"median={all_df.loc[unlabeled, PROBA_COL].median():.3f} "
    f"max={all_df.loc[unlabeled, PROBA_COL].max():.3f}"
)

# ---------------------------------------------------------------------------
# Confusion matrix (LOO)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(cm, display_labels=["healthy", "sick"]).plot(
    ax=ax, colorbar=False, cmap="Blues"
)
ax.set_title("XGBoost — Leave-One-Out")
fig.tight_layout()
plt.show()

# ---------------------------------------------------------------------------
# Small scatter: P(sick) vs sample index (healthy=blue, sick=red)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 3.2))
sample_idx = np.arange(len(oof))
y_np = y_labeled.to_numpy()
for lab, color, lab_name in [(0, "tab:blue", "healthy"), (1, "tab:red", "sick")]:
    m = y_np == lab
    if not np.any(m):
        continue
    ax.scatter(
        sample_idx[m],
        oof[m],
        s=36,
        alpha=0.85,
        color=color,
        label=lab_name,
        edgecolors="black",
        linewidths=0.6,
    )
ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="P=0.5")
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("sample")
ax.set_ylabel("P(sick)")
ax.set_title("XGBoost LOO — P(sick)")
ax.legend(loc="best", fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()

# ---------------------------------------------------------------------------
# Daily + 3-day rolling P(sick) per tank on UNLABELED only — one point/day
# Tank 1 = Ch0+Ch1, Tank 2 = Ch2+Ch3, Tank 3 = Ch4+Ch5
# Blue shade = healthy window, red shade = sick window
# ---------------------------------------------------------------------------
unlab = all_df.loc[unlabeled].dropna(subset=[PROBA_COL]).copy()
daily = daily_mean(unlab, PROBA_COL)
TANKS = {
    "Tank 1": [0, 1],
    "Tank 2": [2, 3],
    "Tank 3": [4, 5],
}
TANK_COLORS = {
    "Tank 1": "tab:blue",
    "Tank 2": "tab:orange",
    "Tank 3": "tab:green",
}

x_min = daily["day"].min() if not daily.empty else HEALTHY_BEFORE
x_max = daily["day"].max() if not daily.empty else SICK_AFTER

tank_series: dict[str, pd.DataFrame] = {}
for tank_name, channels in TANKS.items():
    sub = daily[daily["channel"].isin(channels)].copy()
    if sub.empty:
        continue
    tank_series[tank_name] = (
        sub.groupby("day", as_index=False)[PROBA_COL]
        .mean()
        .sort_values("day")
    )


def _plot_tank_proba(y_by_tank: dict[str, pd.Series], title: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.axvspan(x_min, HEALTHY_BEFORE, color="tab:blue", alpha=0.12, label="healthy period", zorder=0)
    ax.axvspan(SICK_AFTER, x_max, color="tab:red", alpha=0.12, label="sick period", zorder=0)
    vals: list[float] = []
    for tank_name, y in y_by_tank.items():
        color = TANK_COLORS[tank_name]
        days = tank_series[tank_name]["day"]
        vals.extend(y.dropna().tolist())
        ax.plot(
            days,
            y,
            "-o",
            linewidth=2,
            markersize=7,
            color=color,
            markeredgecolor="black",
            markeredgewidth=0.6,
            label=tank_name,
            zorder=2,
        )
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="P=0.5", zorder=1)
    if vals:
        y_lo, y_hi = min(vals), max(vals)
        pad = 0.05 * (y_hi - y_lo if y_hi > y_lo else 1.0)
        ax.set_ylim(y_lo - pad, y_hi + pad)
    ax.set_xlabel("date")
    ax.set_ylabel("P(sick)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


_plot_tank_proba(
    {name: df[PROBA_COL] for name, df in tank_series.items()},
    "XGBoost — daily mean P(sick) per tank (unlabeled only)",
)
_plot_tank_proba(
    {
        name: df[PROBA_COL].rolling(3, min_periods=1).mean()
        for name, df in tank_series.items()
    },
    "XGBoost — 3-day rolling mean P(sick) per tank (unlabeled only)",
)

# ---------------------------------------------------------------------------
# All individual rows on 11-04 and 12-04 (no averaging)
# ---------------------------------------------------------------------------
FOCUS_DAYS = {pd.Timestamp("2025-04-11"), pd.Timestamp("2025-04-12")}
CH_TO_TANK = {ch: tank for tank, chs in TANKS.items() for ch in chs}
focus = all_df[all_df["date"].dt.normalize().isin(FOCUS_DAYS)].dropna(subset=[PROBA_COL]).copy()
focus["tank"] = focus["channel"].map(CH_TO_TANK)
focus["feeding_datetime"] = pd.to_datetime(focus["feeding_datetime"])

fig, ax = plt.subplots(figsize=(12, 4.5))
for tank_name, color in TANK_COLORS.items():
    sub = focus[focus["tank"] == tank_name].sort_values("feeding_datetime")
    if sub.empty:
        continue
    ax.scatter(
        sub["feeding_datetime"],
        sub[PROBA_COL],
        s=55,
        alpha=0.9,
        color=color,
        edgecolors="black",
        linewidths=0.6,
        label=tank_name,
        zorder=2,
    )
    for _, row in sub.iterrows():
        ax.annotate(
            f"Ch{int(row['channel'])}",
            (row["feeding_datetime"], row[PROBA_COL]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
            color=color,
        )
ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="P=0.5", zorder=1)
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("feeding datetime")
ax.set_ylabel("P(sick)")
ax.set_title("XGBoost — all rows on 2025-04-11 & 2025-04-12 (no avg)")
ax.legend(loc="best", fontsize=9)
ax.grid(True, alpha=0.3)
fig.autofmt_xdate()
fig.tight_layout()
plt.show()

print("Done.")
