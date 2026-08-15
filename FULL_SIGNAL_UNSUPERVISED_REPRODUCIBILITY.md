# Full-Signal LSTM Autoencoder — Research Reproducibility & Methods Document

**Primary script:** `full_signal_unsupervised.py`  
**Project:** EarlyDetection (aquaculture / fish-tank early sickness detection)  
**Document type:** Methods + reproducibility specification (manuscript-ready)  
**Last aligned to codebase:** 2026-08-13  

This document describes the **full-signal unsupervised LSTM autoencoder (AE)** pipeline in sufficient detail for an independent researcher to reconstruct the analysis, understand every methodological choice, and flag issues that must be resolved before publication.

It focuses on `full_signal_unsupervised.py` (experiment era ≈ March–April 2025, channels `Ch0`–`Ch5`). Related scripts (`ex1.py`, `full_signal_unsupervised_ex1.py`, `error.py`, feeding-window tabular models) are summarized where they interact with or contrast this pipeline.

---

## Table of contents

1. [Scientific objective](#1-scientific-objective)
2. [Project structure](#2-project-structure)
3. [Dependencies and compute environment](#3-dependencies-and-compute-environment)
4. [Data: inputs, schema, provenance](#4-data-inputs-schema-provenance)
5. [Experimental design and tank mapping](#5-experimental-design-and-tank-mapping)
6. [Feeding definition and masking](#6-feeding-definition-and-masking)
7. [Feature engineering](#7-feature-engineering)
8. [Windowing](#8-windowing)
9. [Train / validation / unseen / sick splits](#9-train--validation--unseen--sick-splits)
10. [Scaling and leakage controls](#10-scaling-and-leakage-controls)
11. [Model architecture](#11-model-architecture)
12. [Loss, optimization, and training procedure](#12-loss-optimization-and-training-procedure)
13. [Scoring and reconstruction metrics](#13-scoring-and-reconstruction-metrics)
14. [Thresholding and “anomaly” definition](#14-thresholding-and-anomaly-definition)
15. [Plotting and secondary analyses](#15-plotting-and-secondary-analyses)
16. [Artifacts: files written and loaded](#16-artifacts-files-written-and-loaded)
17. [Exact execution pipeline (raw → results)](#17-exact-execution-pipeline-raw--results)
18. [Hyperparameter and constant registry](#18-hyperparameter-and-constant-registry)
19. [Related scripts and how they interact](#19-related-scripts-and-how-they-interact)
20. [Assumptions](#20-assumptions)
21. [Reproducibility risks and publication checklist](#21-reproducibility-risks-and-publication-checklist)
22. [Equations and pseudocode appendix](#22-equations-and-pseudocode-appendix)

---

## 1. Scientific objective

### What

Detect **distributional change** (putatively early sickness) in continuous multivariate sensor time series from three fish tanks by training a **reconstruction-based unsupervised model** only on **healthy, non-feeding** behavior, then scoring later periods with reconstruction error.

### Why

Feeding events produce large, stereotyped signal peaks that dominate reconstruction error if included. Sickness is hypothesized to alter baseline / inter-feed dynamics. Therefore the analysis deliberately:

1. Learns a compact representation of **non-feeding healthy** windows.
2. Treats elevated reconstruction error after a calendar cutoff as evidence of change.
3. Keeps feeding out of both **training** and (in the current configuration) **scoring/plots**, so feeding peaks are not mistaken for the disease signal of interest.

### How it affects analysis

- High error during feeding is **expected** if feeding windows are scored, but is **excluded** when `SCORE_NON_FEEDING_ONLY=True`.
- The method is **not** supervised classification of sick vs healthy labels at training time; labels enter only as **calendar cutoffs** for evaluation/plotting (`HEALTHY_BEFORE`, `SICK_AFTER`).

---

## 2. Project structure

```
EarlyDetection/
├── full_signal_unsupervised.py          # THIS PIPELINE (ex2 / Mar–Apr 2025)
├── full_signal_unsupervised_ex1.py      # Parallel AE on ex1 features (Oct–Nov 2024)
├── ex1.py                               # Builds ex1_features.parquet from peaks + signal
├── error.py                             # Compares ex1 vs full_signal recon errors
├── feeding_pipline.py                   # Mountain features from feeding windows
├── unsupervised_3min_window.py          # OC-SVM on 3-min mountain features
├── unsupervised_10min_window.py         # OC-SVM on 10-min mountain features
├── supervised.py                        # XGBoost on 10-min features
├── classic_stats.py                     # Classical stats on peak_height
├── optical_flow.py / rotate_180.py      # Video / optical-flow utilities
├── data/
│   ├── combined.parquet                 # Primary input for full_signal_unsupervised.py
│   └── features_feeding/                # Tabular mountain-feature caches
├── artifacts/
│   ├── full_signal_ae/                  # Models, scalers, scores for THIS pipeline
│   ├── ex1/                             # Parallel ex1 AE artifacts
│   └── error_compare/                   # Cross-experiment error analysis
├── ex1_features.parquet                 # Long features for ex1 AE
└── FULL_SIGNAL_UNSUPERVISED_REPRODUCIBILITY.md  # This document
```

**No** `requirements.txt`, `environment.yml`, or `pyproject.toml` is present in the repository as of this writing (see §3 and §21).

---

## 3. Dependencies and compute environment

### Required Python packages (inferred from imports)

| Package | Role |
|---------|------|
| `torch` | LSTM AE, CUDA training/inference |
| `numpy` | Arrays, windowing, circular feed distances |
| `pandas` | Time series tables, parquet I/O |
| `scikit-learn` | `StandardScaler` |
| `matplotlib` | Feature and recon-error plots |
| `pyarrow` / parquet engine | Reading/writing parquet (via pandas) |

### Hard compute constraint

```python
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required — ... (no CPU fallback).")
DEVICE = torch.device("cuda")
```

**Implication:** Training and artifact loading that restore models to `DEVICE` require a CUDA-capable GPU. There is no documented CPU path.

### Random seeds

```python
RANDOM_STATE = 42
torch.manual_seed(RANDOM_STATE)
torch.cuda.manual_seed_all(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
```

**Not set:** `torch.backends.cudnn.deterministic`, `torch.use_deterministic_algorithms`, DataLoader `generator` / `worker_init_fn`, or a fixed PyTorch / CUDA / driver version pin. Batch shuffle order is therefore **only partially controlled**.

### Observed runtime environment (developer machine)

- OS: Windows 10/11  
- Python: 3.14 (path used in local runs)  
- GPU: NVIDIA GeForce RTX 5090 (from prior training logs)

---

## 4. Data: inputs, schema, provenance

### 4.1 Primary input

| Field | Value |
|-------|--------|
| Path (hard-coded) | `C:\Users\dror\Projects\EarlyDetection\data\combined.parquet` |
| Constant | `DATA_PATH` |
| Observed rows | 254,936 |
| Observed time span | `2025-03-28 02:33:32` → `2025-04-14 19:27:02` |

### 4.2 Columns present in `combined.parquet`

| Column group | Names | Used by this script? |
|--------------|-------|----------------------|
| Time | `time` | Yes |
| Raw channels | `Ch0` … `Ch5` | Yes → feature `signal` |
| Cyclic clock | `sin_time`, `cos_time` | Yes (as-is from parquet) |
| Per-channel time since feed | `time_since_feeding_ch0` … `_ch5` | Yes |
| Feeding flags in parquet | `is_feeding_tank1/2/3` | **Overwritten** at runtime from schedule |
| Other | `day_number`, `minutes_since_prev_feeding`, `tank*_mean`, `tank*_diff` | **Not used** by AE |

### 4.3 Sampling rate (assumed)

Code comments and duration calculations assume **Δt ≈ 6 seconds**:

\[
T_{\text{window}} = \texttt{SEQ\_LEN} \times 6\,\text{s} = 256 \times 6 = 1536\,\text{s} \approx 25.6\,\text{min}
\]

\[
\Delta t_{\text{stride}} = \texttt{STRIDE} \times 6\,\text{s} = 60\,\text{s} \approx 1\,\text{min}
\]

**Provenance gap:** The script does not verify median `diff(time)` against 6 s. For publication, report the empirical sampling interval and any gaps/interpolation applied when building `combined.parquet` (that upstream builder is **not** in this script).

### 4.4 Day exclusion

After load:

```python
df = df[df["time"].dt.normalize() != pd.Timestamp("2025-03-28")]
```

**What:** Drop the entire calendar day 2025-03-28.  
**Why (inferred):** Incomplete / atypical first day in the file (data starts mid-day 02:33).  
**Effect:** Training never sees that day; any documentation must state this exclusion explicitly.

### 4.5 Upstream provenance (critical for full reproducibility)

`combined.parquet` is treated as given. Columns `sin_time`, `cos_time`, and `time_since_feeding_ch*` must already exist. **How** those were computed (definition of “previous feeding”, units of `time_since_feeding`, timezone) is **not defined inside** `full_signal_unsupervised.py`. Before publication, document or version-control the parquet builder.

---

## 5. Experimental design and tank mapping

### Channel ↔ tank

```python
TANK_CHANNELS = {
    1: ["Ch0", "Ch1"],
    2: ["Ch2", "Ch3"],
    3: ["Ch4", "Ch5"],
}
SCORE_TANKS = [1, 2, 3]
```

- **One LSTM AE per channel** (six models total), not one model per tank.  
- Tank identity is stored in results for aggregation/plotting only.  
- Default diagnostic plots use one channel per tank: `PLOT_CHANNELS = ["Ch0", "Ch2", "Ch4"]`.

### Why per-channel models

Each channel may have different gain, noise, and baseline. Independent `StandardScaler` + AE avoids forcing a shared latent scale. Cost: six trainings and no explicit sharing of tank-level structure.

---

## 6. Feeding definition and masking

### 6.1 Scheduled feed times (minutes past midnight)

```python
TANK_FEED_MINUTES = {
    1: [8*60+20, 13*60+20, 15*60+20],  # 08:20, 13:20, 15:20
    2: [9*60+20, 13*60+20, 16*60+20],  # 09:20, 13:20, 16:20
    3: [8*60+20, 11*60+20, 17*60+20],  # 08:20, 11:20, 17:20
}
FEEDING_FLAG_HALF_WINDOW_MIN = 100
```

### 6.2 Circular clock distance

For clock minutes \(m \in [0, 1440)\) and scheduled feed minutes \(\{f_k\}\):

\[
d(m, f_k) = \min\big(|m - f_k|,\; 1440 - |m - f_k|\big)
\]

\[
\texttt{is\_feeding}(m) =
\begin{cases}
1 & \text{if } \min_k d(m,f_k) \le 100 \\
0 & \text{otherwise}
\end{cases}
\]

Implemented in `is_feeding_within_window`. Flags are **recomputed every run** and overwrite parquet columns (`is_feeding_tank{1,2,3}`), so stale parquet flags cannot silently change results.

### 6.3 Comment vs code inconsistency (document carefully)

The inline comment says:

> `# ±65 min (±50 + 15 before/after)`

but the constant is **`FEEDING_FLAG_HALF_WINDOW_MIN = 100`**.

**Publication action:** Treat **100 minutes** as the implemented half-window unless the code is changed; fix the comment or the constant so they agree.

### 6.4 Window-level non-feeding rule

A window \(X \in \mathbb{R}^{T \times F}\) with \(T=\texttt{SEQ\_LEN}\) is **non-feeding** iff:

\[
\max_{t=1\ldots T} X_{t,\texttt{is\_feeding}} \le 0
\]

(`window_is_non_feeding`). Any single feeding timestep excludes the whole window from train/val (and from scoring when `SCORE_NON_FEEDING_ONLY=True`).

### 6.5 Why exclude feeding

| Goal | Mechanism |
|------|-----------|
| Avoid learning to reconstruct feed peaks | `TRAIN_NON_FEEDING_ONLY=True` |
| Avoid plotting feed-driven error spikes as disease | `SCORE_NON_FEEDING_ONLY=True` |
| Still provide a binary context feature when present | `is_feeding` is an input feature (always 0 on kept windows under current scoring) |

**Methodological note:** When only non-feeding windows are scored, the `is_feeding` feature is constantly 0 on the evaluation set. It remains in the architecture for consistency / possible future scoring of feeding windows.

---

## 7. Feature engineering

### 7.1 Feature vector (per timestep)

\[
\mathbf{x}_t =
\big[
\underbrace{s_t,\; \tau_t,\; \sin\theta_t,\; \cos\theta_t}_{\text{scaled}},\;
\underbrace{f_t}_{\text{unscaled 0/1}}
\big]
\]

| Symbol | Column | Meaning |
|--------|--------|---------|
| \(s_t\) | `signal` | Channel amplitude (`Ch*`) |
| \(\tau_t\) | `time_since_feeding` | From `time_since_feeding_ch{idx}` in parquet |
| \(\sin\theta_t,\cos\theta_t\) | `sin_time`, `cos_time` | Cyclic time-of-day (precomputed) |
| \(f_t\) | `is_feeding` | Schedule mask (§6) |

`FEAT_NAMES = ["signal", "time_since_feeding", "sin_time", "cos_time", "is_feeding"]`  
`N_FEATURES = 5`

### 7.2 Wide → long reshape

`to_long(df, channels, is_feeding_col)` builds one long table per tank with columns:

`time, channel, signal, time_since_feeding, sin_time, cos_time, is_feeding`

Each tank uses its own `is_feeding_tank{k}` column; channels in the same tank share the tank feed mask.

### 7.3 What is *not* engineered here

- Cyclic features are **not** recomputed from `time` in this script (unlike `ex1.py`).  
- `time_since_feeding` is **not** recomputed from `TANK_FEED_MINUTES` here — it comes from parquet.  
  **Risk:** Parquet’s notion of “last feed” may differ from the ±100 min schedule mask used for `is_feeding`. Document or unify these definitions before publication.

---

## 8. Windowing

### Implementation

`make_windows` uses `numpy.lib.stride_tricks.sliding_window_view` then strides by `STRIDE`:

```text
Input:  feat_mat shape (N, F)
Output: X shape (n_windows, SEQ_LEN, F) float32
```

Window **end time** (used for all chronological masks) is the timestamp of the last sample in the window:

```python
ends = starts + SEQ_LEN - 1
t_end = times.iloc[ends]
```

`start_row_index` is saved for traceability back to the long table.

### Parameters

| Constant | Value | Approx. duration @ 6 s |
|----------|-------|-------------------------|
| `SEQ_LEN` | 256 | 25.6 min |
| `STRIDE` | 10 | 1.0 min between window starts |

### Why these lengths

- **SEQ_LEN ≈ 25 min** captures multi-minute dynamics without covering an entire feed cycle alone.  
- **STRIDE ≈ 1 min** densifies the error time series for daily integrals / plots while reducing compute vs stride 1.

Overlapping windows are **not independent**; effective sample size for inference is smaller than `n_windows`. Report this in statistical sections.

---

## 9. Train / validation / unseen / sick splits

### 9.1 Calendar cutoffs (hard-coded)

```python
HEALTHY_BEFORE = pd.Timestamp("2025-04-01")  # train/val only for time < this
SICK_AFTER     = pd.Timestamp("2025-04-10")  # metrics / marker only
```

### 9.2 Healthy chronological holdout (`val_frac=0.15`)

`healthy_train_val_ends(times, HEALTHY_BEFORE, val_frac=0.15)`:

1. Take unique timestamps with `time < HEALTHY_BEFORE`, sorted.  
2. `n_train = round(0.85 * n_healthy)` (clamped so ≥1 val point remains).  
3. `t_train_end` = timestamp at index `n_train - 1`.  
4. `t_val_end` = last healthy timestamp.

**Recorded in last saved `artifacts/full_signal_ae/meta.json`:**

| Key | Value |
|-----|--------|
| `t_train_end` | `2025-03-31 13:11:56` |
| `t_val_end` | `2025-03-31 23:59:56` |
| `HEALTHY_BEFORE` | `2025-04-01 00:00:00` |
| `SICK_AFTER` | `2025-04-10 00:00:00` |

### 9.3 Window assignment (after non-feeding filter)

Let \(t\) be window end time, \(W_{\mathrm{nf}}\) the non-feeding window set.

| Split | Rule |
|-------|------|
| `train` | \(t \le t_{\text{train\_end}}\) and \(W_{\mathrm{nf}}\) |
| `val` | \(t_{\text{train\_end}} < t \le t_{\text{val\_end}}\) and \(W_{\mathrm{nf}}\) |
| `unseen` | \(t \ge \texttt{HEALTHY\_BEFORE}\) and \(W_{\mathrm{nf}}\) |
| `other` | Remaining (e.g. healthy period gaps if any) |

**Sick subset (reporting only):** rows with `time >= SICK_AFTER` (subset of unseen under current cutoffs).

### 9.4 What this is *not*

- Not random K-fold CV.  
- Not subject/tank hold-out CV (all tanks train independently but each uses the same calendar rule).  
- `SICK_AFTER` does **not** affect training.

### 9.5 Why chronological split

Prevents the model from training on future healthy dynamics that would leak information about the evaluation period. Validation is the **last 15% of healthy time**, so early stopping reflects recent healthy behavior, not a random mix.

---

## 10. Scaling and leakage controls

### Per-channel `StandardScaler`

Continuous columns `["signal", "time_since_feeding", "sin_time", "cos_time"]` are standardized.

**Fit mask (per channel):**

```text
(time <= t_train_end) AND (is_feeding == 0)   # row-level, not window-level
```

**Transform:** applied to the **entire** channel series (including val/unseen/feeding rows) before windowing.

`is_feeding` is **not** scaled; concatenated as raw 0/1.

### Leakage assessment

| Risk | Status |
|------|--------|
| Scaler fit on unseen/sick | **Mitigated** — fit only on train-period non-feeding rows |
| Scaler fit on feeding peaks | **Mitigated** — feeding rows excluded from fit |
| Val used in scaler | **Mitigated** — val times are after `t_train_end` |
| Label leakage into loss | **N/A** — unsupervised MSE |
| Threshold tuned on unseen | **Depends** — default `THRESHOLD_PERCENTILE=0` uses **train** recon MSE only (good); changing percentile and recomputing on mixed splits would leak |

---

## 11. Model architecture

### Keras-style seq2seq LSTM AE

```text
Input  (B, T=256, F=5)
  → LSTM(64)          # enc1, returns full sequence
  → LSTM(32)          # enc2, take final hidden state z ∈ R^{32}
  → RepeatVector(T)   # broadcast z to (B, T, 32)
  → LSTM(32)          # dec1
  → LSTM(64)          # dec2
  → Linear(F)         # per-timestep reconstruction
Output (B, T, F)
```

PyTorch class: `LSTMAutoencoder`.

Approximate parameter count (printed at train time): **~64,581**.

### Why this architecture

- Sequence-to-sequence AE is a standard anomaly detector for temporal data.  
- Bottleneck dimension 32 forces compression of 256×5 inputs.  
- Matches a common Keras tutorial pattern (`LSTM → LSTM → RepeatVector → LSTM → LSTM → Dense`), easing cross-framework comparison.

### Device

All parameters and batches are required to live on CUDA (`assert batch.is_cuda`).

---

## 12. Loss, optimization, and training procedure

### Loss

\[
\mathcal{L} = \frac{1}{B\,T\,F}\sum_{b,t,f}\big(\hat{x}_{b,t,f} - x_{b,t,f}\big)^2
= \texttt{nn.MSELoss()}
\]

Reconstruction targets **all five features**, not signal alone. Training therefore spends capacity on cyclic time and `time_since_feeding` as well as amplitude.

### Optimizer

- Adam, `LR = 1e-3`  
- Batch size `128`  
- Shuffle `True` on train DataLoader  

### Early stopping

- Monitor: validation MSE  
- Improvement if `val_loss < best_val - 1e-8`  
- Patience: `PATIENCE = 1000`  
- Max epochs: `EPOCHS = 1000`  
- Restore best `state_dict` after loop  

With patience = epochs, early stopping rarely fires unless val fails to improve for the entire budget; effectively often trains up to 1000 epochs or until wait fills.

### Training data only

`train_ae(model, X_train, X_val)` with **non-feeding** windows only when `TRAIN_NON_FEEDING_ONLY=True`.

---

## 13. Scoring and reconstruction metrics

### Per-window overall MSE

\[
\texttt{recon\_mse}_i =
\frac{1}{T F}\sum_{t=1}^{T}\sum_{f=1}^{F}\big(\hat{X}_{i,t,f} - X_{i,t,f}\big)^2
\]

### Per-feature MSE

\[
\texttt{feat\_mse}_{i,f} =
\frac{1}{T}\sum_{t=1}^{T}\big(\hat{X}_{i,t,f} - X_{i,t,f}\big)^2
\]

`signal_mse` = feature MSE for `"signal"` (used in printed summary tables).

### Scoring mask

```python
score_mask = nf_win if SCORE_NON_FEEDING_ONLY else ones
```

Current default: **score only non-feeding windows**. Results tables then have `is_feeding_window == 0` for all rows.

### Console summaries

For each channel, mean `signal_mse` is printed for splits `train`, `val`, `unseen`, and for `time >= SICK_AFTER`.

---

## 14. Thresholding and “anomaly” definition

### Threshold

\[
\tau_c = \operatorname{Percentile}_{p}\big(\{\texttt{recon\_mse}_i : i \in \text{train},\; \text{channel}=c\}\big)
\]

with `THRESHOLD_PERCENTILE = p = 0` ⇒ **minimum** train recon MSE.

Stored in `artifacts/full_signal_ae/thresholds.json` (example from last run):

| Channel | Threshold (P0) |
|---------|----------------|
| Ch0 | ≈ 0.000191 |
| Ch1 | ≈ 0.000432 |
| Ch2 | ≈ 0.000692 |
| Ch3 | ≈ 0.001014 |
| Ch4 | ≈ 0.001077 |
| Ch5 | ≈ 0.000673 |

### Excess and daily excess AUC

For each window:

\[
e_i = \max(0,\; \texttt{recon\_mse}_i - \tau_c)
\]

Approximate time step in days \(\Delta_i\) from consecutive window end times; contribution \(e_i \Delta_i\). Sum per calendar day → daily excess AUC; then roll with `ROLLING_DAYS = 3`.

**Note:** `EXCESS_SLIDING_WINDOW = "6h"` is defined but **currently unused** inside `plot_all_channels_excess_auc` (`del sliding_window`). Daily aggregation is what is implemented.

### Interpretation caution

With \(p=0\), **almost every** non-train window can exceed \(\tau_c\). Anomaly **counts** at P0 are not clinically meaningful as false-positive rates; they mainly drive the excess-AUC curve. For manuscript results, prefer:

- Continuous recon MSE / signal MSE trends, and/or  
- A higher percentile (e.g. 95/99) chosen on train **before** looking at sick data, and/or  
- Pre-registered thresholds.

---

## 15. Plotting and secondary analyses

### Always (including `PLOT_ONLY`)

1. Build long features via `load_feature_long`.  
2. `plot_non_feeding_signal` — raw `signal` where `is_feeding==0`.  

### After train or load

1. Recompute plot thresholds from saved train scores (`thresholds_from_results`).  
2. `results_for_plot` drops feeding windows if present in older artifacts.  
3. `plot_all_channels_excess_auc`:
   - Top panel: 3-day rolling daily excess AUC for `PLOT_CHANNELS`
   - Lower panels: recon MSE vs time per plotted channel
   - Blue `axvspan` from first data day through `t_train_end` (trained-on region)

### Helper plots defined but not always called in `__main__`

- `plot_recon_histograms`  
- `plot_daily_means_no_rolling`  
- `plot_features` (all five features)

### Mode flags

| Flag | Effect |
|------|--------|
| `PLOT_ONLY=True` | Skip training; `load_artifacts`; plot + optionally re-export filtered recon CSV |
| `PLOT_ONLY=False` | Full train → `save_artifacts` → plot |

---

## 16. Artifacts: files written and loaded

**Directory:** `C:\Users\dror\Projects\EarlyDetection\artifacts\full_signal_ae`  
**Constant:** `ARTIFACT_DIR`

| File | Contents |
|------|----------|
| `models/Ch{0-5}.pt` | `state_dict`, `seq_len`, `n_features` |
| `scalers/Ch{0-5}.pkl` | sklearn `StandardScaler` pickle |
| `thresholds.json` | Per-channel float thresholds |
| `results.parquet` | Full per-window result table |
| `reconstruction_errors.csv` / `.parquet` | Subset columns for analysis |
| `meta.json` | Cutoffs, SEQ_LEN, STRIDE, tank map, `t_train_end`, `t_val_end`, flags |

### Result columns

`time, start_row_index, channel, tank, recon_mse, signal_mse, is_feeding_window, split`

---

## 17. Exact execution pipeline (raw → results)

### Prerequisites

1. CUDA GPU + PyTorch with CUDA.  
2. `data/combined.parquet` present with required columns (§4).  
3. Write access to `artifacts/full_signal_ae/`.

### Training run

1. Set in `full_signal_unsupervised.py`:
   - `PLOT_ONLY = False`
   - Confirm cutoffs, feed schedule, `FEEDING_FLAG_HALF_WINDOW_MIN`, seeds, epochs.
2. Run:

```bash
python full_signal_unsupervised.py
```

3. Pipeline steps inside the script:

```text
Load parquet
→ Recompute is_feeding_tank* from TANK_FEED_MINUTES (±100 min)
→ Drop 2025-03-28
→ Compute t_train_end, t_val_end from healthy timestamps
→ Plot non-feeding signal
→ For each tank / channel:
      Fit StandardScaler on train∩non-feeding rows
      Build (N,5) feature matrix
      Window to (n,256,5)
      Select non-feeding windows
      Train LSTM AE (Adam, MSE, early stopping)
      Score non-feeding windows
      Compute P0 threshold on train recon_mse
      Store results DataFrame
→ save_artifacts(...)
→ Plot excess AUC + recon MSE timelines
```

### Plot-only run

1. `PLOT_ONLY = True`  
2. Run the same script → loads artifacts → replots (thresholds recomputed from train split in `results.parquet`).

### Downstream comparison (optional)

`error.py` can compare this experiment’s `reconstruction_errors.csv` to the ex1 AE errors (different calendar and channel naming; remapping documented in that script).

---

## 18. Hyperparameter and constant registry

| Name | Value | Role |
|------|-------|------|
| `DATA_PATH` | `...\data\combined.parquet` | Input |
| `ARTIFACT_DIR` | `...\artifacts\full_signal_ae` | Output |
| `PLOT_ONLY` | `True`/`False` | Skip train |
| `HEALTHY_BEFORE` | `2025-04-01` | End of healthy train/val era |
| `SICK_AFTER` | `2025-04-10` | Sick reporting marker |
| `FEEDING_FLAG_HALF_WINDOW_MIN` | `100` | ± minutes around schedule |
| `SEQ_LEN` | `256` | Window length |
| `STRIDE` | `10` | Window stride |
| `N_FEATURES` | `5` | Feature dim |
| `TRAIN_NON_FEEDING_ONLY` | `True` | Train/val mask |
| `SCORE_NON_FEEDING_ONLY` | `True` | Score/plot mask |
| `EPOCHS` | `1000` | Max epochs |
| `PATIENCE` | `1000` | Early-stop patience |
| `BATCH_SIZE` | `128` | Minibatch |
| `LR` | `1e-3` | Adam learning rate |
| `RANDOM_STATE` | `42` | Seeds |
| `THRESHOLD_PERCENTILE` | `0` | Train percentile → τ |
| `ROLLING_DAYS` | `3` | Excess AUC smooth |
| `EXCESS_SLIDING_WINDOW` | `"6h"` | Defined, unused in plot |
| `PLOT_CHANNELS` | `Ch0,Ch2,Ch4` | Plot subset |
| `FEATURE_PLOT_STRIDE` | `10` | Downsample feature plots |
| `HIST_BINS` | `60` | Histogram helper |
| `val_frac` | `0.15` | Healthy holdout fraction |
| Encoder/decoder widths | `64`, `32` | LSTM sizes |
| Assumed Δt | `6 s` | Duration conversions |

---

## 19. Related scripts and how they interact

```text
data/combined.parquet
        │
        ▼
full_signal_unsupervised.py ──► artifacts/full_signal_ae/*
        │
        └──────────────► error.py ◄──── artifacts/ex1/*  ◄── full_signal_unsupervised_ex1.py
                                              ▲
                                         ex1_features.parquet
                                              ▲
                                           ex1.py
```

| Script | Relation to this pipeline |
|--------|---------------------------|
| `full_signal_unsupervised_ex1.py` | Same AE architecture; different data era, channel names (Ch1–Ch6), peak-based feeding + pad, train = first `TRAIN_DAYS` |
| `ex1.py` | Builds ex1 long features; **not** used by this script |
| `error.py` | Post-hoc recon MSE comparison (integrals with gap skipping) |
| `feeding_pipline.py` / OC-SVM / XGB | Parallel **feeding-window** analysis track; different features and labels |

**Channel name offset:** ex1 `Ch1`↔ex2 `Ch0`, …, ex1 `Ch6`↔ex2 `Ch5` when comparing tanks across experiments.

---

## 20. Assumptions

1. **Sampling** is regular at ~6 s (or close enough that SEQ_LEN/STRIDE time interpretations hold).  
2. **Scheduled feeds** occurred at the listed clock times every day; no missed/extra feeds in the mask.  
3. **Healthy before 2025-04-01** and **sick after 2025-04-10** are scientifically justified cutoffs (clinical / husbandry ground truth lives outside this repo).  
4. **Non-feeding healthy** dynamics are stationary enough for an AE trained on late March to represent “normal.”  
5. Elevated recon error after cutoff reflects biological change rather than sensor drift, tank maintenance, or feed-schedule changes.  
6. Reconstructing **all features** (not signal-only loss) is desirable for the scientific claim.  
7. CUDA numeric behavior is acceptable for reported metrics (no bit-exact reproducibility claim).

---

## 21. Reproducibility risks and publication checklist

### Critical / high

| Issue | Detail | Recommended fix |
|-------|--------|-----------------|
| No dependency lockfile | No `requirements.txt` / conda env | Pin `torch`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, CUDA toolkit |
| Absolute Windows paths | `DATA_PATH`, `ARTIFACT_DIR` | Relative paths or config file / CLI args |
| Comment ≠ constant for feed window | Comment ±65 vs code ±100 | Align and cite the value used in the paper |
| Parquet provenance undocumented | `sin_time`, `cos_time`, `time_since_feeding_*` origin | Publish builder script + unit definitions |
| Possible feed-definition mismatch | Schedule mask vs parquet `time_since_feeding` | Recompute both from one schedule definition |
| P0 threshold | Near-100% “anomaly” rates | Use pre-registered high percentile or continuous metrics |
| Partial seeding | cuDNN / shuffle nondeterminism | Deterministic flags + report GPU/driver |
| Day drop hard-coded | `2025-03-28` | Justify in methods; make configurable |
| `is_feeding` feature useless under SCORE_NON_FEEDING_ONLY | Always 0 at score time | Abandon feature, or score feeding separately with clear narrative |

### Medium

| Issue | Detail |
|-------|--------|
| Overlapping windows | Inflated n; need effective-sample or block bootstrap discussion |
| Val = last 15% healthy only | Sensitive to end-of-healthy quirks |
| Patience = 1000 with epochs = 1000 | Early stopping largely inert |
| `EXCESS_SLIDING_WINDOW` unused | Dead config; remove or implement |
| Meta.json incomplete | Does not store `FEEDING_FLAG_HALF_WINDOW_MIN`, `LR`, seeds, package versions |
| Pickle scalers | Prefer `joblib` + sklearn version pin; security/version fragility |
| No unit tests | Windowing, circular feed distance, split edges unverified |

### Data-leakage checklist (current defaults)

- [x] Scaler fit on train non-feeding only  
- [x] Train/val windows exclude feeding  
- [x] Threshold from train split only  
- [x] Unseen starts at `HEALTHY_BEFORE`  
- [ ] Confirm parquet features were not engineered using post-cutoff information (upstream!)  
- [ ] Confirm `SICK_AFTER` / `HEALTHY_BEFORE` were not tuned by peeking at recon curves (researcher degrees of freedom)

### Manuscript reporting minimum

1. Sensor type, sampling rate, preprocessing to `combined.parquet`.  
2. Exact feed schedule and ±100 min mask with circular distance.  
3. Feature list and scaling protocol.  
4. Window length/stride and non-feeding window rule.  
5. Architecture diagram + parameter count.  
6. Train/val cut timestamps (`t_train_end`, `t_val_end`).  
7. Loss, optimizer, epochs, patience, seed, GPU.  
8. Definition of recon MSE and any threshold/AUC.  
9. Explicit statement that feeding periods are excluded from train and score.  
10. Software versions and path to frozen artifacts / checksums of parquet + `*.pt`.

---

## 22. Equations and pseudocode appendix

### Pseudocode (single channel)

```
load df
df.is_feeding ← schedule_mask(df.time, feeds_tank, half_window=100)
drop day 2025-03-28
(t_train_end, t_val_end) ← healthy_split(df.time, HEALTHY_BEFORE, val_frac=0.15)

rows_fit ← (time ≤ t_train_end) ∧ (is_feeding = 0)
scaler.fit(df[rows_fit][cont_cols])
X_feat ← [scaler.transform(cont), is_feeding]

windows ← sliding_window(X_feat, len=256, stride=10)
keep ← windows with all is_feeding = 0
train ← keep with t_end ≤ t_train_end
val   ← keep with t_train_end < t_end ≤ t_val_end

model ← LSTM_AE(T=256, F=5)
train MSE(model(windows), windows) on train; early-stop on val
scores ← MSE(model(keep), keep)          # if SCORE_NON_FEEDING_ONLY
τ ← percentile(scores[train], 0)
```

### Circular feed mask

```
minutes ← hour*60 + minute + second/60
for each feed f in schedule:
    d ← min(|minutes - f|, 1440 - |minutes - f|)
is_feeding ← (min_f d ≤ 100)
```

### Excess daily AUC (as implemented)

```
excess ← max(0, recon_mse - τ)
Δdays[0] ← median(Δdays[1:])
Δdays[i] ← (t[i] - t[i-1]) in days
daily_auc[day] ← sum(excess * Δdays for windows ending that day)
plot rolling_mean(daily_auc, window=3 days)
```

---

## Document maintenance

When changing `full_signal_unsupervised.py`, update at least:

1. §18 constant registry  
2. §6 feed half-window (if changed)  
3. §16 artifact schema  
4. §21 risks if a new leakage path or hard-code is introduced  
5. `meta.json` example values after a fresh training run  

**Suggested citation pointer for methods text:**  
“Unsupervised LSTM autoencoder on non-feeding windows; healthy period before 2025-04-01; scheduled feeding mask ±100 min; window 256 samples (~25.6 min) stride 10; per-channel StandardScaler and model; reconstruction MSE scored on non-feeding windows only.”

---

*End of reproducibility document.*
