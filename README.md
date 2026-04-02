# 1D Time-Series Diffusion Repository
**DDPM baseline + two RGDM backends for synthetic 1D multiscale signals**

---

## Overview

This repository contains a full 1D diffusion workflow for synthetic time-series generation and analysis. The codebase includes:

- a **standard DDPM baseline** in 1D,
- **two RGDM implementations**:
  - a **current soft-mask / hybrid RGDM backend**,
  - an **older projected hard-cutoff RGDM backend**,
- several **synthetic datasets**, including RG-friendly spectral datasets,
- training, sampling, checkpoint evaluation, trajectory analysis, cutoff selection, and RG-assumption diagnostics.

The project works on tensors of shape:

- single sample: `(C, L)`
- batch: `(B, C, L)`

where:
- `B` = batch size
- `C` = number of channels
- `L` = signal length

The central question is whether an RG-inspired coarse-to-fine diffusion process can exploit multiscale spectral structure more explicitly than a standard DDPM.

---

## Main components

### DDPM
The DDPM baseline uses:

- a 1D UNet denoiser,
- a standard linear scalar beta schedule,
- white Gaussian noising in signal space,
- standard DDPM reverse sampling.

### RGDM
The RGDM side uses DCT-space structure rather than uniform signal-space noise.

This repository currently contains **two RGDM backends**:

#### 1. `rgdm_diffusion_1d.py` (**current backend**)
This is the **full-input soft-mask RGDM**.

Main ideas:
- the model sees the **full noisy signal** `x_t`,
- diffusion is still defined spectrally in DCT space,
- visibility is controlled by **soft sampling/loss masks**,
- training mixes:
  - an RG-visible spectral denoising loss,
  - a full-band auxiliary denoising loss,
- reverse sampling can interpolate between:
  - a more RG-constrained branch,
  - a more DDPM-like full-band branch.

This backend is controlled by arguments such as:
- `visible_loss_weight`
- `fullband_loss_weight`
- `mask_floor`, `mask_power`
- `sampling_mask_floor`, `sampling_mask_power`
- `loss_mask_floor`, `loss_mask_power`
- `reverse_rg_strength`
- `reverse_mean_mode`
- `reverse_noise_rg_strength`

#### 2. `rgdm_diffusion_1d_OLD.py` (**old backend**)
This is the **projected hard-cutoff RGDM**.

Main ideas:
- the signal is represented in DCT space,
- the model only sees the **currently visible low-frequency part**,
- training is done on projected noisy signals,
- reverse sampling is explicitly **shell-aware**:
  - visible low modes are reconstructed first,
  - newly opened spectral shells receive fresh stochastic noise.

This backend is closer to the original coarse-to-fine projected RG intuition and uses a simpler hard low-pass structure.

### Backend selection
The unified scripts support both RGDM implementations:

- `--rgdm_impl current`
- `--rgdm_impl old`

If omitted:
1. the script uses `rgdm_impl` from the config if present,
2. otherwise it defaults to `current`.

This applies to:
- `train_1d.py`
- `sample_1d.py`
- `eval_checkpoints_vs_ddpm.py`

---

## Datasets

All datasets are created through `timeseries_dataset.py`.

### 1. `synthetic_sines`
Real-space multiscale signals built from:
- several random sinusoids,
- optional linear trend,
- optional localized high-frequency burst,
- optional additive Gaussian noise.

This is a useful generic dataset, but it is **not especially RG-conformal** because bursts, trends, sparse mixtures, and per-sample normalization can induce:
- non-Gaussian DCT coefficients,
- stronger mode coupling,
- sample-dependent spectral distortions.

### 2. `synthetic_rg_field` (alias: `synthetic_rg_gaussian`)
An **RG-friendly spectral-first dataset**.

Construction:
1. sample DCT coefficients directly,
2. make them approximately independent Gaussian modes,
3. impose a target spectral law of the form  
   `Var[x_hat_k] = v / (k^2 + m^2)^(p/2)`,
4. inverse DCT back to signal space.

Optional controlled deviations from the strict Gaussian fixed-point setting:
- `shell_random_scale`
- `low_rank_scale`
- `signal_noise_std`

This is the cleanest sanity-check dataset for RGDM.

### 3. `synthetic_rg_hierarchical` (alias: `synthetic_rg_hierarchy`)
A **hierarchical RG-friendly spectral dataset**.

It starts from the same fixed-point spectral law as `synthetic_rg_field`, but adds **coarse-to-fine shell dependencies**:
- shell gains can depend on already visible lower modes,
- shell means can depend on coarser content,
- weak cross-shell correlations can be injected.

Important config fields:
- `shell_edges`
- `shell_gain_scale`
- `shell_mean_scale`
- `cross_shell_correlation_scale`
- `global_amplitude_jitter`
- `signal_noise_std`

This dataset is still RG-friendly, but less trivial than `synthetic_rg_field`.

### Normalization modes
Supported normalization modes:
- `none`
- `per_sample`
- `standardize`
- `global_std`

For RG-style experiments, `global_std` or `none` is usually the most stable choice.

---

## Core files

### `timeseries_dataset.py`
Main dataset factory and dataset definitions.

Contains:
- `SyntheticSineDataset`
- `SyntheticRGFieldDataset`
- `SyntheticHierarchicalRGFieldDataset`
- `get_timeseries_dataset(...)`

### `model_1d.py`
1D UNet denoiser shared by DDPM and RGDM.

Contains:
- sinusoidal timestep embeddings,
- residual blocks with timestep conditioning,
- optional self-attention,
- downsampling / upsampling blocks,
- `UNet1D`.

Recommended:
- keep signal length divisible by `2^(#downs)` for cleaner skip-connection behavior.

### `ddpm_diffusion_1d.py`
Standard DDPM implementation.

Contains:
- `DDPMDiffusionTrainer1D`
- `DDPMDiffusionSampler1D`

### `rgdm_diffusion_1d.py`
Current RGDM backend:
- soft visibility masks,
- full-input denoising,
- hybrid reverse mean.

### `rgdm_diffusion_1d_OLD.py`
Older RGDM backend:
- hard spectral masks,
- projected training input,
- shell-aware coarse-to-fine reverse sampling.

### `spectral_utils.py`
Shared spectral utilities.

Contains:
- batched 1D DCT / IDCT,
- DCT wavenumber grids `k`, `k^2`,
- low-pass masks,
- RG projections,
- colored-noise sampling helpers,
- spectral summaries.

> **Important:** DCT/IDCT require `torch-dct`.

### `metrics_1d.py`
Reusable evaluation helpers:
- average DCT magnitude / power,
- normalized spectra,
- spectral distances,
- autocorrelation curves and distances,
- summary statistics,
- diversity metrics,
- nearest-neighbor distance,
- spectral centroid / dominant mode / roughness helpers.

---

## Main scripts

### `train_1d.py`
Unified training script for DDPM and RGDM.

What it does:
- loads a JSON config,
- builds the dataset and UNet,
- trains the model,
- saves checkpoints,
- saves preview samples during training,
- supports both RGDM backends.

Useful arguments:
- `--config`
- `--preview_weights raw|ema`
- `--rgdm_impl current|old`

### `sample_1d.py`
Unified sampling script for DDPM and RGDM.

What it does:
- loads a trained checkpoint,
- rebuilds the corresponding sampler,
- generates samples,
- optionally saves the full reverse trajectory.

Useful arguments:
- `--config`
- `--ckpt`
- `--outdir`
- `--weights raw|ema`
- `--num_samples`
- `--return_all_steps`
- `--rgdm_impl current|old`

If `--return_all_steps` is used, the script saves:
- `trajectory.pt`
- `trajectory.png`

### `eval_checkpoints_vs_ddpm.py`
Main benchmark/evaluation script.

What it does:
- samples one or more checkpoints from a run,
- samples or loads a DDPM baseline,
- compares generated samples against real data,
- computes:
  - spectral metrics,
  - autocorrelation metrics,
  - diversity metrics,
  - nearest-neighbor metrics,
  - summary statistics,
- writes per-checkpoint JSON files and ranked CSV summaries.

Useful arguments:
- `--run_config`
- `--run_ckpt_dir` or `--run_ckpts`
- `--run_steps`
- `--weights raw|ema`
- `--ddpm_config`
- `--ddpm_ckpt` or `--ddpm_generated`
- `--outdir`
- `--rgdm_impl current|old`

Key outputs:
- sample previews for each checkpoint,
- `all_metrics.json`
- `summary.csv`
- `summary_noncollapsed.csv`

### `evaluate_spectra_1d.py`
Lightweight **spectral-only** evaluator for pre-generated `.pt` files.

Use this when you already have generated samples and only want:
- average DCT magnitude,
- average DCT power,
- log-power plots.

### `evaluate_metrics_1d.py`
Manual evaluator for pre-generated `.pt` files.

Compared with `evaluate_spectra_1d.py`, it adds:
- autocorrelation metrics,
- diversity metrics,
- nearest-neighbor distance,
- summary statistics.

Use this when you already have generated sample files and want richer real-vs-generated diagnostics without re-sampling checkpoints.

### `trajectory_metrics_1d.py`
Trajectory analysis utility.

What it does:
- loads `trajectory.pt` (typically created by `sample_1d.py --return_all_steps`),
- computes metrics along the reverse process,
- tracks:
  - spectral centroid,
  - dominant mode,
  - total variation,
  - low-mode energy fractions,
  - average autocorrelation snapshots,
- can optionally compare the trajectory against real samples from a dataset config.

### `analyze_rgdm_assumptions_1d.py`
Pre-training RG diagnostics for a dataset.

What it checks:
- whether the DCT basis approximately diagonalizes covariance,
- fixed-point spectrum fit `v / (k^2 + m^2)`,
- Gaussianity of DCT coefficients,
- coarse-to-fine low-pass reconstruction quality,
- predictability of newly opened spectral shells from visible modes,
- optional RG schedule forward/reverse consistency checks.

Use this script before training RGDM on a new dataset family or config.

### `calibrate_rgdm_params_1d.py`
Data-driven RGDM calibration script.

What it estimates:
- `fixed_point_m`
- `fixed_point_v`
- `k_cutoff`
- `T`
- `uv_cutoff_scale`
- `regulator`

It writes a JSON calibration file that can be copied back into an RGDM config.

### `select_cutoff_1d.py`
Cutoff proposal / ranking tool.

What it does:
- computes the average real DCT power spectrum,
- proposes `k_cutoff` values from cumulative energy targets,
- computes a simple elbow cutoff,
- can optionally rank generated sample files by spectral match.

### `summarize_results_1d.py`
Aggregator for evaluation outputs.

What it does:
- aggregates metric JSON files across runs / seeds,
- optionally includes trajectory summaries,
- writes grouped JSON / CSV summaries,
- ranks groups by a chosen metric.

## Configuration guide

### Common keys
Typical config fields shared by DDPM and RGDM:
- `method`
- `dataset`
- `n_samples`
- `signal_length`
- `channels`
- `normalize`
- `seed`
- `batch_size`
- `num_workers`
- `T`
- `beta_1`
- `beta_T`
- `ch`
- `ch_mult`
- `attn`
- `num_res_blocks`
- `dropout`
- `lr`
- `warmup`
- `min_lr_ratio`
- `ema_decay`
- `grad_clip`
- `total_steps`
- `log_step`
- `sample_step`
- `save_step`
- `sample_size`
- `clip_denoised`
- `logdir`

### Dataset-specific fields

#### `synthetic_sines`
- `min_components`, `max_components`
- `freq_low`, `freq_high`
- `amplitude_low`, `amplitude_high`
- `add_trend`, `trend_scale`
- `add_burst`, `burst_scale`
- `burst_freq_low`, `burst_freq_high`
- `burst_width_low`, `burst_width_high`
- `noise_std`

#### `synthetic_rg_field`
- `variance_scale`
- `mass`
- `profile_exponent`
- `remove_dc`
- `shell_edges`
- `shell_random_scale`
- `low_rank_scale`
- `signal_noise_std`
- `global_std_calibration_samples`

#### `synthetic_rg_hierarchical`
- everything from `synthetic_rg_field`, plus:
- `shell_gain_scale`
- `shell_mean_scale`
- `cross_shell_correlation_scale`
- `global_amplitude_jitter`

### RGDM fields shared by both backends
- `m0`
- `mL`
- `k_cutoff`
- `regulator`
- `reverse_noise_scale`

### Current RGDM backend fields (`rgdm_impl=current`)
The current backend may additionally use:
- `visible_loss_weight`
- `fullband_loss_weight`
- `mask_floor`, `mask_power`
- `sampling_mask_floor`, `sampling_mask_power`
- `loss_mask_floor`, `loss_mask_power`
- `reverse_rg_strength`
- `reverse_mean_mode`
- `reverse_noise_rg_strength`

### Old RGDM backend fields (`rgdm_impl=old`)
The old backend is simpler and may use fields such as:
- `shell_noise_scale`

### Important compatibility note
The unified scripts internally filter config kwargs against the selected backend class. That means:
- you can keep one broad config schema,
- unsupported RGDM-specific keys are ignored by scripts when the selected backend does not accept them.

---

## Typical workflow

A robust workflow is:

1. choose or build a dataset config,
2. optionally analyze RG assumptions with `analyze_rgdm_assumptions_1d.py`,
3. optionally calibrate RGDM hyperparameters with `calibrate_rgdm_params_1d.py`,
4. train a DDPM baseline,
5. train RGDM with `--rgdm_impl current` and/or `--rgdm_impl old`,
6. sample final checkpoints, optionally with `--return_all_steps`,
7. evaluate checkpoints against the DDPM baseline with `eval_checkpoints_vs_ddpm.py`,
8. inspect trajectories with `trajectory_metrics_1d.py`,
9. optionally aggregate multiple runs with `summarize_results_1d.py`.

---

## Recommended commands

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Analyze whether a dataset is RG-friendly

```bash
python analyze_rgdm_assumptions_1d.py \
  --config configs/your_rg_config.json \
  --outdir analyze_rgdm_assumptions_1d
```

### 3. Calibrate RGDM parameters from data

```bash
python calibrate_rgdm_params_1d.py \
  --config configs/your_rg_config.json \
  --out_json rgdm_calibration.json
```

### 4. Train a DDPM baseline

```bash
python train_1d.py \
  --config configs/your_ddpm_config.json \
  --preview_weights raw
```

### 5. Train current RGDM

```bash
python train_1d.py \
  --config configs/your_rgdm_config.json \
  --rgdm_impl current \
  --preview_weights raw
```

### 6. Train old RGDM

```bash
python train_1d.py \
  --config configs/your_rgdm_config.json \
  --rgdm_impl old \
  --preview_weights raw
```

### 7. Sample a trained model

```bash
python sample_1d.py \
  --config configs/your_config.json \
  --ckpt logs/your_run/ckpt/0004999.pt \
  --outdir samples/your_run \
  --weights ema
```

### 8. Save a full reverse trajectory

```bash
python sample_1d.py \
  --config configs/your_config.json \
  --ckpt logs/your_run/ckpt/0004999.pt \
  --outdir samples/your_run_traj \
  --weights ema \
  --return_all_steps
```

### 9. Analyze a saved trajectory

```bash
python trajectory_metrics_1d.py \
  --trajectory samples/your_run_traj/trajectory.pt \
  --outdir traj_metrics/your_run_traj \
  --config configs/your_config.json
```

### 10. Evaluate multiple checkpoints against DDPM

```bash
python eval_checkpoints_vs_ddpm.py \
  --run_config configs/your_rgdm_config.json \
  --run_ckpt_dir logs/your_rgdm_run/ckpt \
  --run_steps 0 500 1000 1500 2000 2500 3000 3500 4000 4500 4999 \
  --weights raw \
  --rgdm_impl current \
  --ddpm_config configs/your_ddpm_config.json \
  --ddpm_ckpt logs/your_ddpm_run/ckpt/0004999.pt \
  --outdir eval_rgdm_vs_ddpm
```

### 11. Evaluate pre-generated `.pt` files only

Spectra only:
```bash
python evaluate_spectra_1d.py \
  --config configs/your_config.json \
  --generated samples/runA/samples.pt samples/runB/samples.pt \
  --labels runA runB \
  --outdir spectral_eval
```

Full metrics:
```bash
python evaluate_metrics_1d.py \
  --config configs/your_config.json \
  --generated samples/runA/samples.pt samples/runB/samples.pt \
  --labels runA runB \
  --outdir eval_metrics_1d
```

### 12. Propose cutoff values from real spectra

```bash
python select_cutoff_1d.py \
  --config configs/your_rgdm_config.json \
  --outdir cutoff_selection_real
```

### 13. Aggregate multiple evaluation outputs

```bash
python summarize_results_1d.py \
  --inputs eval_runA eval_runB eval_runC \
  --outdir summarize_results_1d \
  --include_trajectory
```

---

## Output directories

### Training output
A typical training run writes:

```text
logs/<run_name>/
├── saved_config.json
├── ckpt/
│   ├── 0000000.pt
│   ├── 0000500.pt
│   └── ...
└── preview/
    ├── real_batch.png
    ├── 0000000.png
    ├── 0000000_samples.pt
    └── ...
```

### Sampling output
A typical sampling run writes:

```text
samples/<run_name>/
├── used_config.json
├── samples.pt
├── samples.png
├── trajectory.pt        # only if --return_all_steps
└── trajectory.png       # only if --return_all_steps
```

### Checkpoint evaluation output
`eval_checkpoints_vs_ddpm.py` typically writes:

```text
eval_<name>/
├── used_run_config.json
├── used_ddpm_config.json
├── all_metrics.json
├── summary.csv
├── summary_noncollapsed.csv
├── avg_dct_magnitude.png
├── avg_dct_power.png
├── avg_dct_power_log.png
├── avg_autocorrelation.png
├── std_histogram.png
├── pairwise_l2_histogram.png
└── samples/
    ├── ddpm_baseline_raw/
    ├── step_0000500_raw/
    ├── step_0001000_raw/
    └── ...
```

### RG assumption analysis output
`analyze_rgdm_assumptions_1d.py` typically writes:
- `summary.json`
- covariance / correlation plots,
- spectrum-fit plots,
- Gaussianity plots,
- reconstruction plots,
- shell predictability plots,
- optional schedule-consistency diagnostics.

### RGDM calibration output
`calibrate_rgdm_params_1d.py` writes a JSON file such as:
- `rgdm_calibration.json`

### Trajectory analysis output
`trajectory_metrics_1d.py` typically writes:
- `trajectory_metrics.json`
- `trajectory_avg_power.pt`
- `trajectory_avg_autocorr.pt`
- scalar evolution plots,
- autocorrelation snapshots,
- power snapshots.

---

## Practical notes

### `torch-dct` is mandatory for spectral code
Any script that uses DCT / IDCT requires:

```bash
pip install torch-dct
```

### Windows note
For Windows debugging / local runs, `num_workers = 0` is usually the safest setting.

### EMA vs raw weights
- for short sanity checks and overfit tests, `raw` weights are often more informative,
- for longer runs, `ema` weights can produce smoother sampling.

Relevant flags:
- `train_1d.py --preview_weights raw|ema`
- `sample_1d.py --weights raw|ema`
- `eval_checkpoints_vs_ddpm.py --weights raw|ema`

### Choosing which RGDM backend to use
Use:
- `--rgdm_impl current` for the soft-mask / hybrid backend,
- `--rgdm_impl old` for the projected hard-cutoff backend.

If omitted, the scripts look for `rgdm_impl` in the config, else default to `current`.

### Interpreting `k_cutoff`
`k_cutoff` is the final low-pass threshold of the RG schedule. It controls how aggressively the RG process restricts visible modes. It should be chosen from the data, not guessed from the smallest nonzero frequency.

Recommended strategy:
1. inspect the average real DCT power spectrum,
2. inspect cumulative energy,
3. use `select_cutoff_1d.py` for a first proposal,
4. use `calibrate_rgdm_params_1d.py` for a fuller RGDM config patch,
5. validate by training and comparing against DDPM.

---

## Current repository status

At this stage, the repository supports:

- a stable **1D DDPM baseline**,
- a stable **dual-backend RGDM workflow** (`current` + `old`),
- three dataset families:
  - `synthetic_sines`
  - `synthetic_rg_field`
  - `synthetic_rg_hierarchical`
- training / sampling / checkpointing,
- reverse-trajectory saving and analysis,
- pre-generated sample evaluation,
- checkpoint-vs-DDPM comparison,
- RG-assumption diagnostics,
- RGDM parameter calibration,
- cutoff proposal and ranking,
- aggregation of evaluation results across runs.
---

## Minimal quick-start

### DDPM
```bash
python train_1d.py --config configs/your_ddpm_config.json --preview_weights raw
python sample_1d.py --config configs/your_ddpm_config.json --ckpt logs/your_ddpm_run/ckpt/0004999.pt --outdir samples/your_ddpm_run --weights raw
```

### Current RGDM
```bash
python train_1d.py --config configs/your_rgdm_config.json --rgdm_impl current --preview_weights raw
python sample_1d.py --config configs/your_rgdm_config.json --ckpt logs/your_rgdm_run/ckpt/0004999.pt --outdir samples/your_rgdm_run --weights raw --rgdm_impl current
```

### Old RGDM
```bash
python train_1d.py --config configs/your_rgdm_config.json --rgdm_impl old --preview_weights raw
python sample_1d.py --config configs/your_rgdm_config.json --ckpt logs/your_rgdm_run/ckpt/0004999.pt --outdir samples/your_rgdm_run --weights raw --rgdm_impl old
```

### Trajectory analysis
```bash
python sample_1d.py --config configs/your_rgdm_config.json --ckpt logs/your_rgdm_run/ckpt/0004999.pt --outdir samples/your_rgdm_traj --weights raw --return_all_steps
python trajectory_metrics_1d.py --trajectory samples/your_rgdm_traj/trajectory.pt --outdir traj_metrics/your_rgdm_traj --config configs/your_rgdm_config.json
```

### Full checkpoint benchmark
```bash
python eval_checkpoints_vs_ddpm.py \
  --run_config configs/your_rgdm_config.json \
  --run_ckpt_dir logs/your_rgdm_run/ckpt \
  --weights raw \
  --rgdm_impl current \
  --ddpm_config configs/your_ddpm_config.json \
  --ddpm_ckpt logs/your_ddpm_run/ckpt/0004999.pt \
  --outdir eval_rgdm_vs_ddpm
```

---