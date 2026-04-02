'''
Evaluate multiple checkpoints from one training run against real data and a DDPM baseline.

What this script does:
- loads a run config and a DDPM baseline config
- samples one or more checkpoints from the run under evaluation
- samples or loads the DDPM baseline
- compares generated samples to real data with spectral, autocorrelation,
  diversity, nearest-neighbor, and collapse-guard metrics
- saves per-checkpoint sample previews, metrics JSON files, plots, and summary CSVs

Typical use:
    python eval_checkpoints_vs_ddpm.py \
      --run_config configs/rgdm_run.json \
      --run_ckpt_dir logs/rgdm_run/ckpt \
      --weights raw \
      --ddpm_config configs/ddpm_baseline.json \
      --ddpm_ckpt logs/ddpm_baseline/ckpt/0005000.pt \
      --outdir eval_rgdm_vs_ddpm

Evaluate only selected checkpoints:
    python eval_checkpoints_vs_ddpm.py \
      --run_config configs/rgdm_run.json \
      --run_ckpt_dir logs/rgdm_run/ckpt \
      --run_steps 1000 2000 3000 4000 5000 \
      --weights ema \
      --ddpm_config configs/ddpm_baseline.json \
      --ddpm_ckpt logs/ddpm_baseline/ckpt/0005000.pt \
      --outdir eval_rgdm_vs_ddpm

Load pre-generated DDPM samples instead of sampling them again:
    python eval_checkpoints_vs_ddpm.py \
      --run_config configs/rgdm_run.json \
      --run_ckpt_dir logs/rgdm_run/ckpt \
      --weights raw \
      --ddpm_config configs/ddpm_baseline.json \
      --ddpm_generated some_ddpm_samples.pt \
      --outdir eval_rgdm_vs_ddpm

Choose which RGDM backend to use explicitly:
    python eval_checkpoints_vs_ddpm.py ... --rgdm_impl current
    python eval_checkpoints_vs_ddpm.py ... --rgdm_impl old

If --rgdm_impl is omitted, the script uses cfg.rgdm_impl when present,
otherwise it defaults to 'current'.
'''

import os
import re
import csv
import glob
import json
import math
import argparse
import warnings
import inspect
import importlib
from pathlib import Path
from typing import Optional

import torch

try:
    from ml_collections import ConfigDict
except ImportError as exc:
    raise ImportError(
        "This script requires ml_collections. Install it with:\n"
        "pip install ml-collections"
    ) from exc

from timeseries_dataset import get_timeseries_dataset
from model_1d import UNet1D
from ddpm_diffusion_1d import DDPMDiffusionSampler1D
from metrics_1d import (
    average_dct_magnitude,
    average_dct_power,
    average_autocorrelation,
    autocorrelation_distance,
    summary_stats,
    spectral_distance,
    pairwise_l2_diversity,
    nearest_neighbor_distance,
    spectral_centroid_from_power,
    dominant_mode_from_power,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample multiple checkpoints from one run and evaluate them "
            "against real data and a DDPM baseline."
        )
    )
    parser.add_argument(
        "--run_config",
        type=str,
        required=True,
        help="JSON config of the run to evaluate (e.g. RGDM config).",
    )
    parser.add_argument(
        "--run_ckpts",
        type=str,
        nargs="*",
        default=None,
        help="Explicit checkpoint paths for the run under evaluation.",
    )
    parser.add_argument(
        "--run_ckpt_dir",
        type=str,
        default=None,
        help="Checkpoint directory for the run under evaluation.",
    )
    parser.add_argument(
        "--run_steps",
        type=int,
        nargs="*",
        default=None,
        help="Optional checkpoint steps to load from --run_ckpt_dir as STEP.pt.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="raw",
        choices=["ema", "raw"],
        help="Which weights to load from checkpoints.",
    )
    parser.add_argument(
        "--rgdm_impl",
        type=str,
        default=None,
        choices=["current", "old"],
        help=(
            "Which RGDM backend to use whenever a config has method='rgdm'. "
            "If omitted, uses cfg.rgdm_impl if present, otherwise 'current'."
        ),
    )
    parser.add_argument(
        "--ddpm_config",
        type=str,
        required=True,
        help="JSON config of the DDPM baseline.",
    )
    parser.add_argument(
        "--ddpm_ckpt",
        type=str,
        default=None,
        help="Optional DDPM checkpoint path. Mutually exclusive with --ddpm_generated.",
    )
    parser.add_argument(
        "--ddpm_generated",
        type=str,
        default=None,
        help="Optional pre-generated DDPM samples (.pt). Mutually exclusive with --ddpm_ckpt.",
    )
    parser.add_argument(
        "--ddpm_label",
        type=str,
        default="ddpm_baseline",
        help="Label used for the DDPM baseline.",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="eval_checkpoints_vs_ddpm",
        help="Directory where samples, plots, and metrics will be saved.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=256,
        help="Number of generated samples per checkpoint / DDPM baseline.",
    )
    parser.add_argument(
        "--sample_batch_size",
        type=int,
        default=128,
        help="Sampling chunk size to avoid OOM.",
    )
    parser.add_argument(
        "--sample_seed",
        type=int,
        default=0,
        help="Seed used before sampling each model for fair comparison.",
    )
    parser.add_argument(
        "--save_preview_max_plots",
        type=int,
        default=16,
        help="Maximum number of generated samples shown in per-checkpoint previews.",
    )
    parser.add_argument(
        "--num_real",
        type=int,
        default=256,
        help="Number of real samples drawn from the dataset.",
    )
    parser.add_argument(
        "--max_freq_bins",
        type=int,
        default=128,
        help="Maximum number of DCT bins shown / used in truncated distances.",
    )
    parser.add_argument(
        "--max_lag",
        type=int,
        default=32,
        help="Maximum lag for autocorrelation metrics and plots.",
    )
    parser.add_argument(
        "--pairwise_pairs",
        type=int,
        default=256,
        help="Number of random generated-sample pairs for diversity estimation.",
    )
    parser.add_argument(
        "--nn_chunk_size",
        type=int,
        default=128,
        help="Chunk size for nearest-neighbor distance computation.",
    )
    parser.add_argument(
        "--metrics_seed",
        type=int,
        default=0,
        help="Seed used for stochastic metric estimates.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override, e.g. cpu, cuda, cuda:0.",
    )
    parser.add_argument(
        "--sort_by",
        type=str,
        default="spectral_l2_truncated",
        help="Metric used to sort checkpoint summaries.",
    )
    parser.add_argument(
        "--descending",
        action="store_true",
        help="Sort descending instead of ascending.",
    )
    parser.add_argument(
        "--collapse_guard_min_std_ratio",
        type=float,
        default=0.20,
        help=(
            "Collapse guard threshold on generated mean per-sample std relative to real mean "
            "per-sample std. If gen_std / real_std < threshold, the row is flagged as collapsed "
            "and pushed to the bottom when sorting model-selection summaries. "
            "Set <= 0 to disable the guard."
        ),
    )
    return parser.parse_args()


def ensure_dir(path: str | Path) -> None:
    os.makedirs(path, exist_ok=True)


def load_config(config_path: str) -> tuple[ConfigDict, dict]:
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = json.load(f)
    return ConfigDict(raw_config), raw_config


def select_device(device_arg: Optional[str]) -> torch.device:
    if device_arg is not None:
        return torch.device(device_arg)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_rgdm_impl(cfg: ConfigDict, cli_rgdm_impl: str | None) -> str:
    if cli_rgdm_impl is not None:
        return cli_rgdm_impl
    return str(cfg.get("rgdm_impl", "current")).lower()


def load_rgdm_sampler_class(rgdm_impl: str):
    if rgdm_impl == "current":
        module_name = "rgdm_diffusion_1d"
    elif rgdm_impl == "old":
        module_name = "rgdm_diffusion_1d_OLD"
    else:
        raise ValueError(f"Unknown rgdm_impl: {rgdm_impl}")

    module = importlib.import_module(module_name)
    return module.RGDiffusionSampler1D, module_name


def _numeric_stem_key(path: str) -> tuple[int, str]:
    stem = Path(path).stem
    m = re.search(r"(\d+)", stem)
    if m is None:
        return (10**18, stem)
    return (int(m.group(1)), stem)


def discover_checkpoints(
    run_ckpts: Optional[list[str]],
    run_ckpt_dir: Optional[str],
    run_steps: Optional[list[int]],
) -> list[str]:
    if run_ckpts:
        paths = list(run_ckpts)
    else:
        if run_ckpt_dir is None:
            raise ValueError("Provide either --run_ckpts or --run_ckpt_dir.")
        if run_steps:
            paths = [os.path.join(run_ckpt_dir, f"{step:07d}.pt") for step in run_steps]
        else:
            paths = glob.glob(os.path.join(run_ckpt_dir, "*.pt"))

    if not paths:
        raise FileNotFoundError("No checkpoints found to evaluate.")

    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Missing checkpoint(s): {missing}")

    return sorted(paths, key=_numeric_stem_key)


def checkpoint_label(ckpt_path: str, weights: str) -> str:
    stem = Path(ckpt_path).stem
    m = re.search(r"(\d+)", stem)
    if m is not None:
        return f"step_{int(m.group(1)):07d}_{weights}"
    return f"{stem}_{weights}"


def build_model(cfg: ConfigDict) -> UNet1D:
    return UNet1D(
        T=cfg.T,
        in_channels=cfg.channels,
        out_channels=cfg.channels,
        ch=cfg.ch,
        ch_mult=tuple(cfg.ch_mult),
        attn=tuple(cfg.get("attn", [])),
        num_res_blocks=cfg.num_res_blocks,
        dropout=cfg.dropout,
    )


def _filtered_kwargs(cls, kwargs: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _warn_ignored_rgdm_kwargs(candidate_kwargs: dict, used_kwargs: dict, rgdm_impl: str) -> None:
    ignored = sorted(k for k in candidate_kwargs.keys() if k not in used_kwargs)
    if ignored:
        warnings.warn(
            f"The selected RGDM backend ('{rgdm_impl}') does not accept the following "
            f"RGDM config-driven arguments, so eval_checkpoints_vs_ddpm.py is ignoring them: {ignored}",
            stacklevel=2,
        )



def build_sampler(
    cfg: ConfigDict,
    model: torch.nn.Module,
    rgdm_impl: str | None = None,
) -> tuple[torch.nn.Module, str | None]:
    method = cfg.method.lower()

    if method == "ddpm":
        sampler = DDPMDiffusionSampler1D(
            model=model,
            beta_1=cfg.beta_1,
            beta_T=cfg.beta_T,
            T=cfg.T,
            signal_length=cfg.signal_length,
            channels=cfg.channels,
            clip_denoised=cfg.get("clip_denoised", True),
        )
        return sampler, None

    if method == "rgdm":
        resolved_impl = resolve_rgdm_impl(cfg, rgdm_impl)
        RGDiffusionSampler1D, module_name = load_rgdm_sampler_class(resolved_impl)

        candidate_kwargs = dict(
            model=model,
            T=cfg.T,
            signal_length=cfg.signal_length,
            beta_1=cfg.beta_1,
            beta_T=cfg.beta_T,
            m0=cfg.m0,
            mL=cfg.mL,
            k_cutoff=cfg.k_cutoff,
            channels=cfg.channels,
            regulator=cfg.get("regulator", "simple"),
            clip_denoised=cfg.get("clip_denoised", True),
            reverse_noise_scale=cfg.get("reverse_noise_scale", 1.0),
            shell_noise_scale=cfg.get("shell_noise_scale", 0.5),
            uv_cutoff_scale=cfg.get("uv_cutoff_scale", 4.0),
            fixed_point_v=cfg.get("fixed_point_v", None),
            fixed_point_m=cfg.get("fixed_point_m", None),
            prediction_target=cfg.get("prediction_target", "visible_dct_noise"),
            mask_floor=cfg.get("mask_floor", 0.01),
            mask_power=cfg.get("mask_power", 1.0),
            sampling_mask_floor=cfg.get("sampling_mask_floor", None),
            sampling_mask_power=cfg.get("sampling_mask_power", None),
            loss_mask_floor=cfg.get("loss_mask_floor", None),
            loss_mask_power=cfg.get("loss_mask_power", None),
            reverse_rg_strength=cfg.get("reverse_rg_strength", 1.0),
            reverse_mean_mode=cfg.get("reverse_mean_mode", "hybrid_posterior"),
            reverse_noise_rg_strength=cfg.get("reverse_noise_rg_strength", 1.0),
        )

        used_kwargs = _filtered_kwargs(RGDiffusionSampler1D, candidate_kwargs)
        _warn_ignored_rgdm_kwargs(candidate_kwargs, used_kwargs, resolved_impl)
        sampler = RGDiffusionSampler1D(**used_kwargs)
        return sampler, module_name

    raise NotImplementedError(
        f"Only method='ddpm' or method='rgdm' is supported. Got: {cfg.method}"
    )


def select_state_dict(ckpt: dict, weights: str) -> tuple[dict, str]:
    if weights == "ema":
        if "ema_model" not in ckpt:
            raise KeyError("Checkpoint does not contain 'ema_model'.")
        return ckpt["ema_model"], "ema_model"
    if weights == "raw":
        if "model" not in ckpt:
            raise KeyError("Checkpoint does not contain 'model'.")
        return ckpt["model"], "model"
    raise ValueError(f"Unknown weights option: {weights}")


@torch.no_grad()
def save_signal_preview(
    samples: torch.Tensor,
    save_path: str,
    max_plots: int = 16,
    title: Optional[str] = None,
) -> None:
    import matplotlib.pyplot as plt

    samples = samples.detach().cpu()
    if samples.dim() != 3:
        raise ValueError(f"samples must have shape (B, C, L), got {tuple(samples.shape)}")

    n = min(samples.shape[0], max_plots)
    if n <= 0:
        raise ValueError("No samples to plot.")

    fig, axes = plt.subplots(n, 1, figsize=(9, 1.6 * n), squeeze=False)
    for i in range(n):
        axes[i, 0].plot(samples[i, 0].numpy())
        axes[i, 0].set_xlim(0, samples.shape[-1] - 1)
        axes[i, 0].grid(True, alpha=0.25)
        axes[i, 0].set_ylabel(f"#{i}", rotation=0, labelpad=14)

    if title is not None:
        fig.suptitle(title)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def generate_samples(
    sampler: torch.nn.Module,
    num_samples: int,
    sample_batch_size: int,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    if num_samples <= 0:
        raise ValueError(f"num_samples must be > 0, got {num_samples}")
    if sample_batch_size <= 0:
        raise ValueError(f"sample_batch_size must be > 0, got {sample_batch_size}")

    set_seed(seed)
    out = []
    remaining = num_samples
    while remaining > 0:
        bs = min(sample_batch_size, remaining)
        x = sampler(batch_size=bs, device=device, return_all_steps=False)
        out.append(x.detach().cpu())
        remaining -= bs
    return torch.cat(out, dim=0)


def _cfg_to_dataset_kwargs(cfg: ConfigDict, n_samples: int, return_metadata: bool = False) -> dict:
    """
    Build a broad kwargs dictionary for the dataset factory.

    The dataset factory filters kwargs against the selected dataset signature
    internally, so it is safe to pass both sine-style and RG-style fields here.
    """
    return {
        "n_samples": n_samples,
        "length": cfg.signal_length,
        "signal_length": cfg.signal_length,
        "channels": cfg.channels,
        "normalize": cfg.get("normalize", "per_sample"),
        "return_metadata": return_metadata,
        "seed": cfg.get("seed", 0),

        "global_std_calibration_samples": cfg.get("global_std_calibration_samples", 256),

        # synthetic_sines
        "min_components": cfg.get("min_components", 2),
        "max_components": cfg.get("max_components", 6),
        "freq_low": cfg.get("freq_low", 1.0),
        "freq_high": cfg.get("freq_high", 24.0),
        "amplitude_low": cfg.get("amplitude_low", 0.2),
        "amplitude_high": cfg.get("amplitude_high", 1.0),
        "add_trend": cfg.get("add_trend", True),
        "trend_scale": cfg.get("trend_scale", 0.3),
        "add_burst": cfg.get("add_burst", True),
        "burst_scale": cfg.get("burst_scale", 0.4),
        "burst_freq_low": cfg.get("burst_freq_low", 16.0),
        "burst_freq_high": cfg.get("burst_freq_high", 48.0),
        "burst_width_low": cfg.get("burst_width_low", 0.03),
        "burst_width_high": cfg.get("burst_width_high", 0.12),
        "noise_std": cfg.get("noise_std", 0.02),

        # synthetic_rg_field / synthetic_rg_hierarchical
        "variance_scale": cfg.get("variance_scale", 1.0),
        "mass": cfg.get("mass", 0.08),
        "profile_exponent": cfg.get("profile_exponent", 2.0),
        "remove_dc": cfg.get("remove_dc", True),
        "shell_edges": cfg.get("shell_edges", None),
        "shell_random_scale": cfg.get("shell_random_scale", 0.0),
        "low_rank_scale": cfg.get("low_rank_scale", 0.0),
        "low_rank_pattern": cfg.get("low_rank_pattern", None),
        "signal_noise_std": cfg.get("signal_noise_std", 0.0),
        "shell_gain_scale": cfg.get("shell_gain_scale", 0.20),
        "shell_mean_scale": cfg.get("shell_mean_scale", 0.10),
        "cross_shell_correlation_scale": cfg.get("cross_shell_correlation_scale", 0.05),
        "global_amplitude_jitter": cfg.get("global_amplitude_jitter", 0.0),
    }


def get_real_samples(cfg: ConfigDict, num_real: int) -> torch.Tensor:
    ds = get_timeseries_dataset(
        cfg.dataset,
        **_cfg_to_dataset_kwargs(
            cfg,
            n_samples=max(num_real, int(cfg.get("n_samples", num_real))),
            return_metadata=False,
        ),
    )
    xs = [ds[i] for i in range(num_real)]
    x = torch.stack(xs, dim=0).float()
    if x.dim() != 3:
        raise ValueError(f"Real samples must have shape (B, C, L), got {tuple(x.shape)}")
    return x


def load_generated_samples(path: str) -> torch.Tensor:
    x = torch.load(path, map_location="cpu")
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{path} does not contain a torch.Tensor.")
    if x.dim() != 3:
        raise ValueError(
            f"Generated samples in {path} must have shape (B, C, L), got {tuple(x.shape)}"
        )
    return x.float()


def _to_serializable(obj):
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_serializable(v) for v in obj)
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return float(obj.item())
        return obj.detach().cpu().tolist()
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


def _sample_std_values(x: torch.Tensor) -> torch.Tensor:
    return x.std(dim=-1, unbiased=False).reshape(-1).detach().cpu()


def _pairwise_l2_samples(
    x: torch.Tensor,
    num_pairs: int = 256,
    seed: int = 0,
) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError(f"x must have shape (B, C, L), got {tuple(x.shape)}")
    B = x.shape[0]
    if B < 2:
        return torch.zeros(1)

    flat = x.reshape(B, -1)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dists = []
    for _ in range(num_pairs):
        i = int(torch.randint(0, B, (1,), generator=gen).item())
        j = int(torch.randint(0, B - 1, (1,), generator=gen).item())
        if j >= i:
            j += 1
        dists.append(torch.norm(flat[i] - flat[j], p=2))
    return torch.stack(dists).detach().cpu()


def save_spectrum_plot(
    spectra: list[torch.Tensor],
    labels: list[str],
    save_path: str,
    title: str,
    ylabel: str,
    max_bins: Optional[int] = None,
    log_scale: bool = False,
) -> None:
    import matplotlib.pyplot as plt

    if len(spectra) != len(labels):
        raise ValueError("spectra and labels length mismatch")
    if len(spectra) == 0:
        raise ValueError("No spectra to plot.")

    L = spectra[0].shape[0]
    if max_bins is None:
        max_bins = L
    max_bins = min(max_bins, L)
    x_axis = torch.arange(max_bins).numpy()

    plt.figure(figsize=(10, 5))
    for s, label in zip(spectra, labels):
        plt.plot(x_axis, s[:max_bins].detach().cpu().numpy(), label=label)

    plt.title(title)
    plt.xlabel("DCT mode index")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    if log_scale:
        plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_autocorr_plot(
    acfs: list[torch.Tensor],
    labels: list[str],
    save_path: str,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    if len(acfs) != len(labels):
        raise ValueError("acfs and labels length mismatch")
    if len(acfs) == 0:
        raise ValueError("No autocorrelation curves to plot.")

    max_lag = acfs[0].shape[0] - 1
    x_axis = torch.arange(max_lag + 1).numpy()

    plt.figure(figsize=(10, 5))
    for acf, label in zip(acfs, labels):
        plt.plot(x_axis, acf.detach().cpu().numpy(), label=label)

    plt.title(title)
    plt.xlabel("Lag")
    plt.ylabel("Average autocorrelation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_histogram_overlay(
    arrays: list[torch.Tensor],
    labels: list[str],
    save_path: str,
    title: str,
    xlabel: str,
    bins: int = 40,
) -> None:
    import matplotlib.pyplot as plt

    if len(arrays) != len(labels):
        raise ValueError("arrays and labels length mismatch")
    if len(arrays) == 0:
        raise ValueError("No arrays to plot.")

    plt.figure(figsize=(10, 5))
    for arr, label in zip(arrays, labels):
        arr_np = arr.detach().cpu().numpy()
        plt.hist(arr_np, bins=bins, alpha=0.35, density=True, label=label)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Density")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def compute_metrics_for_label(
    label: str,
    x_real: torch.Tensor,
    x_gen: torch.Tensor,
    max_freq_bins: Optional[int],
    max_lag: int,
    pairwise_pairs: int,
    nn_chunk_size: int,
    seed: int,
) -> tuple[dict, dict]:
    real_power = average_dct_power(x_real)
    gen_power = average_dct_power(x_gen)

    real_mag = average_dct_magnitude(x_real)
    gen_mag = average_dct_magnitude(x_gen)

    real_acf = average_autocorrelation(x_real, max_lag=max_lag, normalize=True, center=True)
    gen_acf = average_autocorrelation(x_gen, max_lag=max_lag, normalize=True, center=True)

    metrics = {
        "label": label,
        "num_real": int(x_real.shape[0]),
        "num_generated": int(x_gen.shape[0]),
        "signal_length": int(x_real.shape[-1]),
        "channels": int(x_real.shape[1]),
        "spectral_l1_full": spectral_distance(real_power, gen_power, metric="l1", max_bins=None, normalize=True),
        "spectral_l2_full": spectral_distance(real_power, gen_power, metric="l2", max_bins=None, normalize=True),
        "spectral_l1_truncated": spectral_distance(real_power, gen_power, metric="l1", max_bins=max_freq_bins, normalize=True),
        "spectral_l2_truncated": spectral_distance(real_power, gen_power, metric="l2", max_bins=max_freq_bins, normalize=True),
        "autocorr_l1": autocorrelation_distance(x_real, x_gen, max_lag=max_lag, metric="l1", normalize=True, center=True),
        "autocorr_l2": autocorrelation_distance(x_real, x_gen, max_lag=max_lag, metric="l2", normalize=True, center=True),
        "real_stats": summary_stats(x_real),
        "gen_stats": summary_stats(x_gen),
        "pairwise_l2_diversity_mean": pairwise_l2_diversity(x_gen, num_pairs=pairwise_pairs, seed=seed),
        "nearest_real_l2": nearest_neighbor_distance(x_gen, x_real, metric="l2", chunk_size=nn_chunk_size),
        "real_spectral_centroid": spectral_centroid_from_power(real_power),
        "gen_spectral_centroid": spectral_centroid_from_power(gen_power),
        "real_dominant_mode": dominant_mode_from_power(real_power),
        "gen_dominant_mode": dominant_mode_from_power(gen_power),
    }

    artifacts = {
        "real_power": real_power,
        "gen_power": gen_power,
        "real_mag": real_mag,
        "gen_mag": gen_mag,
        "real_acf": real_acf,
        "gen_acf": gen_acf,
        "real_std_values": _sample_std_values(x_real),
        "gen_std_values": _sample_std_values(x_gen),
        "gen_pairwise_l2_samples": _pairwise_l2_samples(x_gen, num_pairs=pairwise_pairs, seed=seed),
    }
    return metrics, artifacts


def _metric_to_float(x):
    if isinstance(x, (int, float)):
        return float(x)

    if isinstance(x, torch.Tensor):
        if x.numel() == 1:
            return float(x.item())
        return float(x.detach().cpu().float().mean().item())

    if isinstance(x, dict):
        preferred_keys = ["mean", "avg", "value", "distance", "metric", "score", "l2"]
        for key in preferred_keys:
            if key in x:
                try:
                    return _metric_to_float(x[key])
                except Exception:
                    pass

        numeric_values = []
        for v in x.values():
            try:
                numeric_values.append(_metric_to_float(v))
            except Exception:
                pass

        if numeric_values:
            return float(sum(numeric_values) / len(numeric_values))

    raise TypeError(f"Cannot convert object of type {type(x)} to float: {x}")


def _stats_field(stats: dict, primary_key: str, fallback_keys: list[str]) -> float:
    if primary_key in stats:
        return _metric_to_float(stats[primary_key])

    for key in fallback_keys:
        if key in stats:
            return _metric_to_float(stats[key])

    raise KeyError(
        f"Could not find any of keys {[primary_key] + list(fallback_keys)} "
        f"in stats dict with keys: {list(stats.keys())}"
    )


def _is_finite_number(x: float) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def build_summary_rows(
    all_metrics: list[dict],
    ddpm_label: str,
    collapse_guard_min_std_ratio: float,
) -> list[dict]:
    ddpm_ref = next((m for m in all_metrics if m["label"] == ddpm_label), None)

    rows = []
    for m in all_metrics:
        gen_stats = m.get("gen_stats", {})
        real_stats = m.get("real_stats", {})

        gen_mean = _stats_field(
            gen_stats,
            primary_key="mean_mean",
            fallback_keys=["mean", "avg_mean"],
        )
        gen_std = _stats_field(
            gen_stats,
            primary_key="mean_std",
            fallback_keys=["std", "avg_std"],
        )
        real_mean = (
            _stats_field(
                real_stats,
                primary_key="mean_mean",
                fallback_keys=["mean", "avg_mean"],
            )
            if real_stats
            else float("nan")
        )
        real_std = (
            _stats_field(
                real_stats,
                primary_key="mean_std",
                fallback_keys=["std", "avg_std"],
            )
            if real_stats
            else float("nan")
        )

        if _is_finite_number(real_std) and real_std > 0 and _is_finite_number(gen_std):
            std_ratio_to_real = float(gen_std / real_std)
        else:
            std_ratio_to_real = float("nan")

        collapse_guard_enabled = collapse_guard_min_std_ratio > 0.0
        collapse_guard_triggered = bool(
            collapse_guard_enabled
            and _is_finite_number(std_ratio_to_real)
            and std_ratio_to_real < collapse_guard_min_std_ratio
        )
        collapse_guard_pass = not collapse_guard_triggered
        collapse_guard_reason = (
            f"gen_std/real_std={std_ratio_to_real:.6f} < {collapse_guard_min_std_ratio:.6f}"
            if collapse_guard_triggered
            else ""
        )

        row = {
            "label": m["label"],
            "spectral_l1_truncated": _metric_to_float(m["spectral_l1_truncated"]),
            "spectral_l2_truncated": _metric_to_float(m["spectral_l2_truncated"]),
            "autocorr_l1": _metric_to_float(m["autocorr_l1"]),
            "autocorr_l2": _metric_to_float(m["autocorr_l2"]),
            "pairwise_l2_diversity_mean": _metric_to_float(m["pairwise_l2_diversity_mean"]),
            "nearest_real_l2": _metric_to_float(m["nearest_real_l2"]),
            "gen_spectral_centroid": _metric_to_float(m["gen_spectral_centroid"]),
            "gen_dominant_mode": int(_metric_to_float(m["gen_dominant_mode"])),
            "gen_mean": gen_mean,
            "gen_std": gen_std,
            "real_mean": real_mean,
            "real_std": real_std,
            "std_ratio_to_real": std_ratio_to_real,
            "collapse_guard_min_std_ratio": float(collapse_guard_min_std_ratio),
            "collapse_guard_triggered": collapse_guard_triggered,
            "collapse_guard_pass": collapse_guard_pass,
            "collapse_guard_reason": collapse_guard_reason,
        }

        if ddpm_ref is not None:
            if m["label"] == ddpm_label:
                row["delta_vs_ddpm_spectral_l2_truncated"] = 0.0
                row["delta_vs_ddpm_autocorr_l1"] = 0.0
                row["delta_vs_ddpm_nearest_real_l2"] = 0.0
                row["delta_vs_ddpm_diversity"] = 0.0
            else:
                row["delta_vs_ddpm_spectral_l2_truncated"] = (
                    _metric_to_float(m["spectral_l2_truncated"])
                    - _metric_to_float(ddpm_ref["spectral_l2_truncated"])
                )
                row["delta_vs_ddpm_autocorr_l1"] = (
                    _metric_to_float(m["autocorr_l1"])
                    - _metric_to_float(ddpm_ref["autocorr_l1"])
                )
                row["delta_vs_ddpm_nearest_real_l2"] = (
                    _metric_to_float(m["nearest_real_l2"])
                    - _metric_to_float(ddpm_ref["nearest_real_l2"])
                )
                row["delta_vs_ddpm_diversity"] = (
                    _metric_to_float(m["pairwise_l2_diversity_mean"])
                    - _metric_to_float(ddpm_ref["pairwise_l2_diversity_mean"])
                )

        rows.append(row)

    return rows


def _summary_fieldnames(rows: list[dict]) -> list[str]:
    preferred_order = [
        "label",
        "spectral_l1_truncated",
        "spectral_l2_truncated",
        "autocorr_l1",
        "autocorr_l2",
        "pairwise_l2_diversity_mean",
        "nearest_real_l2",
        "gen_spectral_centroid",
        "gen_dominant_mode",
        "gen_mean",
        "gen_std",
        "real_mean",
        "real_std",
        "std_ratio_to_real",
        "collapse_guard_min_std_ratio",
        "collapse_guard_triggered",
        "collapse_guard_pass",
        "collapse_guard_reason",
        "delta_vs_ddpm_spectral_l2_truncated",
        "delta_vs_ddpm_autocorr_l1",
        "delta_vs_ddpm_nearest_real_l2",
        "delta_vs_ddpm_diversity",
    ]

    present = set()
    for row in rows:
        present.update(row.keys())

    fieldnames = [k for k in preferred_order if k in present]

    for row in rows:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    return fieldnames


def _sort_guard_applies(sort_by: str) -> bool:
    no_guard_fields = {
        "label",
        "gen_std",
        "real_std",
        "std_ratio_to_real",
        "collapse_guard_min_std_ratio",
        "collapse_guard_triggered",
        "collapse_guard_pass",
        "collapse_guard_reason",
    }
    return sort_by not in no_guard_fields


def _csv_sort_value(row: dict, sort_by: str, descending: bool) -> float:
    if sort_by not in row:
        return float("-inf") if descending else float("inf")

    try:
        v = float(row[sort_by])
    except Exception:
        return float("-inf") if descending else float("inf")

    if not math.isfinite(v):
        return float("-inf") if descending else float("inf")

    if _sort_guard_applies(sort_by) and bool(row.get("collapse_guard_triggered", False)):
        return float("-inf") if descending else float("inf")

    return v


def sort_summary_rows(rows: list[dict], sort_by: str, descending: bool) -> list[dict]:
    if not rows:
        return []

    if any(sort_by in row for row in rows):
        return sorted(
            rows,
            key=lambda r: _csv_sort_value(r, sort_by, descending),
            reverse=descending,
        )
    return list(rows)


def save_summary_csv(rows: list[dict], path: str, sort_by: str, descending: bool) -> None:
    if not rows:
        return

    rows = sort_summary_rows(rows, sort_by=sort_by, descending=descending)
    fieldnames = _summary_fieldnames(rows)

    normalized_rows = []
    for row in rows:
        normalized_rows.append({k: row.get(k, "") for k in fieldnames})

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(normalized_rows)


def sample_from_checkpoint(
    cfg: ConfigDict,
    ckpt_path: str,
    weights: str,
    num_samples: int,
    sample_batch_size: int,
    device: torch.device,
    sample_seed: int,
    rgdm_impl: str | None,
) -> tuple[torch.Tensor, str | None]:
    model = build_model(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict, _ = select_state_dict(ckpt, weights)
    model.load_state_dict(state_dict)
    model.eval()

    sampler, module_name = build_sampler(cfg, model, rgdm_impl=rgdm_impl)
    sampler = sampler.to(device)
    samples = generate_samples(
        sampler=sampler,
        num_samples=num_samples,
        sample_batch_size=sample_batch_size,
        device=device,
        seed=sample_seed,
    )
    return samples, module_name


def main() -> None:
    args = parse_args()

    if (args.ddpm_ckpt is None) == (args.ddpm_generated is None):
        raise ValueError("Provide exactly one of --ddpm_ckpt or --ddpm_generated.")

    device = select_device(args.device)
    run_cfg, run_raw_cfg = load_config(args.run_config)
    ddpm_cfg, ddpm_raw_cfg = load_config(args.ddpm_config)

    run_rgdm_impl = resolve_rgdm_impl(run_cfg, args.rgdm_impl) if run_cfg.method.lower() == "rgdm" else None
    ddpm_rgdm_impl = resolve_rgdm_impl(ddpm_cfg, args.rgdm_impl) if ddpm_cfg.method.lower() == "rgdm" else None

    ckpt_paths = discover_checkpoints(args.run_ckpts, args.run_ckpt_dir, args.run_steps)

    ensure_dir(args.outdir)
    ensure_dir(os.path.join(args.outdir, "samples"))

    used_run_cfg = dict(run_raw_cfg)
    used_ddpm_cfg = dict(ddpm_raw_cfg)
    if run_cfg.method.lower() == "rgdm":
        used_run_cfg["rgdm_impl"] = run_rgdm_impl
    if ddpm_cfg.method.lower() == "rgdm":
        used_ddpm_cfg["rgdm_impl"] = ddpm_rgdm_impl

    with open(os.path.join(args.outdir, "used_run_config.json"), "w", encoding="utf-8") as f:
        json.dump(used_run_cfg, f, indent=2)
    with open(os.path.join(args.outdir, "used_ddpm_config.json"), "w", encoding="utf-8") as f:
        json.dump(used_ddpm_cfg, f, indent=2)

    print(f"Device: {device}")
    print(f"Run config method:  {run_cfg.method.lower()}")
    if run_rgdm_impl is not None:
        print(f"Run RGDM backend:  {run_rgdm_impl}")
    print(f"DDPM config method: {ddpm_cfg.method.lower()}")
    if ddpm_rgdm_impl is not None:
        print(f"Baseline RGDM backend: {ddpm_rgdm_impl}")
    print(f"Found {len(ckpt_paths)} checkpoint(s) to evaluate.")
    if args.collapse_guard_min_std_ratio > 0:
        print(f"Collapse guard: gen_std / real_std >= {args.collapse_guard_min_std_ratio:.3f}")
    else:
        print("Collapse guard: disabled")

    print("Loading real samples...")
    x_real = get_real_samples(run_cfg, args.num_real)
    print(f"Real samples shape: {tuple(x_real.shape)}")

    real_power = average_dct_power(x_real)
    real_mag = average_dct_magnitude(x_real)
    real_acf = average_autocorrelation(x_real, max_lag=args.max_lag, normalize=True, center=True)
    real_std_values = _sample_std_values(x_real)

    torch.save(x_real, os.path.join(args.outdir, "real_samples.pt"))
    torch.save(real_power, os.path.join(args.outdir, "real_avg_dct_power.pt"))
    torch.save(real_mag, os.path.join(args.outdir, "real_avg_dct_magnitude.pt"))
    torch.save(real_acf, os.path.join(args.outdir, "real_avg_autocorrelation.pt"))

    generated_entries = []

    if args.ddpm_generated is not None:
        print(f"Loading pre-generated DDPM samples from: {args.ddpm_generated}")
        x_ddpm = load_generated_samples(args.ddpm_generated)
    else:
        print(f"Sampling DDPM baseline from checkpoint: {args.ddpm_ckpt}")
        x_ddpm, baseline_module_name = sample_from_checkpoint(
            cfg=ddpm_cfg,
            ckpt_path=args.ddpm_ckpt,
            weights=args.weights,
            num_samples=args.num_samples,
            sample_batch_size=args.sample_batch_size,
            device=device,
            sample_seed=args.sample_seed,
            rgdm_impl=ddpm_rgdm_impl,
        )
        if baseline_module_name is not None:
            print(f"Loaded baseline RGDM module: {baseline_module_name}")

    ddpm_dir = os.path.join(args.outdir, "samples", args.ddpm_label)
    ensure_dir(ddpm_dir)
    torch.save(x_ddpm, os.path.join(ddpm_dir, "samples.pt"))
    save_signal_preview(
        x_ddpm,
        os.path.join(ddpm_dir, "samples.png"),
        max_plots=min(args.save_preview_max_plots, x_ddpm.shape[0]),
        title=f"{args.ddpm_label} ({args.weights})",
    )
    generated_entries.append((args.ddpm_label, x_ddpm))

    for ckpt_path in ckpt_paths:
        label = checkpoint_label(ckpt_path, args.weights)
        print(f"Sampling {label} from {ckpt_path}")
        x_gen, rgdm_module_name = sample_from_checkpoint(
            cfg=run_cfg,
            ckpt_path=ckpt_path,
            weights=args.weights,
            num_samples=args.num_samples,
            sample_batch_size=args.sample_batch_size,
            device=device,
            sample_seed=args.sample_seed,
            rgdm_impl=run_rgdm_impl,
        )
        if rgdm_module_name is not None:
            print(f"Loaded RGDM module for {label}: {rgdm_module_name}")

        sample_dir = os.path.join(args.outdir, "samples", label)
        ensure_dir(sample_dir)
        torch.save(x_gen, os.path.join(sample_dir, "samples.pt"))
        save_signal_preview(
            x_gen,
            os.path.join(sample_dir, "samples.png"),
            max_plots=min(args.save_preview_max_plots, x_gen.shape[0]),
            title=label,
        )
        generated_entries.append((label, x_gen))

    all_metrics = []
    power_curves = [real_power]
    mag_curves = [real_mag]
    acf_curves = [real_acf]
    std_arrays = [real_std_values]
    pairwise_arrays = []
    curve_labels = ["real"]
    hist_labels_std = ["real"]

    for label, x_gen in generated_entries:
        print(f"Evaluating {label} ...")
        metrics, artifacts = compute_metrics_for_label(
            label=label,
            x_real=x_real,
            x_gen=x_gen,
            max_freq_bins=args.max_freq_bins,
            max_lag=args.max_lag,
            pairwise_pairs=args.pairwise_pairs,
            nn_chunk_size=args.nn_chunk_size,
            seed=args.metrics_seed,
        )
        all_metrics.append(metrics)

        safe_label = label.replace(" ", "_")
        with open(os.path.join(args.outdir, f"{safe_label}_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(_to_serializable(metrics), f, indent=2)

        torch.save(artifacts["gen_power"], os.path.join(args.outdir, f"{safe_label}_avg_dct_power.pt"))
        torch.save(artifacts["gen_mag"], os.path.join(args.outdir, f"{safe_label}_avg_dct_magnitude.pt"))
        torch.save(artifacts["gen_acf"], os.path.join(args.outdir, f"{safe_label}_avg_autocorrelation.pt"))

        power_curves.append(artifacts["gen_power"])
        mag_curves.append(artifacts["gen_mag"])
        acf_curves.append(artifacts["gen_acf"])
        std_arrays.append(artifacts["gen_std_values"])
        pairwise_arrays.append(artifacts["gen_pairwise_l2_samples"])
        curve_labels.append(label)
        hist_labels_std.append(label)

    with open(os.path.join(args.outdir, "all_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(_to_serializable(all_metrics), f, indent=2)

    summary_rows = build_summary_rows(
        all_metrics=all_metrics,
        ddpm_label=args.ddpm_label,
        collapse_guard_min_std_ratio=args.collapse_guard_min_std_ratio,
    )

    save_summary_csv(
        summary_rows,
        os.path.join(args.outdir, "summary.csv"),
        sort_by=args.sort_by,
        descending=args.descending,
    )

    eligible_rows = [row for row in summary_rows if not bool(row.get("collapse_guard_triggered", False))]
    save_summary_csv(
        eligible_rows,
        os.path.join(args.outdir, "summary_noncollapsed.csv"),
        sort_by=args.sort_by,
        descending=args.descending,
    )

    sorted_rows = sort_summary_rows(
        summary_rows,
        sort_by=args.sort_by,
        descending=args.descending,
    )

    print("\n=== Summary metrics (collapse-guarded ordering) ===")
    for row in sorted_rows:
        line = (
            f"{row['label']:24s} | "
            f"spectral_l2={row['spectral_l2_truncated']:.6f} | "
            f"autocorr_l1={row['autocorr_l1']:.6f} | "
            f"nn_real={row['nearest_real_l2']:.6f} | "
            f"diversity={row['pairwise_l2_diversity_mean']:.6f} | "
            f"gen_std={row['gen_std']:.6f} | "
            f"real_std={row['real_std']:.6f} | "
            f"std_ratio={row['std_ratio_to_real']:.6f}"
        )
        if "delta_vs_ddpm_spectral_l2_truncated" in row:
            line += f" | Δddpm_spec={row['delta_vs_ddpm_spectral_l2_truncated']:+.6f}"
        if row.get("collapse_guard_triggered", False):
            line += " | COLLAPSED"
        print(line)

    collapsed_rows = [row for row in sorted_rows if bool(row.get("collapse_guard_triggered", False))]
    if collapsed_rows:
        print("\nCollapsed rows under the std-ratio guard:")
        for row in collapsed_rows:
            print(f"  - {row['label']}: {row.get('collapse_guard_reason', '')}")

    save_spectrum_plot(
        spectra=mag_curves,
        labels=curve_labels,
        save_path=os.path.join(args.outdir, "avg_dct_magnitude.png"),
        title="Average DCT magnitude spectrum",
        ylabel="Average |DCT(x)|",
        max_bins=args.max_freq_bins,
        log_scale=False,
    )
    save_spectrum_plot(
        spectra=power_curves,
        labels=curve_labels,
        save_path=os.path.join(args.outdir, "avg_dct_power.png"),
        title="Average DCT power spectrum",
        ylabel="Average |DCT(x)|^2",
        max_bins=args.max_freq_bins,
        log_scale=False,
    )
    save_spectrum_plot(
        spectra=power_curves,
        labels=curve_labels,
        save_path=os.path.join(args.outdir, "avg_dct_power_log.png"),
        title="Average DCT power spectrum (log scale)",
        ylabel="Average |DCT(x)|^2",
        max_bins=args.max_freq_bins,
        log_scale=True,
    )
    save_autocorr_plot(
        acfs=acf_curves,
        labels=curve_labels,
        save_path=os.path.join(args.outdir, "avg_autocorrelation.png"),
        title="Average autocorrelation",
    )
    save_histogram_overlay(
        arrays=std_arrays,
        labels=hist_labels_std,
        save_path=os.path.join(args.outdir, "std_histogram.png"),
        title="Histogram of per-sample standard deviations",
        xlabel="Per-sample standard deviation",
        bins=40,
    )
    if len(pairwise_arrays) > 0:
        save_histogram_overlay(
            arrays=pairwise_arrays,
            labels=[label for label, _ in generated_entries],
            save_path=os.path.join(args.outdir, "pairwise_l2_histogram.png"),
            title="Histogram of generated pairwise L2 distances",
            xlabel="Pairwise L2 distance",
            bins=40,
        )

    print(f"\nSaved outputs to: {args.outdir}")
    print(f"Saved guarded summary to: {os.path.join(args.outdir, 'summary.csv')}")
    print(f"Saved non-collapsed summary to: {os.path.join(args.outdir, 'summary_noncollapsed.csv')}")


if __name__ == "__main__":
    warnings.simplefilter("ignore", FutureWarning)
    main()
