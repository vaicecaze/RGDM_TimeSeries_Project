'''
Trajectory analysis utility for 1D diffusion models.

This script evaluates a saved reverse trajectory (for example [x_T, ..., x_0])
and computes step-by-step spectral, autocorrelation, and roughness metrics.
It supports trajectories produced by both RGDM implementations and can
optionally compare them against real samples drawn from the dataset config.

How to get trajectory.pt:
Run sample_1d.py with the option --return_all_steps. This saves the full reverse
trajectory to trajectory.pt in the chosen output directory. Example:
    python sample_1d.py --config configs/your_config.json --ckpt path/to/ckpt.pt \
        --outdir sample_out --weights ema --num_samples 64 --return_all_steps

Typical use:
    python trajectory_metrics_1d.py \
        --trajectory sample_out/trajectory.pt \
        --outdir trajectory_metrics_out \
        --config configs/your_config.json
'''

import os
import json
import argparse
import warnings
from typing import Optional

import torch

try:
    from ml_collections import ConfigDict
except ImportError:
    ConfigDict = None

from timeseries_dataset import get_timeseries_dataset
from metrics_1d import (
    average_dct_power,
    average_autocorrelation,
    summary_stats,
    spectral_centroid_from_power,
    dominant_mode_from_power,
    roughness_total_variation,
    energy_below_mode,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute and visualize quantitative metrics along a 1D diffusion reverse trajectory."
    )
    parser.add_argument(
        "--trajectory",
        type=str,
        required=True,
        help=(
            "Path to a saved trajectory file. Expected either a list of tensors "
            "[x_T, ..., x_0] or a tensor of shape (S, B, C, L)."
        ),
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="trajectory_metrics_1d",
        help="Directory where plots and metrics will be saved.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Optional path to a JSON config file used to define the real dataset. "
            "If provided, real-data reference statistics will also be computed."
        ),
    )
    parser.add_argument(
        "--num_real",
        type=int,
        default=256,
        help="Number of real samples to draw if --config is provided.",
    )
    parser.add_argument(
        "--low_modes",
        type=int,
        nargs="+",
        default=[4, 8, 16, 32, 48],
        help="Mode cutoffs used to track cumulative low-frequency energy along the trajectory.",
    )
    parser.add_argument(
        "--max_lag",
        type=int,
        default=32,
        help="Maximum lag for average autocorrelation along the trajectory.",
    )
    parser.add_argument(
        "--num_snapshots",
        type=int,
        default=6,
        help="Number of trajectory snapshots used in the average-power comparison plot.",
    )
    parser.add_argument(
        "--max_freq_bins",
        type=int,
        default=128,
        help="Maximum number of DCT bins shown in spectral plots.",
    )
    return parser.parse_args()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_config(config_path: str) -> tuple[ConfigDict, dict]:
    if ConfigDict is None:
        raise ImportError(
            "trajectory_metrics_1d.py with --config requires ml_collections. Install it with:\n"
            "pip install ml-collections"
        )
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = json.load(f)
    return ConfigDict(raw_config), raw_config


def _to_serializable(obj):
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, tuple):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return float(obj.item())
        return obj.detach().cpu().tolist()
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


def load_trajectory(path: str) -> list[torch.Tensor]:
    obj = torch.load(path, map_location="cpu")

    if isinstance(obj, list):
        if len(obj) == 0:
            raise ValueError("Trajectory list is empty.")
        for i, x in enumerate(obj):
            if not isinstance(x, torch.Tensor):
                raise TypeError(f"Trajectory element {i} is not a tensor: {type(x)}")
            if x.dim() != 3:
                raise ValueError(
                    f"Trajectory element {i} must have shape (B, C, L), got {tuple(x.shape)}"
                )
        return [x.float() for x in obj]

    if isinstance(obj, torch.Tensor):
        if obj.dim() != 4:
            raise ValueError(
                f"If trajectory is saved as a tensor, expected shape (S, B, C, L), got {tuple(obj.shape)}"
            )
        return [obj[i].float() for i in range(obj.shape[0])]

    raise TypeError(
        f"Unsupported trajectory object type: {type(obj)}. "
        "Expected list[Tensor] or Tensor of shape (S, B, C, L)."
    )


def _cfg_to_dataset_kwargs(cfg: ConfigDict, n_samples: int, return_metadata: bool = False) -> dict:
    """
    Build a broad kwargs dictionary for the dataset factory.

    This mirrors eval_checkpoints_vs_ddpm.py so trajectory_metrics_1d.py can be
    called with both old/new RGDM experiment configs and with all supported
    dataset families (synthetic_sines, synthetic_rg_field, synthetic_rg_hierarchical).
    The dataset factory is expected to ignore kwargs that are irrelevant to the
    selected dataset.
    """
    signal_length = int(cfg.get("signal_length", cfg.get("length")))
    channels = int(cfg.get("channels", 1))

    return {
        "n_samples": int(n_samples),
        "length": signal_length,
        "signal_length": signal_length,
        "channels": channels,
        "normalize": cfg.get("normalize", "per_sample"),
        "return_metadata": return_metadata,
        "seed": int(cfg.get("seed", 0)),

        "global_std_calibration_samples": int(cfg.get("global_std_calibration_samples", 256)),

        # synthetic_sines
        "min_components": int(cfg.get("min_components", 2)),
        "max_components": int(cfg.get("max_components", 6)),
        "freq_low": float(cfg.get("freq_low", 1.0)),
        "freq_high": float(cfg.get("freq_high", 24.0)),
        "amplitude_low": float(cfg.get("amplitude_low", 0.2)),
        "amplitude_high": float(cfg.get("amplitude_high", 1.0)),
        "add_trend": bool(cfg.get("add_trend", True)),
        "trend_scale": float(cfg.get("trend_scale", 0.3)),
        "add_burst": bool(cfg.get("add_burst", True)),
        "burst_scale": float(cfg.get("burst_scale", 0.4)),
        "burst_freq_low": float(cfg.get("burst_freq_low", 16.0)),
        "burst_freq_high": float(cfg.get("burst_freq_high", 48.0)),
        "burst_width_low": float(cfg.get("burst_width_low", 0.03)),
        "burst_width_high": float(cfg.get("burst_width_high", 0.12)),
        "noise_std": float(cfg.get("noise_std", 0.02)),

        # synthetic_rg_field / synthetic_rg_hierarchical
        "variance_scale": float(cfg.get("variance_scale", 1.0)),
        "mass": float(cfg.get("mass", 0.08)),
        "profile_exponent": float(cfg.get("profile_exponent", 2.0)),
        "remove_dc": bool(cfg.get("remove_dc", True)),
        "shell_edges": cfg.get("shell_edges", None),
        "shell_random_scale": float(cfg.get("shell_random_scale", 0.0)),
        "low_rank_scale": float(cfg.get("low_rank_scale", 0.0)),
        "low_rank_pattern": cfg.get("low_rank_pattern", None),
        "signal_noise_std": float(cfg.get("signal_noise_std", 0.0)),
        "shell_gain_scale": float(cfg.get("shell_gain_scale", 0.20)),
        "shell_mean_scale": float(cfg.get("shell_mean_scale", 0.10)),
        "cross_shell_correlation_scale": float(cfg.get("cross_shell_correlation_scale", 0.05)),
        "global_amplitude_jitter": float(cfg.get("global_amplitude_jitter", 0.0)),
    }


def get_real_samples(cfg: ConfigDict, num_real: int) -> torch.Tensor:
    dataset_kwargs = _cfg_to_dataset_kwargs(
        cfg,
        n_samples=max(num_real, int(cfg.get("n_samples", num_real))),
        return_metadata=False,
    )
    ds = get_timeseries_dataset(cfg.dataset, **dataset_kwargs)

    xs = [ds[i] for i in range(num_real)]
    x = torch.stack(xs, dim=0).float()
    if x.dim() != 3:
        raise ValueError(f"Real samples must have shape (B, C, L), got {tuple(x.shape)}")
    return x


def compute_step_metrics(
    x: torch.Tensor,
    low_modes: list[int],
    max_lag: int,
) -> tuple[dict, dict]:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a tensor, got {type(x)}")
    if x.dim() != 3:
        raise ValueError(f"x must have shape (B, C, L), got {tuple(x.shape)}")

    power = average_dct_power(x)                         # (L,)
    acf = average_autocorrelation(x, max_lag=max_lag)   # (max_lag+1,)
    tv = roughness_total_variation(x)                    # (B, C)
    stats = summary_stats(x)

    low_energy = {}
    for mode in low_modes:
        mode_clipped = min(int(mode), int(power.shape[0] - 1))
        low_energy[str(mode)] = energy_below_mode(power, mode_clipped)

    metrics = {
        "batch_size": int(x.shape[0]),
        "channels": int(x.shape[1]),
        "signal_length": int(x.shape[2]),
        "spectral_centroid": spectral_centroid_from_power(power),
        "dominant_mode": dominant_mode_from_power(power),
        "mean_total_variation": float(tv.mean().item()),
        "std_total_variation": float(tv.std(unbiased=False).item()),
        "low_mode_energy_fractions": low_energy,
        "summary_stats": stats,
    }

    artifacts = {
        "avg_power": power,
        "avg_autocorr": acf,
    }
    return metrics, artifacts


def summarize_trajectory(
    trajectory: list[torch.Tensor],
    low_modes: list[int],
    max_lag: int,
) -> tuple[list[dict], dict]:
    per_step_metrics = []
    avg_power_list = []
    avg_acf_list = []

    num_steps = len(trajectory)
    for idx, x in enumerate(trajectory):
        metrics, artifacts = compute_step_metrics(
            x=x,
            low_modes=low_modes,
            max_lag=max_lag,
        )
        metrics["trajectory_index"] = idx
        metrics["reverse_step_from_start"] = idx
        metrics["reverse_step_to_end"] = num_steps - 1 - idx
        metrics["denoising_progress"] = 0.0 if num_steps <= 1 else idx / float(num_steps - 1)
        per_step_metrics.append(metrics)
        avg_power_list.append(artifacts["avg_power"])
        avg_acf_list.append(artifacts["avg_autocorr"])

    stacked = {
        "avg_power": torch.stack(avg_power_list, dim=0),     # (S, L)
        "avg_autocorr": torch.stack(avg_acf_list, dim=0),    # (S, max_lag+1)
    }
    return per_step_metrics, stacked


def save_scalar_curve_plot(
    x_values: list[int],
    y_values: list[float],
    save_path: str,
    title: str,
    ylabel: str,
    reference_value: Optional[float] = None,
    reference_label: str = "real",
) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))
    plt.plot(x_values, y_values, marker="o")
    if reference_value is not None:
        plt.axhline(reference_value, linestyle="--", alpha=0.7, label=reference_label)
        plt.legend()
    plt.title(title)
    plt.xlabel("Trajectory index (0 = x_T, last = x_0)")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_low_mode_energy_plot(
    per_step_metrics: list[dict],
    low_modes: list[int],
    save_path: str,
    reference: Optional[dict] = None,
) -> None:
    import matplotlib.pyplot as plt

    x_axis = [m["trajectory_index"] for m in per_step_metrics]

    plt.figure(figsize=(10, 5))
    for mode in low_modes:
        y = [m["low_mode_energy_fractions"][str(mode)] for m in per_step_metrics]
        plt.plot(x_axis, y, marker="o", label=f"<= mode {mode}")
        if reference is not None and str(mode) in reference:
            plt.axhline(
                reference[str(mode)],
                linestyle="--",
                alpha=0.3,
            )

    plt.title("Low-mode cumulative energy fraction along reverse trajectory")
    plt.xlabel("Trajectory index (0 = x_T, last = x_0)")
    plt.ylabel("Energy fraction")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_autocorr_trajectory_plot(
    avg_acf_steps: torch.Tensor,
    save_path: str,
    num_snapshots: int = 6,
    reference_acf: Optional[torch.Tensor] = None,
) -> None:
    import matplotlib.pyplot as plt

    if avg_acf_steps.dim() != 2:
        raise ValueError(f"avg_acf_steps must have shape (S, Lags), got {tuple(avg_acf_steps.shape)}")

    S = avg_acf_steps.shape[0]
    num_snapshots = max(1, min(num_snapshots, S))
    chosen_ids = torch.linspace(0, S - 1, steps=num_snapshots).long().tolist()
    lags = torch.arange(avg_acf_steps.shape[1]).numpy()

    plt.figure(figsize=(10, 5))
    for idx in chosen_ids:
        plt.plot(lags, avg_acf_steps[idx].detach().cpu().numpy(), label=f"step {idx}")

    if reference_acf is not None:
        plt.plot(
            lags,
            reference_acf.detach().cpu().numpy(),
            linestyle="--",
            linewidth=2.0,
            label="real",
        )

    plt.title("Average autocorrelation at selected trajectory steps")
    plt.xlabel("Lag")
    plt.ylabel("Average autocorrelation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_power_snapshot_plot(
    avg_power_steps: torch.Tensor,
    save_path: str,
    num_snapshots: int = 6,
    max_freq_bins: Optional[int] = None,
    reference_power: Optional[torch.Tensor] = None,
) -> None:
    import matplotlib.pyplot as plt

    if avg_power_steps.dim() != 2:
        raise ValueError(f"avg_power_steps must have shape (S, L), got {tuple(avg_power_steps.shape)}")

    S, L = avg_power_steps.shape
    num_snapshots = max(1, min(num_snapshots, S))
    chosen_ids = torch.linspace(0, S - 1, steps=num_snapshots).long().tolist()

    if max_freq_bins is None:
        max_freq_bins = L
    max_freq_bins = min(max_freq_bins, L)
    x_axis = torch.arange(max_freq_bins).numpy()

    plt.figure(figsize=(10, 5))
    for idx in chosen_ids:
        y = avg_power_steps[idx, :max_freq_bins].detach().cpu().numpy()
        plt.plot(x_axis, y, label=f"step {idx}")

    if reference_power is not None:
        y_ref = reference_power[:max_freq_bins].detach().cpu().numpy()
        plt.plot(x_axis, y_ref, linestyle="--", linewidth=2.0, label="real")

    plt.title("Average DCT power at selected trajectory steps")
    plt.xlabel("DCT mode index")
    plt.ylabel("Average |DCT(x)|^2")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    ensure_dir(args.outdir)

    traj = load_trajectory(args.trajectory)
    print(f"Loaded trajectory with {len(traj)} steps.")
    print(f"Trajectory sample shape: {tuple(traj[0].shape)}")

    real_reference = None
    raw_cfg = None

    if args.config is not None:
        cfg, raw_cfg = load_config(args.config)
        x_real = get_real_samples(cfg, args.num_real)
        real_metrics, real_artifacts = compute_step_metrics(
            x_real,
            low_modes=args.low_modes,
            max_lag=args.max_lag,
        )
        real_reference = {
            "metrics": real_metrics,
            "artifacts": real_artifacts,
        }
        torch.save(x_real, os.path.join(args.outdir, "real_samples.pt"))
        torch.save(real_artifacts["avg_power"], os.path.join(args.outdir, "real_avg_power.pt"))
        torch.save(real_artifacts["avg_autocorr"], os.path.join(args.outdir, "real_avg_autocorr.pt"))

        with open(os.path.join(args.outdir, "used_config.json"), "w", encoding="utf-8") as f:
            json.dump(raw_cfg, f, indent=2)

    per_step_metrics, stacked = summarize_trajectory(
        trajectory=traj,
        low_modes=args.low_modes,
        max_lag=args.max_lag,
    )

    torch.save(stacked["avg_power"], os.path.join(args.outdir, "trajectory_avg_power.pt"))
    torch.save(stacked["avg_autocorr"], os.path.join(args.outdir, "trajectory_avg_autocorr.pt"))

    output = {
        "trajectory_path": args.trajectory,
        "num_steps": len(traj),
        "low_modes": args.low_modes,
        "max_lag": args.max_lag,
        "per_step_metrics": per_step_metrics,
    }
    if real_reference is not None:
        output["real_reference_metrics"] = real_reference["metrics"]

    with open(os.path.join(args.outdir, "trajectory_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(_to_serializable(output), f, indent=2)

    x_axis = [m["trajectory_index"] for m in per_step_metrics]

    spectral_centroids = [m["spectral_centroid"] for m in per_step_metrics]
    dominant_modes = [m["dominant_mode"] for m in per_step_metrics]
    mean_tvs = [m["mean_total_variation"] for m in per_step_metrics]

    ref_centroid = None
    ref_dom = None
    ref_tv = None
    ref_low_modes = None
    ref_acf = None
    ref_power = None

    if real_reference is not None:
        ref_centroid = real_reference["metrics"]["spectral_centroid"]
        ref_dom = real_reference["metrics"]["dominant_mode"]
        ref_tv = real_reference["metrics"]["mean_total_variation"]
        ref_low_modes = real_reference["metrics"]["low_mode_energy_fractions"]
        ref_acf = real_reference["artifacts"]["avg_autocorr"]
        ref_power = real_reference["artifacts"]["avg_power"]

    save_scalar_curve_plot(
        x_values=x_axis,
        y_values=spectral_centroids,
        save_path=os.path.join(args.outdir, "spectral_centroid.png"),
        title="Spectral centroid along reverse trajectory",
        ylabel="Spectral centroid (mode index)",
        reference_value=ref_centroid,
        reference_label="real",
    )

    save_scalar_curve_plot(
        x_values=x_axis,
        y_values=[float(v) for v in dominant_modes],
        save_path=os.path.join(args.outdir, "dominant_mode.png"),
        title="Dominant DCT mode along reverse trajectory",
        ylabel="Dominant mode index",
        reference_value=float(ref_dom) if ref_dom is not None else None,
        reference_label="real",
    )

    save_scalar_curve_plot(
        x_values=x_axis,
        y_values=mean_tvs,
        save_path=os.path.join(args.outdir, "total_variation.png"),
        title="Mean total variation along reverse trajectory",
        ylabel="Mean total variation",
        reference_value=ref_tv,
        reference_label="real",
    )

    save_low_mode_energy_plot(
        per_step_metrics=per_step_metrics,
        low_modes=args.low_modes,
        save_path=os.path.join(args.outdir, "low_mode_energy.png"),
        reference=ref_low_modes,
    )

    save_autocorr_trajectory_plot(
        avg_acf_steps=stacked["avg_autocorr"],
        save_path=os.path.join(args.outdir, "avg_autocorrelation_snapshots.png"),
        num_snapshots=args.num_snapshots,
        reference_acf=ref_acf,
    )

    save_power_snapshot_plot(
        avg_power_steps=stacked["avg_power"],
        save_path=os.path.join(args.outdir, "avg_power_snapshots.png"),
        num_snapshots=args.num_snapshots,
        max_freq_bins=args.max_freq_bins,
        reference_power=ref_power,
    )

    print("\nSaved trajectory metrics to:", args.outdir)
    print("Final-step summary:")
    final_metrics = per_step_metrics[-1]
    print(f"  spectral_centroid      = {final_metrics['spectral_centroid']:.4f}")
    print(f"  dominant_mode          = {final_metrics['dominant_mode']}")
    print(f"  mean_total_variation   = {final_metrics['mean_total_variation']:.6f}")
    for mode in args.low_modes:
        frac = final_metrics["low_mode_energy_fractions"][str(mode)]
        print(f"  energy <= mode {mode:2d}     = {frac:.6f}")


if __name__ == "__main__":
    warnings.simplefilter("ignore", FutureWarning)
    main()