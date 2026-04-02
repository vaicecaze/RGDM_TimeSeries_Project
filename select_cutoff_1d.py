'''
Select data-driven RGDM cutoffs from the real dataset spectrum and optionally rank trained runs by spectral match.

This script:
- loads real samples from the dataset config
- computes the average DCT power spectrum
- proposes k_cutoff values from cumulative energy targets (for example 80%, 90%, 95%, 99%)
- computes a simple elbow-based cutoff
- optionally compares generated sample files (.pt) to the real spectrum and ranks them

Typical usage:
- propose cutoffs from real data only:
  python select_cutoff_1d.py --config configs/your_config.json --outdir cutoff_selection
- use custom energy targets:
  python select_cutoff_1d.py --config configs/your_config.json --energy_targets 0.85 0.90 0.95 --outdir cutoff_selection
- rank trained runs by spectral match:
  python select_cutoff_1d.py --config configs/your_config.json --generated run1/samples.pt run2/samples.pt --labels k035 k050 --outdir cutoff_selection

Main outputs:
- cutoff_suggestions.json
- ranking_by_spectral_match.json (if --generated is used)
- real_cumulative_energy.png
- avg_dct_power_comparison.png (if --generated is used)
'''

import os
import json
import math
import argparse
import warnings
from typing import Optional

import torch

try:
    from ml_collections import ConfigDict
except ImportError as exc:
    raise ImportError(
        "select_cutoff_1d.py requires ml_collections. Install it with:\n"
        "pip install ml-collections"
    ) from exc

from timeseries_dataset import get_timeseries_dataset
from spectral_utils import dct_1d_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select a data-driven RGDM cutoff from real spectra and optionally rank trained cutoffs."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to dataset/training JSON config.",
    )
    parser.add_argument(
        "--num_real",
        type=int,
        default=512,
        help="Number of real samples used to estimate the average spectrum.",
    )
    parser.add_argument(
        "--energy_targets",
        type=float,
        nargs="+",
        default=[0.80, 0.90, 0.95, 0.99],
        help="Cumulative energy targets used to propose cutoffs.",
    )
    parser.add_argument(
        "--generated",
        type=str,
        nargs="*",
        default=None,
        help=(
            "Optional list of generated sample .pt files. "
            "If provided, they will be ranked by spectral match to the real data."
        ),
    )
    parser.add_argument(
        "--labels",
        type=str,
        nargs="*",
        default=None,
        help="Optional labels matching --generated, e.g. rgdm_k0.05 rgdm_k0.10 rgdm_k0.15",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="cutoff_selection",
        help="Directory for outputs.",
    )
    parser.add_argument(
        "--max_bins",
        type=int,
        default=None,
        help="Optional max number of DCT bins to consider in scoring/plots.",
    )
    return parser.parse_args()


def load_config(config_path: str) -> tuple[ConfigDict, dict]:
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = json.load(f)
    return ConfigDict(raw_config), raw_config


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_real_samples(cfg: ConfigDict, num_real: int) -> torch.Tensor:
    ds = get_timeseries_dataset(
        cfg.dataset,
        n_samples=max(num_real, cfg.get("n_samples", num_real)),
        length=cfg.signal_length,
        channels=cfg.channels,
        min_components=cfg.get("min_components", 2),
        max_components=cfg.get("max_components", 6),
        freq_low=cfg.get("freq_low", 1.0),
        freq_high=cfg.get("freq_high", 24.0),
        amplitude_low=cfg.get("amplitude_low", 0.2),
        amplitude_high=cfg.get("amplitude_high", 1.0),
        add_trend=cfg.get("add_trend", True),
        trend_scale=cfg.get("trend_scale", 0.3),
        add_burst=cfg.get("add_burst", True),
        burst_scale=cfg.get("burst_scale", 0.4),
        burst_freq_low=cfg.get("burst_freq_low", 16.0),
        burst_freq_high=cfg.get("burst_freq_high", 48.0),
        burst_width_low=cfg.get("burst_width_low", 0.03),
        burst_width_high=cfg.get("burst_width_high", 0.12),
        noise_std=cfg.get("noise_std", 0.02),
        normalize=cfg.get("normalize", "per_sample"),
        return_metadata=False,
        seed=cfg.get("seed", 0),
    )

    xs = [ds[i] for i in range(num_real)]
    return torch.stack(xs, dim=0)  # (B, C, L)


def load_generated_samples(path: str) -> torch.Tensor:
    x = torch.load(path, map_location="cpu")
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{path} does not contain a tensor.")
    if x.dim() != 3:
        raise ValueError(f"{path} must contain shape (B, C, L), got {tuple(x.shape)}")
    return x.float()


def average_dct_power(x: torch.Tensor) -> torch.Tensor:
    """
    x: (B, C, L)
    returns: (L,)
    """
    x_hat = dct_1d_batch(x)
    return x_hat.pow(2).mean(dim=(0, 1))


def normalize_spectrum(s: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    denom = s.sum().clamp(min=eps)
    return s / denom


def cumulative_energy(power: torch.Tensor) -> torch.Tensor:
    power = power.clamp(min=0.0)
    total = power.sum().clamp(min=1e-12)
    return torch.cumsum(power, dim=0) / total


def mode_to_k(mode_index: int, signal_length: int) -> float:
    return math.pi * mode_index / signal_length


def choose_cutoff_from_energy(power: torch.Tensor, target: float, signal_length: int) -> dict:
    if not (0.0 < target < 1.0):
        raise ValueError(f"target must be in (0,1), got {target}")

    cum = cumulative_energy(power)
    idx = int(torch.nonzero(cum >= target, as_tuple=False)[0].item())
    return {
        "target_energy": float(target),
        "mode_index": idx,
        "k_cutoff": float(mode_to_k(idx, signal_length)),
        "achieved_energy": float(cum[idx].item()),
    }


def choose_cutoff_from_elbow(power: torch.Tensor, signal_length: int) -> dict:
    """
    Simple elbow detector on normalized cumulative energy:
    pick the point farthest above the diagonal line.
    """
    cum = cumulative_energy(power)
    n = power.shape[0]

    x = torch.linspace(0.0, 1.0, n)
    y = cum
    distance = y - x
    idx = int(torch.argmax(distance).item())

    return {
        "method": "elbow",
        "mode_index": idx,
        "k_cutoff": float(mode_to_k(idx, signal_length)),
        "achieved_energy": float(cum[idx].item()),
    }


def spectral_distance(
    real_power: torch.Tensor,
    gen_power: torch.Tensor,
    max_bins: Optional[int] = None,
    metric: str = "l1",
) -> float:
    if max_bins is not None:
        real_power = real_power[:max_bins]
        gen_power = gen_power[:max_bins]

    real_n = normalize_spectrum(real_power)
    gen_n = normalize_spectrum(gen_power)

    if metric == "l1":
        return float(torch.abs(real_n - gen_n).sum().item())
    if metric == "l2":
        return float(torch.sqrt(torch.sum((real_n - gen_n) ** 2)).item())

    raise ValueError(f"Unknown metric: {metric}")


def save_spectrum_plot(
    spectra: list[torch.Tensor],
    labels: list[str],
    save_path: str,
    title: str,
    ylabel: str,
    max_bins: Optional[int] = None,
) -> None:
    import matplotlib.pyplot as plt

    if len(spectra) != len(labels):
        raise ValueError("spectra and labels length mismatch")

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
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    cfg, raw_cfg = load_config(args.config)
    ensure_dir(args.outdir)

    with open(os.path.join(args.outdir, "used_config.json"), "w", encoding="utf-8") as f:
        json.dump(raw_cfg, f, indent=2)

    print("Loading real samples...")
    real_samples = load_real_samples(cfg, args.num_real)
    real_power = average_dct_power(real_samples)
    real_cum = cumulative_energy(real_power)

    torch.save(real_samples, os.path.join(args.outdir, "real_samples.pt"))
    torch.save(real_power, os.path.join(args.outdir, "real_avg_dct_power.pt"))
    torch.save(real_cum, os.path.join(args.outdir, "real_cumulative_energy.pt"))

    # Data-driven cutoff suggestions
    suggestions = []
    for target in args.energy_targets:
        suggestion = choose_cutoff_from_energy(real_power, target, cfg.signal_length)
        suggestions.append(suggestion)

    elbow = choose_cutoff_from_elbow(real_power, cfg.signal_length)

    print("\n=== Data-driven cutoff suggestions from real spectrum ===")
    for s in suggestions:
        print(
            f"target={s['target_energy']:.2f} -> mode={s['mode_index']:3d}, "
            f"k_cutoff={s['k_cutoff']:.6f}, achieved_energy={s['achieved_energy']:.4f}"
        )

    print(
        f"elbow -> mode={elbow['mode_index']:3d}, "
        f"k_cutoff={elbow['k_cutoff']:.6f}, achieved_energy={elbow['achieved_energy']:.4f}"
    )

    with open(os.path.join(args.outdir, "cutoff_suggestions.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "energy_targets": suggestions,
                "elbow": elbow,
            },
            f,
            indent=2,
        )

    # Optional ranking of already-trained cutoffs
    ranking = []
    if args.generated is not None and len(args.generated) > 0:
        if args.labels is None or len(args.labels) != len(args.generated):
            raise ValueError("If --generated is provided, --labels must also be provided with same length.")

        spectra = [real_power]
        names = ["real"]

        print("\n=== Ranking trained runs by spectral match ===")
        for gen_path, label in zip(args.generated, args.labels):
            gen_samples = load_generated_samples(gen_path)
            gen_power = average_dct_power(gen_samples)

            l1 = spectral_distance(real_power, gen_power, max_bins=args.max_bins, metric="l1")
            l2 = spectral_distance(real_power, gen_power, max_bins=args.max_bins, metric="l2")

            ranking.append(
                {
                    "label": label,
                    "path": gen_path,
                    "l1_distance": l1,
                    "l2_distance": l2,
                }
            )

            print(f"{label:20s}  L1={l1:.6f}  L2={l2:.6f}")

            spectra.append(gen_power)
            names.append(label)

            safe_label = label.replace(" ", "_")
            torch.save(gen_power, os.path.join(args.outdir, f"{safe_label}_avg_dct_power.pt"))

        ranking = sorted(ranking, key=lambda d: d["l1_distance"])

        with open(os.path.join(args.outdir, "ranking_by_spectral_match.json"), "w", encoding="utf-8") as f:
            json.dump(ranking, f, indent=2)

        save_spectrum_plot(
            spectra=spectra,
            labels=names,
            save_path=os.path.join(args.outdir, "avg_dct_power_comparison.png"),
            title="Average DCT power spectrum",
            ylabel="Average |DCT(x)|^2",
            max_bins=args.max_bins,
        )

    # Save cumulative-energy plot
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))
    x_axis = torch.arange(real_cum.shape[0]).numpy()
    plt.plot(x_axis, real_cum.numpy(), label="real cumulative energy")
    for s in suggestions:
        plt.axvline(s["mode_index"], linestyle="--", alpha=0.5)
    plt.axvline(elbow["mode_index"], linestyle=":", alpha=0.8, label="elbow")
    plt.title("Real cumulative DCT energy")
    plt.xlabel("DCT mode index")
    plt.ylabel("Cumulative energy fraction")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "real_cumulative_energy.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nSaved outputs to: {args.outdir}")


if __name__ == "__main__":
    warnings.simplefilter("ignore", FutureWarning)
    main()