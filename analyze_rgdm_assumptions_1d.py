'''
Analyze how well a real dataset matches the assumptions behind RGDM.

This script:
- loads real samples from the dataset config
- checks whether the DCT basis approximately diagonalizes the covariance
- fits the fixed-point spectrum v / (k^2 + m^2)
- tests Gaussianity of DCT coefficients
- measures coarse-to-fine low-pass reconstruction quality
- measures how predictable newly opened spectral shells are from visible modes
- optionally runs RG schedule forward/reverse self-consistency checks

Typical use:
- basic dataset analysis:
  python analyze_rgdm_assumptions_1d.py --config configs/your_config.json --outdir analyze_rgdm
- use more samples:
  python analyze_rgdm_assumptions_1d.py --config configs/your_config.json --num_samples 8192 --outdir analyze_rgdm
- also run schedule checks:
  python analyze_rgdm_assumptions_1d.py --config configs/your_config.json --outdir analyze_rgdm --run_schedule_checks

Main outputs:
- summary.json with the key assumption checks
- plots for covariance, spectrum fit, Gaussianity, reconstructions, and shell predictability
- optional forward/reverse consistency diagnostics when schedule checks are enabled

Use this script before training RGDM to verify whether the dataset is reasonably compatible with the intended RG assumptions.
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
        "This script requires ml_collections. Install it with:\n"
        "pip install ml-collections"
    ) from exc

from timeseries_dataset import get_timeseries_dataset
from spectral_utils import dct_1d_batch, idct_1d_batch, make_k_grid_1d, make_k_sq_1d


# ============================================================
# CLI / I/O
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze RGDM assumptions directly on the real dataset:\n"
            "- DCT-basis diagonalization check\n"
            "- fixed-point spectrum fit v/(k^2+m^2)\n"
            "- Gaussianity of DCT coefficients\n"
            "- coarse-to-fine reconstruction quality\n"
            "- shell predictability from visible modes\n"
            "- optional RG schedule forward/reverse self-consistency checks"
        )
    )
    parser.add_argument("--config", type=str, required=True, help="Path to dataset JSON config.")
    parser.add_argument("--outdir", type=str, default="analyze_rgdm_assumptions_1d")
    parser.add_argument("--num_samples", type=int, default=4096, help="Number of real samples to analyze.")
    parser.add_argument("--channel", type=int, default=0, help="Channel index to analyze.")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--max_cov_modes", type=int, default=128)
    parser.add_argument("--max_fit_mode", type=int, default=128)
    parser.add_argument("--max_lag", type=int, default=32)
    parser.add_argument("--num_mode_histograms", type=int, default=8)
    parser.add_argument("--num_preview_samples", type=int, default=6)

    parser.add_argument(
        "--recon_energy_fracs",
        type=float,
        nargs="*",
        default=[0.50, 0.75, 0.90, 0.95, 0.99],
        help="Energy fractions used for low-pass reconstruction analysis.",
    )

    parser.add_argument(
        "--shell_energy_fracs",
        type=float,
        nargs="*",
        default=[0.50, 0.75, 0.90, 0.95],
        help=(
            "Energy fractions defining visible/shell splits. "
            "Shells are consecutive intervals between these fractions."
        ),
    )
    parser.add_argument("--ridge_lambda", type=float, default=1e-3)

    parser.add_argument(
        "--m_grid_min",
        type=float,
        default=1e-3,
        help="Minimum fixed-point m candidate for spectrum fitting.",
    )
    parser.add_argument(
        "--m_grid_max",
        type=float,
        default=2.0,
        help="Maximum fixed-point m candidate for spectrum fitting.",
    )
    parser.add_argument("--m_grid_size", type=int, default=128)

    # Optional schedule checks
    parser.add_argument(
        "--run_schedule_checks",
        action="store_true",
        help="Also run forward / reverse consistency checks for an RG schedule.",
    )
    parser.add_argument(
        "--schedule_style",
        type=str,
        default="linear",
        choices=["linear", "exp"],
        help="RG cutoff schedule style used for schedule checks.",
    )
    parser.add_argument(
        "--uv_cutoff_scale",
        type=float,
        default=4.0,
        help="Used only for schedule_style='exp'.",
    )
    parser.add_argument(
        "--regulator_override",
        type=str,
        default=None,
        choices=[None, "simple", "smooth"],
        help="Optional override for the regulator in schedule checks.",
    )
    parser.add_argument(
        "--T_override",
        type=int,
        default=None,
        help="Optional override for T in schedule checks.",
    )
    parser.add_argument(
        "--k_cutoff_override",
        type=float,
        default=None,
        help="Optional override for k_cutoff in schedule checks.",
    )
    parser.add_argument(
        "--fixed_point_m_override",
        type=float,
        default=None,
        help="Optional override for fixed-point m in schedule checks.",
    )
    parser.add_argument(
        "--fixed_point_v_override",
        type=float,
        default=None,
        help="Optional override for fixed-point v in schedule checks.",
    )
    parser.add_argument(
        "--schedule_check_steps",
        type=int,
        nargs="*",
        default=None,
        help="Specific code-time steps to inspect for schedule checks.",
    )

    return parser.parse_args()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_config(config_path: str) -> tuple[ConfigDict, dict]:
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = json.load(f)
    return ConfigDict(raw_config), raw_config


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_serializable(obj):
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_serializable(v) for v in obj)
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return float(obj.item())
        return obj.detach().cpu().tolist()
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


# ============================================================
# Dataset
# ============================================================

def get_real_samples(cfg: ConfigDict, num_samples: int) -> torch.Tensor:
    ds = get_timeseries_dataset(
        cfg.dataset,
        n_samples=max(num_samples, cfg.get("n_samples", num_samples)),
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

    xs = [ds[i] for i in range(num_samples)]
    x = torch.stack(xs, dim=0).float()

    if x.dim() != 3:
        raise ValueError(f"Real samples must have shape (B, C, L), got {tuple(x.shape)}")

    return x


# ============================================================
# Basic spectral helpers
# ============================================================

def normalize_spectrum(power: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    power = power.clamp(min=0.0)
    return power / power.sum().clamp(min=eps)


def cumulative_energy(power: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    power = power.clamp(min=0.0)
    total = power.sum().clamp(min=eps)
    return torch.cumsum(power, dim=0) / total


def average_dct_power(x: torch.Tensor) -> torch.Tensor:
    x_hat = dct_1d_batch(x)
    return (x_hat ** 2).mean(dim=(0, 1))


def average_dct_magnitude(x: torch.Tensor) -> torch.Tensor:
    x_hat = dct_1d_batch(x)
    return x_hat.abs().mean(dim=(0, 1))


def average_autocorrelation(
    x: torch.Tensor,
    max_lag: int = 32,
    normalize: bool = True,
    center: bool = True,
) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError(f"x must have shape (B,C,L), got {tuple(x.shape)}")
    B, C, L = x.shape
    max_lag = min(max_lag, L - 1)

    if center:
        x = x - x.mean(dim=-1, keepdim=True)

    acfs = []
    for lag in range(max_lag + 1):
        a = x[..., : L - lag]
        b = x[..., lag:]
        acf_lag = (a * b).mean(dim=-1)
        acfs.append(acf_lag)

    acf = torch.stack(acfs, dim=-1).mean(dim=(0, 1))
    if normalize:
        acf = acf / acf[0].clamp(min=1e-12)
    return acf


def _channel_view(x: torch.Tensor, channel: int) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError(f"x must have shape (B,C,L), got {tuple(x.shape)}")
    if not (0 <= channel < x.shape[1]):
        raise ValueError(f"channel must be in [0, {x.shape[1]-1}], got {channel}")
    return x[:, channel:channel + 1, :]


def dct_coefficients_for_channel(x: torch.Tensor, channel: int) -> torch.Tensor:
    """
    Returns shape (B, L) for the selected channel.
    """
    x_ch = _channel_view(x, channel)
    x_hat = dct_1d_batch(x_ch).squeeze(1)
    return x_hat


def covariance_matrix_from_features(z: torch.Tensor) -> torch.Tensor:
    """
    z: (N, D)
    returns: (D, D)
    """
    if z.dim() != 2:
        raise ValueError(f"z must have shape (N,D), got {tuple(z.shape)}")
    if z.shape[0] < 2:
        raise ValueError("Need at least 2 samples to estimate covariance.")
    zc = z - z.mean(dim=0, keepdim=True)
    return (zc.T @ zc) / float(z.shape[0] - 1)


def correlation_matrix_from_cov(cov: torch.Tensor) -> torch.Tensor:
    d = torch.sqrt(torch.diag(cov).clamp(min=1e-12))
    denom = d[:, None] * d[None, :]
    return cov / denom.clamp(min=1e-12)


# ============================================================
# Fits and statistical summaries
# ============================================================

def fit_fixed_point_spectrum(
    power: torch.Tensor,
    k_sq: torch.Tensor,
    max_mode: int,
    m_grid_min: float,
    m_grid_max: float,
    m_grid_size: int,
    min_mode: int = 1,
) -> dict:
    """
    Fit:
        power_k ≈ v / (k^2 + m^2)

    using a grid search over m and closed-form least-squares for v.
    """
    power = power.detach().cpu().float().reshape(-1)
    k_sq = k_sq.detach().cpu().float().reshape(-1)

    max_mode = min(max_mode, power.shape[0])
    if min_mode >= max_mode:
        raise ValueError(f"Need min_mode < max_mode, got {min_mode} >= {max_mode}")

    idx = slice(min_mode, max_mode)
    target = power[idx].clamp(min=1e-12)
    k_sq_sel = k_sq[idx]

    m_grid = torch.logspace(
        math.log10(m_grid_min),
        math.log10(m_grid_max),
        steps=m_grid_size,
    )

    best = None
    best_err = float("inf")

    for m in m_grid:
        m_val = float(m.item())
        basis = 1.0 / (k_sq_sel + m_val ** 2 + 1e-12)

        denom = (basis * basis).sum().item()
        if denom <= 0.0:
            continue

        v_val = float((target * basis).sum().item() / denom)
        v_val = max(v_val, 1e-12)

        pred = v_val * basis
        log_err = float(torch.mean((torch.log(target) - torch.log(pred.clamp(min=1e-12))) ** 2).item())

        if log_err < best_err:
            best_err = log_err
            best = {
                "m": m_val,
                "v": v_val,
                "pred_full": v_val / (k_sq + m_val ** 2 + 1e-12),
                "pred_sel": pred,
            }

    if best is None:
        raise RuntimeError("Spectrum fit failed.")

    pred_sel = best["pred_sel"]
    ss_res = torch.sum((target - pred_sel) ** 2)
    ss_tot = torch.sum((target - target.mean()) ** 2).clamp(min=1e-12)
    r2 = float((1.0 - ss_res / ss_tot).item())

    rel_l2 = float(
        torch.sqrt(torch.sum((target - pred_sel) ** 2)) / torch.sqrt(torch.sum(target ** 2).clamp(min=1e-12))
    )
    log_rel_l2 = float(
        torch.sqrt(torch.sum((torch.log(target) - torch.log(pred_sel.clamp(min=1e-12))) ** 2))
        / math.sqrt(target.numel())
    )

    return {
        "m": best["m"],
        "v": best["v"],
        "fit_r2_linear": r2,
        "fit_rel_l2_linear": rel_l2,
        "fit_rmse_log": log_rel_l2,
        "pred_full": best["pred_full"],
        "fit_start_mode": min_mode,
        "fit_end_mode_exclusive": max_mode,
    }


def gaussianity_stats_per_mode(z: torch.Tensor, max_mode: int) -> dict:
    """
    z: DCT coefficients, shape (N, L)
    """
    z = z.detach().cpu().float()
    max_mode = min(max_mode, z.shape[1])
    zz = z[:, :max_mode]

    mean = zz.mean(dim=0)
    std = zz.std(dim=0, unbiased=False).clamp(min=1e-12)
    centered = zz - mean.unsqueeze(0)
    standardized = centered / std.unsqueeze(0)

    skew = (standardized ** 3).mean(dim=0)
    kurt = (standardized ** 4).mean(dim=0)
    excess_kurt = kurt - 3.0

    n = zz.shape[0]
    jb = (n / 6.0) * (skew ** 2 + 0.25 * excess_kurt ** 2)

    valid = slice(1, max_mode)

    return {
        "per_mode_mean": mean,
        "per_mode_std": std,
        "per_mode_skew": skew,
        "per_mode_excess_kurtosis": excess_kurt,
        "per_mode_jarque_bera": jb,
        "summary": {
            "median_abs_skew_excl_dc": float(skew[valid].abs().median().item()) if max_mode > 1 else float("nan"),
            "mean_abs_skew_excl_dc": float(skew[valid].abs().mean().item()) if max_mode > 1 else float("nan"),
            "median_abs_excess_kurtosis_excl_dc": float(excess_kurt[valid].abs().median().item()) if max_mode > 1 else float("nan"),
            "mean_abs_excess_kurtosis_excl_dc": float(excess_kurt[valid].abs().mean().item()) if max_mode > 1 else float("nan"),
            "median_jb_excl_dc": float(jb[valid].median().item()) if max_mode > 1 else float("nan"),
            "fraction_modes_abs_skew_lt_0p5_excl_dc": float((skew[valid].abs() < 0.5).float().mean().item()) if max_mode > 1 else float("nan"),
            "fraction_modes_abs_excess_kurtosis_lt_1_excl_dc": float((excess_kurt[valid].abs() < 1.0).float().mean().item()) if max_mode > 1 else float("nan"),
        },
    }


def choose_energy_mode_indices(power: torch.Tensor, fractions: list[float]) -> list[int]:
    cum = cumulative_energy(power)
    out = []
    for frac in fractions:
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"Each energy fraction must be in (0,1], got {frac}")
        idx = int(torch.searchsorted(cum, torch.tensor(frac)).item())
        idx = min(idx, power.shape[0] - 1)
        out.append(idx + 1)  # number of modes retained
    return out


def ridge_predict_shell(
    z: torch.Tensor,
    vis_dim: int,
    shell_start: int,
    shell_end: int,
    ridge_lambda: float,
    seed: int,
) -> dict:
    """
    Predict shell coefficients from visible coefficients with linear ridge regression.

    z: (N, L)
    visible = z[:, :vis_dim]
    shell   = z[:, shell_start:shell_end]
    """
    z = z.detach().cpu().float()
    N, L = z.shape

    if not (1 <= vis_dim <= L):
        raise ValueError(f"Invalid vis_dim={vis_dim} for L={L}")
    if not (0 <= shell_start < shell_end <= L):
        raise ValueError(f"Invalid shell [{shell_start}, {shell_end}) for L={L}")
    if shell_start < vis_dim:
        raise ValueError("Shell must start at or after the visible cutoff.")

    X = z[:, :vis_dim]
    Y = z[:, shell_start:shell_end]

    perm = torch.randperm(N, generator=torch.Generator().manual_seed(seed))
    n_train = max(int(0.8 * N), 1)
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]
    if test_idx.numel() == 0:
        test_idx = train_idx

    Xtr = X[train_idx]
    Ytr = Y[train_idx]
    Xte = X[test_idx]
    Yte = Y[test_idx]

    x_mean = Xtr.mean(dim=0, keepdim=True)
    y_mean = Ytr.mean(dim=0, keepdim=True)
    Xtrc = Xtr - x_mean
    Ytrc = Ytr - y_mean
    Xtec = Xte - x_mean
    Ytec = Yte - y_mean

    d = Xtrc.shape[1]
    xtx = Xtrc.T @ Xtrc
    reg = ridge_lambda * torch.eye(d, dtype=Xtrc.dtype)
    xty = Xtrc.T @ Ytrc
    W = torch.linalg.solve(xtx + reg, xty)

    Ypred = Xtec @ W + y_mean

    mse = torch.mean((Yte - Ypred) ** 2)
    rel_rmse = float(torch.sqrt(mse / torch.mean(Yte ** 2).clamp(min=1e-12)).item())

    ss_res = torch.sum((Yte - Ypred) ** 2)
    ss_tot = torch.sum((Yte - Yte.mean(dim=0, keepdim=True)) ** 2).clamp(min=1e-12)
    r2 = float((1.0 - ss_res / ss_tot).item())

    # Energy explained in the shell.
    shell_energy_true = torch.mean(torch.sum(Yte ** 2, dim=1))
    shell_energy_err = torch.mean(torch.sum((Yte - Ypred) ** 2, dim=1))
    shell_energy_explained = float((1.0 - shell_energy_err / shell_energy_true.clamp(min=1e-12)).item())

    return {
        "visible_modes": vis_dim,
        "shell_start": shell_start,
        "shell_end": shell_end,
        "shell_width": shell_end - shell_start,
        "test_r2": r2,
        "test_rel_rmse": rel_rmse,
        "shell_energy_explained": shell_energy_explained,
    }


# ============================================================
# Schedule checks
# ============================================================

def alpha_bar_from_cutoff(k_sq: torch.Tensor, cutoff: torch.Tensor, regulator: str) -> torch.Tensor:
    x = k_sq / (cutoff ** 2 + 1e-12)
    if regulator == "simple":
        return 1.0 / (1.0 + x)
    if regulator == "smooth":
        return 1.0 / (1.0 + x ** 2)
    raise ValueError(f"Unknown regulator: {regulator}")


def make_cutoff_schedule(
    k_max: float,
    k_cutoff: float,
    T: int,
    style: str,
    uv_cutoff_scale: float,
) -> torch.Tensor:
    if style == "linear":
        return torch.linspace(k_max, k_cutoff, T, dtype=torch.float32).view(T, 1, 1)
    if style == "exp":
        start = uv_cutoff_scale * k_max
        if T == 1:
            return torch.tensor([k_cutoff], dtype=torch.float32).view(1, 1, 1)
        exponents = torch.linspace(0.0, 1.0, T, dtype=torch.float32)
        values = start * ((k_cutoff / start) ** exponents)
        return values.view(T, 1, 1)
    raise ValueError(f"Unknown schedule style: {style}")


def build_rg_schedule_for_checks(
    cfg: ConfigDict,
    k_grid: torch.Tensor,
    k_sq: torch.Tensor,
    fit_m: float,
    fit_v: float,
    schedule_style: str,
    uv_cutoff_scale: float,
    regulator_override: Optional[str],
    T_override: Optional[int],
    k_cutoff_override: Optional[float],
    fixed_point_m_override: Optional[float],
    fixed_point_v_override: Optional[float],
) -> Optional[dict]:
    T = T_override if T_override is not None else cfg.get("T", None)
    k_cutoff = k_cutoff_override if k_cutoff_override is not None else cfg.get("k_cutoff", None)
    regulator = regulator_override if regulator_override is not None else cfg.get("regulator", "simple")

    if T is None or k_cutoff is None:
        return None

    T = int(T)
    k_cutoff = float(k_cutoff)
    fixed_point_m = float(fixed_point_m_override if fixed_point_m_override is not None else cfg.get("mL", fit_m))
    fixed_point_v = float(fixed_point_v_override if fixed_point_v_override is not None else fit_v)

    if fixed_point_m <= 0.0 or fixed_point_v <= 0.0:
        raise ValueError("fixed-point m and v must be > 0 for schedule checks.")

    k_max = float(k_grid.max().item())
    cutoff_schedule = make_cutoff_schedule(
        k_max=k_max,
        k_cutoff=k_cutoff,
        T=T,
        style=schedule_style,
        uv_cutoff_scale=uv_cutoff_scale,
    )

    alpha_bar_list = []
    mask_list = []

    for t in range(T):
        cut_t = cutoff_schedule[t:t + 1]
        alpha_bar_t = alpha_bar_from_cutoff(k_sq, cut_t, regulator)
        mask_t = (k_grid <= cut_t).float()
        alpha_bar_list.append(alpha_bar_t)
        mask_list.append(mask_t)

    alpha_bar = torch.cat(alpha_bar_list, dim=0).clamp(min=1e-8, max=1.0)
    mask = torch.cat(mask_list, dim=0)

    fixed_point_var = fixed_point_v / (k_sq + fixed_point_m ** 2 + 1e-12)
    beta_bar = fixed_point_var * (1.0 - alpha_bar)

    alpha_step_list = []
    beta_step_list = []
    prev_mask_list = []
    shell_mask_list = []

    zero = torch.zeros_like(mask[0:1])

    for t in range(T):
        if t == 0:
            alpha_step_t = alpha_bar[t:t + 1].clone()
            prev_mask_t = mask[t:t + 1].clone()
            shell_t = zero.clone()
        else:
            alpha_step_t = (alpha_bar[t:t + 1] / alpha_bar[t - 1:t].clamp(min=1e-12)).clamp(min=1e-8, max=1.0)
            prev_mask_t = mask[t - 1:t].clone()
            shell_t = (prev_mask_t - mask[t:t + 1]).clamp(min=0.0, max=1.0)
        beta_step_t = fixed_point_var * (1.0 - alpha_step_t)

        alpha_step_list.append(alpha_step_t)
        beta_step_list.append(beta_step_t)
        prev_mask_list.append(prev_mask_t)
        shell_mask_list.append(shell_t)

    return {
        "T": T,
        "k_cutoff": k_cutoff,
        "regulator": regulator,
        "cutoff_schedule": cutoff_schedule,
        "alpha_bar": alpha_bar,
        "beta_bar": beta_bar,
        "alpha_step": torch.cat(alpha_step_list, dim=0),
        "beta_step": torch.cat(beta_step_list, dim=0),
        "mask": mask,
        "prev_mask": torch.cat(prev_mask_list, dim=0),
        "shell_mask": torch.cat(shell_mask_list, dim=0),
        "fixed_point_m": fixed_point_m,
        "fixed_point_v": fixed_point_v,
        "fixed_point_var": fixed_point_var,
    }


def forward_consistency_check(
    x_hat_real: torch.Tensor,
    real_power: torch.Tensor,
    schedule: dict,
    steps_to_check: list[int],
    seed: int,
) -> dict:
    """
    For selected t:
      - build x_t_hat = sqrt(alpha_bar_t) x0_hat + xi_hat
      - compare empirical mean power to theoretical mean power
            E|x_t_hat|^2 = alpha_bar_t * E|x0_hat|^2 + beta_bar_t
    """
    set_seed(seed)
    results = []
    empirical_curves = {}
    theoretical_curves = {}

    x_hat_real = x_hat_real.detach().cpu().float()
    real_power = real_power.detach().cpu().float()

    for t in steps_to_check:
        alpha_bar_t = schedule["alpha_bar"][t].reshape(-1)
        beta_bar_t = schedule["beta_bar"][t].reshape(-1)

        eps = torch.randn_like(x_hat_real)
        xi_hat = torch.sqrt(beta_bar_t.unsqueeze(0).clamp(min=1e-12)) * eps
        x_t_hat = torch.sqrt(alpha_bar_t.unsqueeze(0).clamp(min=1e-12)) * x_hat_real + xi_hat

        empirical_power = (x_t_hat ** 2).mean(dim=0)
        theoretical_power = alpha_bar_t * real_power + beta_bar_t

        rel_l2 = float(
            torch.sqrt(torch.sum((empirical_power - theoretical_power) ** 2))
            / torch.sqrt(torch.sum(theoretical_power ** 2).clamp(min=1e-12))
        )

        results.append({
            "time_step": int(t),
            "forward_power_rel_l2": rel_l2,
        })
        empirical_curves[f"t_{t:04d}"] = empirical_power
        theoretical_curves[f"t_{t:04d}"] = theoretical_power

    return {
        "summary_rows": results,
        "empirical_power_curves": empirical_curves,
        "theoretical_power_curves": theoretical_curves,
    }


def reverse_self_consistency_check(
    x_hat_real: torch.Tensor,
    schedule: dict,
    steps_to_check: list[int],
    seed: int,
) -> dict:
    """
    Oracle reverse self-consistency:

    1) sample true x_{t-1} from the assumed marginal
    2) sample x_t from the assumed step transition
    3) reconstruct visible x_{t-1} mean from x_t using the TRUE marginal noise
    4) compare that oracle visible reverse mean to the true visible x_{t-1}
    5) compare shell marginal variances to the fixed-point shell law
    """
    set_seed(seed)
    rows = []
    x_hat_real = x_hat_real.detach().cpu().float()

    for t in steps_to_check:
        if t <= 0:
            continue

        alpha_bar_prev = schedule["alpha_bar"][t - 1].reshape(-1)
        alpha_bar_t = schedule["alpha_bar"][t].reshape(-1)
        alpha_step_t = schedule["alpha_step"][t].reshape(-1)
        beta_step_t = schedule["beta_step"][t].reshape(-1)
        beta_bar_t = schedule["beta_bar"][t].reshape(-1)
        mask_t = schedule["mask"][t].reshape(-1)
        shell_t = schedule["shell_mask"][t].reshape(-1)

        eps_prev = torch.randn_like(x_hat_real)
        x_prev_true = (
            torch.sqrt(alpha_bar_prev.unsqueeze(0).clamp(min=1e-12)) * x_hat_real
            + torch.sqrt(schedule["beta_bar"][t - 1].reshape(-1).unsqueeze(0).clamp(min=1e-12)) * eps_prev
        )

        eps_step = torch.randn_like(x_hat_real)
        x_t_true = (
            torch.sqrt(alpha_step_t.unsqueeze(0).clamp(min=1e-12)) * x_prev_true
            + torch.sqrt(beta_step_t.unsqueeze(0).clamp(min=1e-12)) * eps_step
        )

        # Oracle marginal noise at time t:
        xi_t_oracle = x_t_true - torch.sqrt(alpha_bar_t.unsqueeze(0).clamp(min=1e-12)) * x_hat_real

        visible_mean_oracle = (
            x_t_true - (beta_step_t.unsqueeze(0) / beta_bar_t.unsqueeze(0).clamp(min=1e-12)) * xi_t_oracle
        ) / torch.sqrt(alpha_step_t.unsqueeze(0).clamp(min=1e-12))

        vis_mask = mask_t.unsqueeze(0)
        shell_mask = shell_t.unsqueeze(0)

        vis_rel_rmse = float(
            torch.sqrt(torch.mean(((visible_mean_oracle - x_prev_true) * vis_mask) ** 2))
            / torch.sqrt(torch.mean((x_prev_true * vis_mask) ** 2).clamp(min=1e-12))
        )

        true_shell = x_prev_true * shell_mask
        target_shell_var = schedule["fixed_point_var"].reshape(-1).unsqueeze(0) * shell_mask
        true_shell_second_moment = (true_shell ** 2).mean(dim=0, keepdim=True)

        denom = torch.sqrt(torch.sum(target_shell_var ** 2).clamp(min=1e-12))
        shell_var_rel_l2 = float(
            torch.sqrt(torch.sum((true_shell_second_moment - target_shell_var) ** 2)) / denom
        )

        rows.append({
            "time_step": int(t),
            "oracle_visible_reverse_rel_rmse": vis_rel_rmse,
            "oracle_shell_variance_rel_l2": shell_var_rel_l2,
        })

    return {"summary_rows": rows}


# ============================================================
# Plotting
# ============================================================

def save_line_plot(
    curves: list[torch.Tensor],
    labels: list[str],
    path: str,
    title: str,
    xlabel: str,
    ylabel: str,
    max_points: Optional[int] = None,
    logy: bool = False,
) -> None:
    import matplotlib.pyplot as plt

    if len(curves) != len(labels):
        raise ValueError("curves and labels length mismatch")

    plt.figure(figsize=(10, 5))
    for curve, label in zip(curves, labels):
        y = curve.detach().cpu().float()
        if max_points is not None:
            y = y[:max_points]
        x = torch.arange(y.shape[0]).numpy()
        plt.plot(x, y.numpy(), label=label)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    if logy:
        plt.yscale("log")
    if len(labels) > 1:
        plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def save_heatmap(matrix: torch.Tensor, path: str, title: str) -> None:
    import matplotlib.pyplot as plt

    mat = matrix.detach().cpu().float().numpy()
    plt.figure(figsize=(7, 6))
    plt.imshow(mat, aspect="auto", origin="lower")
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def save_mode_histograms(
    z: torch.Tensor,
    mode_indices: list[int],
    path: str,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    z = z.detach().cpu().float()
    if len(mode_indices) == 0:
        return

    n = len(mode_indices)
    fig, axes = plt.subplots(n, 1, figsize=(8, 2.2 * n), squeeze=False)

    for row, mode in enumerate(mode_indices):
        axes[row, 0].hist(z[:, mode].numpy(), bins=60, density=True, alpha=0.7)
        axes[row, 0].grid(True, alpha=0.25)
        axes[row, 0].set_ylabel(f"k={mode}", rotation=0, labelpad=18)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_reconstruction_grid(
    x: torch.Tensor,
    reconstructions: list[torch.Tensor],
    recon_labels: list[str],
    path: str,
    max_samples: int = 6,
) -> None:
    import matplotlib.pyplot as plt

    x = x.detach().cpu().float()
    reconstructions = [r.detach().cpu().float() for r in reconstructions]

    n_rows = min(x.shape[0], max_samples)
    n_cols = 1 + len(reconstructions)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.8 * n_cols, 1.8 * n_rows), squeeze=False)

    for i in range(n_rows):
        axes[i, 0].plot(x[i, 0].numpy())
        axes[i, 0].set_title("real" if i == 0 else "")
        axes[i, 0].grid(True, alpha=0.25)

        for j, (r, label) in enumerate(zip(reconstructions, recon_labels), start=1):
            axes[i, j].plot(r[i, 0].numpy())
            axes[i, j].set_title(label if i == 0 else "")
            axes[i, j].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_bar_chart(rows: list[dict], value_key: str, path: str, title: str, ylabel: str) -> None:
    import matplotlib.pyplot as plt

    labels = []
    values = []
    for row in rows:
        labels.append(
            f"{row['visible_modes']}|[{row['shell_start']},{row['shell_end']})"
            if "visible_modes" in row
            else str(row.get("time_step", len(labels)))
        )
        values.append(float(row[value_key]))

    plt.figure(figsize=(max(8, 0.7 * len(labels)), 4.5))
    plt.bar(range(len(labels)), values)
    plt.xticks(range(len(labels)), labels, rotation=35, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# Main
# ============================================================

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    ensure_dir(args.outdir)

    cfg, raw_cfg = load_config(args.config)
    with open(os.path.join(args.outdir, "used_config.json"), "w", encoding="utf-8") as f:
        json.dump(raw_cfg, f, indent=2)

    print("Loading real samples...")
    x = get_real_samples(cfg, args.num_samples)
    B, C, L = x.shape
    print(f"Loaded x with shape {tuple(x.shape)}")

    if not (0 <= args.channel < C):
        raise ValueError(f"--channel must be in [0, {C-1}], got {args.channel}")

    x_ch = _channel_view(x, args.channel)                    # (B,1,L)
    x_hat = dct_coefficients_for_channel(x, args.channel)   # (B,L)
    k_grid = make_k_grid_1d(L).float().reshape(-1)          # (L,)
    k_sq = make_k_sq_1d(L).float().reshape(-1)              # (L,)

    real_power = average_dct_power(x_ch)                    # (L,)
    real_mag = average_dct_magnitude(x_ch)                  # (L,)
    real_acf = average_autocorrelation(x_ch, max_lag=args.max_lag)
    energy_cum = cumulative_energy(real_power)

    torch.save(x, os.path.join(args.outdir, "real_samples.pt"))
    torch.save(x_hat, os.path.join(args.outdir, "real_dct_coeffs_channel.pt"))
    torch.save(real_power, os.path.join(args.outdir, "real_avg_dct_power.pt"))
    torch.save(real_mag, os.path.join(args.outdir, "real_avg_dct_magnitude.pt"))
    torch.save(real_acf, os.path.join(args.outdir, "real_avg_autocorrelation.pt"))

    # --------------------------------------------------------
    # 1) DCT diagonalization check
    # --------------------------------------------------------
    print("Checking DCT covariance diagonalization...")
    cov_modes = min(args.max_cov_modes, L)
    cov = covariance_matrix_from_features(x_hat[:, :cov_modes])
    corr = correlation_matrix_from_cov(cov)

    diag = torch.diag(torch.diag(cov))
    off = cov - diag
    offdiag_ratio = float(torch.norm(off, p="fro").item() / torch.norm(cov, p="fro").clamp(min=1e-12).item())
    mean_abs_offdiag = float(off.abs().mean().item())
    mean_abs_diag = float(torch.diag(cov).abs().mean().item())
    offdiag_to_diag_mean_ratio = float(mean_abs_offdiag / max(mean_abs_diag, 1e-12))

    dct_diag_report = {
        "cov_modes_analyzed": cov_modes,
        "offdiag_fro_ratio": offdiag_ratio,
        "offdiag_to_diag_mean_abs_ratio": offdiag_to_diag_mean_ratio,
    }

    save_heatmap(cov, os.path.join(args.outdir, "dct_covariance_heatmap.png"), "DCT covariance heatmap")
    save_heatmap(corr, os.path.join(args.outdir, "dct_correlation_heatmap.png"), "DCT correlation heatmap")
    save_line_plot(
        [torch.diag(cov)],
        ["diag(cov)"],
        os.path.join(args.outdir, "dct_covariance_diagonal.png"),
        "Diagonal of DCT covariance",
        "Mode index",
        "Variance",
        max_points=cov_modes,
        logy=True,
    )

    # --------------------------------------------------------
    # 2) Fixed-point spectrum fit
    # --------------------------------------------------------
    print("Fitting fixed-point spectrum v/(k^2 + m^2)...")
    fit = fit_fixed_point_spectrum(
        power=real_power,
        k_sq=k_sq,
        max_mode=args.max_fit_mode,
        m_grid_min=args.m_grid_min,
        m_grid_max=args.m_grid_max,
        m_grid_size=args.m_grid_size,
        min_mode=1,
    )
    fit_pred_full = fit["pred_full"]

    save_line_plot(
        [real_power, fit_pred_full],
        ["empirical power", f"fit v/(k^2+m^2), m={fit['m']:.4g}, v={fit['v']:.4g}"],
        os.path.join(args.outdir, "spectrum_fit_linear.png"),
        "Average DCT power and fixed-point fit",
        "Mode index",
        "Power",
        max_points=args.max_fit_mode,
        logy=False,
    )
    save_line_plot(
        [real_power, fit_pred_full],
        ["empirical power", f"fit v/(k^2+m^2), m={fit['m']:.4g}, v={fit['v']:.4g}"],
        os.path.join(args.outdir, "spectrum_fit_log.png"),
        "Average DCT power and fixed-point fit (log scale)",
        "Mode index",
        "Power",
        max_points=args.max_fit_mode,
        logy=True,
    )
    save_line_plot(
        [energy_cum],
        ["cumulative energy"],
        os.path.join(args.outdir, "cumulative_energy.png"),
        "Cumulative DCT energy",
        "Mode index",
        "Cumulative energy",
        max_points=L,
        logy=False,
    )

    # --------------------------------------------------------
    # 3) Gaussianity of DCT coefficients
    # --------------------------------------------------------
    print("Checking Gaussianity of DCT coefficients...")
    gauss = gaussianity_stats_per_mode(x_hat, max_mode=args.max_fit_mode)

    skew = gauss["per_mode_skew"]
    excess_kurt = gauss["per_mode_excess_kurtosis"]
    jb = gauss["per_mode_jarque_bera"]

    save_line_plot(
        [skew.abs()],
        ["|skew|"],
        os.path.join(args.outdir, "gaussianity_abs_skew.png"),
        "Absolute skewness by DCT mode",
        "Mode index",
        "|skew|",
        max_points=args.max_fit_mode,
        logy=False,
    )
    save_line_plot(
        [excess_kurt.abs()],
        ["|excess kurtosis|"],
        os.path.join(args.outdir, "gaussianity_abs_excess_kurtosis.png"),
        "Absolute excess kurtosis by DCT mode",
        "Mode index",
        "|excess kurtosis|",
        max_points=args.max_fit_mode,
        logy=False,
    )
    save_line_plot(
        [jb],
        ["Jarque-Bera"],
        os.path.join(args.outdir, "gaussianity_jarque_bera.png"),
        "Jarque-Bera score by DCT mode",
        "Mode index",
        "JB",
        max_points=args.max_fit_mode,
        logy=True,
    )

    top_power_modes = torch.topk(real_power[1:min(args.max_fit_mode, L)], k=min(args.num_mode_histograms, max(1, min(args.max_fit_mode, L) - 1))).indices + 1
    mode_hist_indices = sorted({int(m.item()) for m in top_power_modes})
    save_mode_histograms(
        x_hat,
        mode_hist_indices,
        os.path.join(args.outdir, "dct_mode_histograms.png"),
        "Histograms of selected DCT modes",
    )

    # --------------------------------------------------------
    # 4) Coarse-to-fine reconstruction
    # --------------------------------------------------------
    print("Checking coarse-to-fine low-pass reconstruction...")
    recon_mode_counts = choose_energy_mode_indices(real_power, args.recon_energy_fracs)

    x_hat_full = dct_1d_batch(x_ch)  # (B,1,L)
    reconstructions = []
    recon_labels = []
    recon_rows = []

    for frac, m_keep in zip(args.recon_energy_fracs, recon_mode_counts):
        mask = torch.zeros(1, 1, L, dtype=x.dtype)
        mask[..., :m_keep] = 1.0
        x_rec = idct_1d_batch(x_hat_full * mask)

        rel_mse = float(
            torch.mean((x_rec - x_ch) ** 2).item() /
            max(torch.mean(x_ch ** 2).item(), 1e-12)
        )

        reconstructions.append(x_rec)
        recon_labels.append(f"{frac:.0%} ({m_keep}m)")
        recon_rows.append({
            "energy_fraction": float(frac),
            "num_modes_retained": int(m_keep),
            "avg_relative_mse": rel_mse,
        })

    save_reconstruction_grid(
        x=x_ch,
        reconstructions=reconstructions,
        recon_labels=recon_labels,
        path=os.path.join(args.outdir, "coarse_to_fine_reconstructions.png"),
        max_samples=args.num_preview_samples,
    )
    save_bar_chart(
        recon_rows,
        value_key="avg_relative_mse",
        path=os.path.join(args.outdir, "coarse_to_fine_reconstruction_error.png"),
        title="Low-pass reconstruction error vs retained energy",
        ylabel="Average relative MSE",
    )

    # --------------------------------------------------------
    # 5) Shell predictability from visible modes
    # --------------------------------------------------------
    print("Checking shell predictability from visible modes...")
    shell_mode_counts = choose_energy_mode_indices(real_power, args.shell_energy_fracs)
    shell_rows = []

    for i in range(len(shell_mode_counts) - 1):
        vis_dim = shell_mode_counts[i]
        shell_start = vis_dim
        shell_end = shell_mode_counts[i + 1]
        if shell_end <= shell_start:
            continue

        row = ridge_predict_shell(
            z=x_hat,
            vis_dim=vis_dim,
            shell_start=shell_start,
            shell_end=shell_end,
            ridge_lambda=args.ridge_lambda,
            seed=args.seed,
        )
        shell_rows.append(row)

    if shell_rows:
        save_bar_chart(
            shell_rows,
            value_key="test_r2",
            path=os.path.join(args.outdir, "shell_predictability_r2.png"),
            title="Linear shell predictability from visible modes",
            ylabel="Test R^2",
        )
        save_bar_chart(
            shell_rows,
            value_key="test_rel_rmse",
            path=os.path.join(args.outdir, "shell_predictability_rel_rmse.png"),
            title="Linear shell predictability from visible modes",
            ylabel="Test relative RMSE",
        )
        save_bar_chart(
            shell_rows,
            value_key="shell_energy_explained",
            path=os.path.join(args.outdir, "shell_predictability_energy_explained.png"),
            title="Linear shell predictability from visible modes",
            ylabel="Shell energy explained",
        )

    # --------------------------------------------------------
    # 6) Optional RG schedule checks
    # --------------------------------------------------------
    schedule_report = None
    forward_check = None
    reverse_check = None

    if args.run_schedule_checks:
        print("Running optional RG schedule checks...")
        schedule = build_rg_schedule_for_checks(
            cfg=cfg,
            k_grid=k_grid,
            k_sq=k_sq,
            fit_m=fit["m"],
            fit_v=fit["v"],
            schedule_style=args.schedule_style,
            uv_cutoff_scale=args.uv_cutoff_scale,
            regulator_override=args.regulator_override,
            T_override=args.T_override,
            k_cutoff_override=args.k_cutoff_override,
            fixed_point_m_override=args.fixed_point_m_override,
            fixed_point_v_override=args.fixed_point_v_override,
        )

        if schedule is None:
            print("Skipping schedule checks: config does not provide T/k_cutoff and no overrides were given.")
        else:
            schedule_report = {
                "T": int(schedule["T"]),
                "k_cutoff": float(schedule["k_cutoff"]),
                "regulator": str(schedule["regulator"]),
                "schedule_style": str(args.schedule_style),
                "uv_cutoff_scale": float(args.uv_cutoff_scale),
                "fixed_point_m": float(schedule["fixed_point_m"]),
                "fixed_point_v": float(schedule["fixed_point_v"]),
            }

            steps = args.schedule_check_steps
            if steps is None or len(steps) == 0:
                T = schedule["T"]
                steps = sorted(set([0, max(0, T // 4), max(0, T // 2), max(0, 3 * T // 4), T - 1]))

            forward_check = forward_consistency_check(
                x_hat_real=x_hat,
                real_power=real_power,
                schedule=schedule,
                steps_to_check=steps,
                seed=args.seed,
            )
            reverse_check = reverse_self_consistency_check(
                x_hat_real=x_hat,
                schedule=schedule,
                steps_to_check=steps,
                seed=args.seed,
            )

            for key, curve in forward_check["empirical_power_curves"].items():
                torch.save(curve, os.path.join(args.outdir, f"forward_empirical_power_{key}.pt"))
            for key, curve in forward_check["theoretical_power_curves"].items():
                torch.save(curve, os.path.join(args.outdir, f"forward_theoretical_power_{key}.pt"))

            # Per-step plots
            for step_row in forward_check["summary_rows"]:
                t = step_row["time_step"]
                key = f"t_{t:04d}"
                save_line_plot(
                    [
                        forward_check["empirical_power_curves"][key],
                        forward_check["theoretical_power_curves"][key],
                    ],
                    ["empirical forward power", "theoretical forward power"],
                    os.path.join(args.outdir, f"forward_consistency_power_{key}.png"),
                    f"Forward consistency at step {t}",
                    "Mode index",
                    "Power",
                    max_points=args.max_fit_mode,
                    logy=True,
                )

            if reverse_check["summary_rows"]:
                save_bar_chart(
                    reverse_check["summary_rows"],
                    value_key="oracle_visible_reverse_rel_rmse",
                    path=os.path.join(args.outdir, "reverse_oracle_visible_rel_rmse.png"),
                    title="Oracle one-step reverse consistency (visible modes)",
                    ylabel="Relative RMSE",
                )
                save_bar_chart(
                    reverse_check["summary_rows"],
                    value_key="oracle_shell_variance_rel_l2",
                    path=os.path.join(args.outdir, "reverse_oracle_shell_var_rel_l2.png"),
                    title="Oracle one-step reverse consistency (shell variance)",
                    ylabel="Relative L2 error",
                )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------
    summary = {
        "dataset": {
            "num_samples": int(B),
            "channels": int(C),
            "signal_length": int(L),
            "analyzed_channel": int(args.channel),
            "config_seed": int(cfg.get("seed", 0)),
        },
        "dct_diagonalization": dct_diag_report,
        "fixed_point_spectrum_fit": {
            "m": float(fit["m"]),
            "v": float(fit["v"]),
            "fit_r2_linear": float(fit["fit_r2_linear"]),
            "fit_rel_l2_linear": float(fit["fit_rel_l2_linear"]),
            "fit_rmse_log": float(fit["fit_rmse_log"]),
            "fit_start_mode": int(fit["fit_start_mode"]),
            "fit_end_mode_exclusive": int(fit["fit_end_mode_exclusive"]),
        },
        "gaussianity": gauss["summary"],
        "coarse_to_fine_reconstruction": recon_rows,
        "shell_predictability": shell_rows,
        "schedule": schedule_report,
        "forward_consistency": None if forward_check is None else forward_check["summary_rows"],
        "reverse_oracle_consistency": None if reverse_check is None else reverse_check["summary_rows"],
    }

    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(to_serializable(summary), f, indent=2)

    # Also save detailed tensors
    with open(os.path.join(args.outdir, "gaussianity_per_mode.json"), "w", encoding="utf-8") as f:
        json.dump(
            to_serializable({
                "per_mode_mean": gauss["per_mode_mean"],
                "per_mode_std": gauss["per_mode_std"],
                "per_mode_skew": gauss["per_mode_skew"],
                "per_mode_excess_kurtosis": gauss["per_mode_excess_kurtosis"],
                "per_mode_jarque_bera": gauss["per_mode_jarque_bera"],
            }),
            f,
            indent=2,
        )

    print("\n=== Key outputs ===")
    print(f"Off-diagonal covariance ratio      : {summary['dct_diagonalization']['offdiag_fro_ratio']:.6f}")
    print(f"Fixed-point fit m                 : {summary['fixed_point_spectrum_fit']['m']:.6f}")
    print(f"Fixed-point fit v                 : {summary['fixed_point_spectrum_fit']['v']:.6f}")
    print(f"Fixed-point fit rel L2            : {summary['fixed_point_spectrum_fit']['fit_rel_l2_linear']:.6f}")
    print(f"Median |skew| excl DC             : {summary['gaussianity']['median_abs_skew_excl_dc']:.6f}")
    print(f"Median |excess kurtosis| excl DC  : {summary['gaussianity']['median_abs_excess_kurtosis_excl_dc']:.6f}")

    if recon_rows:
        best_recon = recon_rows[-1]
        print(
            f"Low-pass recon @ {best_recon['energy_fraction']:.0%} energy "
            f"({best_recon['num_modes_retained']} modes): rel MSE={best_recon['avg_relative_mse']:.6f}"
        )

    if shell_rows:
        for row in shell_rows:
            print(
                f"Shell {row['shell_start']:03d}:{row['shell_end']:03d} from vis<{row['visible_modes']:03d} | "
                f"R2={row['test_r2']:.4f} | relRMSE={row['test_rel_rmse']:.4f} | "
                f"energy_explained={row['shell_energy_explained']:.4f}"
            )

    if forward_check is not None:
        print("\nForward consistency:")
        for row in forward_check["summary_rows"]:
            print(
                f"  step {row['time_step']:03d} | forward_power_rel_l2={row['forward_power_rel_l2']:.6f}"
            )

    if reverse_check is not None:
        print("\nOracle reverse self-consistency:")
        for row in reverse_check["summary_rows"]:
            print(
                f"  step {row['time_step']:03d} | visible_rel_rmse={row['oracle_visible_reverse_rel_rmse']:.6f} | "
                f"shell_var_rel_l2={row['oracle_shell_variance_rel_l2']:.6f}"
            )

    print(f"\nSaved outputs to: {args.outdir}")


if __name__ == "__main__":
    warnings.simplefilter("ignore", FutureWarning)
    main()