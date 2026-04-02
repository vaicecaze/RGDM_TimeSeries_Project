'''
Calibrate paper-faithful RGDM parameters directly from a dataset config.

This script:
- loads real samples from the dataset defined in the config
- fits the fixed-point spectrum parameters fixed_point_m and fixed_point_v
- proposes a data-driven k_cutoff from retained spectral energy / reconstruction error
- proposes a suitable T from shell-width statistics
- proposes a uv_cutoff_scale from the chosen regulator
- saves everything into a JSON file that can be reused to patch an RGDM config

Typical use:
- basic calibration:
  python calibrate_rgdm_params_1d.py --config configs/your_dataset.json --out_json rgdm_calibration.json
- use more samples:
  python calibrate_rgdm_params_1d.py --config configs/your_dataset.json --num_samples 8192 --out_json rgdm_calibration.json
- override regulator explicitly:
  python calibrate_rgdm_params_1d.py --config configs/your_dataset.json --regulator smooth --out_json rgdm_calibration.json

Main output:
- a JSON file containing:
    fixed_point_m
    fixed_point_v
    k_cutoff
    T
    uv_cutoff_scale
    regulator
'''

import os
import json
import math
import argparse
from typing import Optional, Sequence

import torch

from timeseries_dataset import get_timeseries_dataset
from spectral_utils import dct_1d_batch, idct_1d_batch, make_k_grid_1d, make_k_sq_1d


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate RGDM parameters from a dataset config.\n"
            "Outputs a JSON with fitted fixed-point parameters and recommended RGDM settings."
        )
    )
    parser.add_argument("--config", type=str, required=True, help="Path to the dataset/config JSON.")
    parser.add_argument("--out_json", type=str, default="rgdm_calibration.json", help="Output JSON path.")
    parser.add_argument("--num_samples", type=int, default=4096, help="Number of samples used for calibration.")
    parser.add_argument("--channel", type=int, default=0, help="Channel index to analyze.")
    parser.add_argument("--seed", type=int, default=0)

    # Fixed-point fit
    parser.add_argument("--fit_min_mode", type=int, default=1)
    parser.add_argument("--fit_max_mode", type=int, default=128)
    parser.add_argument("--m_grid_min", type=float, default=1e-3)
    parser.add_argument("--m_grid_max", type=float, default=2.0)
    parser.add_argument("--m_grid_size", type=int, default=128)

    # k_cutoff calibration
    parser.add_argument(
        "--candidate_energy_fracs",
        type=float,
        nargs="*",
        default=[0.90, 0.95, 0.99],
        help="Candidate retained-energy fractions for k_cutoff selection.",
    )
    parser.add_argument(
        "--recon_error_threshold",
        type=float,
        default=0.05,
        help="Choose the smallest retained-energy candidate whose reconstruction rel-MSE is <= this threshold.",
    )

    # T calibration
    parser.add_argument(
        "--t_candidates",
        type=int,
        nargs="*",
        default=[40, 60, 80, 100, 120, 160, 200],
        help="Candidate T values.",
    )
    parser.add_argument(
        "--target_mean_shell_width",
        type=float,
        default=2.0,
        help="Preferred average width of non-empty shells in reverse.",
    )
    parser.add_argument(
        "--max_shell_width_target",
        type=int,
        default=4,
        help="Preferred maximum shell width in reverse.",
    )

    # uv_cutoff_scale calibration
    parser.add_argument(
        "--regulator",
        type=str,
        default=None,
        choices=[None, "simple", "smooth"],
        help="Override regulator. If omitted, uses config value, else defaults to 'smooth'.",
    )
    parser.add_argument(
        "--target_alpha_t0_at_kmax",
        type=float,
        default=0.99,
        help="Desired alpha_bar at the highest mode for t=0 when choosing uv_cutoff_scale.",
    )
    parser.add_argument(
        "--uv_round_step",
        type=float,
        default=0.5,
        help="Round uv_cutoff_scale up to a multiple of this value.",
    )
    parser.add_argument(
        "--uv_cutoff_scale_min",
        type=float,
        default=1.0,
        help="Minimum allowed uv_cutoff_scale.",
    )

    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def to_python(obj):
    if isinstance(obj, dict):
        return {k: to_python(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_python(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_python(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return float(obj.item())
        return obj.detach().cpu().tolist()
    if isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    return str(obj)


def instantiate_dataset(raw_cfg: dict, num_samples: int):
    cfg = dict(raw_cfg)
    dataset_key = cfg.pop("dataset")
    cfg["n_samples"] = max(int(cfg.get("n_samples", num_samples)), int(num_samples))
    cfg["return_metadata"] = False
    ds = get_timeseries_dataset(dataset_key, **cfg)
    return ds, dataset_key


def sample_dataset(ds, num_samples: int) -> torch.Tensor:
    xs = [ds[i] for i in range(num_samples)]
    x = torch.stack(xs, dim=0).float()
    if x.dim() != 3:
        raise ValueError(f"Expected samples of shape (B, C, L), got {tuple(x.shape)}")
    return x


def average_dct_power(x: torch.Tensor) -> torch.Tensor:
    x_hat = dct_1d_batch(x)
    return (x_hat ** 2).mean(dim=(0, 1))


def cumulative_energy(power: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    power = power.clamp(min=0.0)
    return torch.cumsum(power, dim=0) / power.sum().clamp(min=eps)


def fit_fixed_point_spectrum(
    power: torch.Tensor,
    k_sq: torch.Tensor,
    fit_min_mode: int,
    fit_max_mode: int,
    m_grid_min: float,
    m_grid_max: float,
    m_grid_size: int,
) -> dict:
    power = power.detach().cpu().float().reshape(-1)
    k_sq = k_sq.detach().cpu().float().reshape(-1)

    fit_max_mode = min(int(fit_max_mode), power.shape[0])
    fit_min_mode = max(int(fit_min_mode), 1)

    if not (0 <= fit_min_mode < fit_max_mode <= power.shape[0]):
        raise ValueError(
            f"Invalid fit range: fit_min_mode={fit_min_mode}, fit_max_mode={fit_max_mode}, "
            f"num_modes={power.shape[0]}"
        )

    target = power[fit_min_mode:fit_max_mode].clamp(min=1e-12)
    k_sq_sel = k_sq[fit_min_mode:fit_max_mode]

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

        denom = float((basis * basis).sum().item())
        if denom <= 0.0:
            continue

        v_val = float((target * basis).sum().item() / denom)
        v_val = max(v_val, 1e-12)

        pred = v_val * basis
        log_err = float(torch.mean((torch.log(target) - torch.log(pred.clamp(min=1e-12))) ** 2).item())

        if log_err < best_err:
            best_err = log_err
            best = {
                "fixed_point_m": m_val,
                "fixed_point_v": v_val,
                "pred_full": v_val / (k_sq + m_val ** 2 + 1e-12),
                "pred_sel": pred,
            }

    if best is None:
        raise RuntimeError("Failed to fit fixed-point spectrum.")

    pred_sel = best["pred_sel"]
    ss_res = torch.sum((target - pred_sel) ** 2)
    ss_tot = torch.sum((target - target.mean()) ** 2).clamp(min=1e-12)

    rel_l2 = float(
        torch.sqrt(torch.sum((target - pred_sel) ** 2)) /
        torch.sqrt(torch.sum(target ** 2).clamp(min=1e-12))
    )

    return {
        "fixed_point_m": float(best["fixed_point_m"]),
        "fixed_point_v": float(best["fixed_point_v"]),
        "fit_rel_l2_linear": rel_l2,
        "fit_r2_linear": float((1.0 - ss_res / ss_tot).item()),
        "fit_rmse_log": float(best_err ** 0.5),
        "fit_min_mode": int(fit_min_mode),
        "fit_max_mode_exclusive": int(fit_max_mode),
        "pred_full": best["pred_full"],
    }


def retained_modes_for_energy(power: torch.Tensor, frac: float) -> tuple[int, float]:
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"Energy fraction must be in (0, 1], got {frac}")
    cum = cumulative_energy(power)
    idx = int(torch.searchsorted(cum, torch.tensor(frac, dtype=cum.dtype)).item())
    idx = min(idx, power.shape[0] - 1)
    return idx + 1, float(cum[idx].item())


def relative_lowpass_reconstruction_mse(x: torch.Tensor, num_modes_retained: int) -> float:
    if x.dim() != 3:
        raise ValueError(f"x must have shape (B, C, L), got {tuple(x.shape)}")
    _, _, L = x.shape
    num_modes_retained = max(1, min(int(num_modes_retained), L))

    x_hat = dct_1d_batch(x)
    mask = torch.zeros(1, 1, L, dtype=x.dtype, device=x.device)
    mask[..., :num_modes_retained] = 1.0
    x_rec = idct_1d_batch(x_hat * mask)

    denom = torch.mean(x ** 2).clamp(min=1e-12)
    rel_mse = torch.mean((x_rec - x) ** 2) / denom
    return float(rel_mse.item())


def calibrate_k_cutoff(
    x: torch.Tensor,
    power: torch.Tensor,
    k_grid: torch.Tensor,
    energy_fracs: Sequence[float],
    recon_error_threshold: float,
) -> dict:
    candidates = []
    for frac in energy_fracs:
        m_keep, actual_energy = retained_modes_for_energy(power, float(frac))
        k_cutoff = float(k_grid[m_keep - 1].item())
        rel_mse = relative_lowpass_reconstruction_mse(x, m_keep)

        candidates.append(
            {
                "target_retained_energy": float(frac),
                "actual_retained_energy": float(actual_energy),
                "num_modes_retained": int(m_keep),
                "mode_index_last_retained": int(m_keep - 1),
                "k_cutoff": float(k_cutoff),
                "relative_reconstruction_mse": float(rel_mse),
            }
        )

    valid = [row for row in candidates if row["relative_reconstruction_mse"] <= recon_error_threshold]

    if len(valid) > 0:
        recommended = min(
            valid,
            key=lambda row: (row["actual_retained_energy"], row["num_modes_retained"]),
        )
        reason = (
            "smallest retained-energy candidate whose reconstruction relative MSE "
            f"is <= {recon_error_threshold}"
        )
    else:
        recommended = min(
            candidates,
            key=lambda row: (row["relative_reconstruction_mse"], -row["actual_retained_energy"]),
        )
        reason = (
            "no candidate met the reconstruction threshold; chose the candidate "
            "with the smallest reconstruction relative MSE"
        )

    return {
        "reconstruction_error_threshold": float(recon_error_threshold),
        "candidates": candidates,
        "recommended": dict(recommended),
        "selection_reason": reason,
    }


def make_exponential_cutoff_schedule(
    k_max: float,
    k_cutoff: float,
    T: int,
    uv_cutoff_scale: float,
) -> torch.Tensor:
    if T <= 0:
        raise ValueError(f"T must be > 0, got {T}")
    if uv_cutoff_scale < 1.0:
        raise ValueError(f"uv_cutoff_scale must be >= 1.0, got {uv_cutoff_scale}")
    if k_cutoff <= 0.0:
        raise ValueError(f"k_cutoff must be > 0, got {k_cutoff}")

    start = uv_cutoff_scale * k_max
    if T == 1:
        return torch.tensor([k_cutoff], dtype=torch.float32)

    exponents = torch.linspace(0.0, 1.0, T, dtype=torch.float32)
    return start * ((k_cutoff / start) ** exponents)


def shell_statistics_for_T(
    k_grid: torch.Tensor,
    k_cutoff: float,
    T: int,
    uv_cutoff_scale: float,
) -> dict:
    k_grid = k_grid.detach().cpu().float().reshape(-1)
    k_max = float(k_grid.max().item())

    cutoffs = make_exponential_cutoff_schedule(
        k_max=k_max,
        k_cutoff=float(k_cutoff),
        T=int(T),
        uv_cutoff_scale=float(uv_cutoff_scale),
    )

    visible_counts = torch.tensor(
        [int((k_grid <= c).sum().item()) for c in cutoffs],
        dtype=torch.int64,
    )

    if visible_counts.numel() <= 1:
        shell_widths = torch.zeros(0, dtype=torch.int64)
    else:
        shell_widths = visible_counts[:-1] - visible_counts[1:]

    nonzero = shell_widths[shell_widths > 0]

    if nonzero.numel() == 0:
        mean_nonzero = float("inf")
        median_nonzero = float("inf")
        max_nonzero = 0
    else:
        mean_nonzero = float(nonzero.float().mean().item())
        median_nonzero = float(nonzero.float().median().item())
        max_nonzero = int(nonzero.max().item())

    empty_fraction = 0.0
    if shell_widths.numel() > 0:
        empty_fraction = float((shell_widths == 0).float().mean().item())

    return {
        "T": int(T),
        "visible_modes_at_t0": int(visible_counts[0].item()),
        "visible_modes_at_tT": int(visible_counts[-1].item()),
        "num_reverse_shell_steps": int(shell_widths.numel()),
        "num_nonempty_shell_steps": int(nonzero.numel()),
        "mean_nonzero_shell_width": float(mean_nonzero),
        "median_nonzero_shell_width": float(median_nonzero),
        "max_shell_width": int(max_nonzero),
        "empty_step_fraction": float(empty_fraction),
        "shell_widths": [int(v) for v in shell_widths.tolist()],
    }


def calibrate_T(
    k_grid: torch.Tensor,
    k_cutoff: float,
    T_candidates: Sequence[int],
    uv_cutoff_scale: float,
    target_mean_shell_width: float,
    max_shell_width_target: int,
) -> dict:
    candidates = []
    for T in T_candidates:
        stats = shell_statistics_for_T(
            k_grid=k_grid,
            k_cutoff=float(k_cutoff),
            T=int(T),
            uv_cutoff_scale=float(uv_cutoff_scale),
        )
        candidates.append(stats)

    valid = [
        row for row in candidates
        if row["mean_nonzero_shell_width"] <= target_mean_shell_width
        and row["max_shell_width"] <= max_shell_width_target
    ]

    if len(valid) > 0:
        recommended = min(valid, key=lambda row: (row["T"], row["empty_step_fraction"]))
        reason = (
            "smallest T such that mean non-empty shell width and max shell width "
            "meet the requested targets"
        )
    else:
        def score(row: dict) -> float:
            mean_penalty = abs(row["mean_nonzero_shell_width"] - target_mean_shell_width)
            max_penalty = max(0.0, row["max_shell_width"] - max_shell_width_target)
            empty_penalty = 0.25 * row["empty_step_fraction"]
            return mean_penalty + 10.0 * max_penalty + empty_penalty

        recommended = min(candidates, key=lambda row: (score(row), row["T"]))
        reason = (
            "no T candidate met both shell-width targets; chose the candidate "
            "with the best compromise score"
        )

    return {
        "target_mean_shell_width": float(target_mean_shell_width),
        "max_shell_width_target": int(max_shell_width_target),
        "candidates": candidates,
        "recommended": dict(recommended),
        "selection_reason": reason,
    }


def required_uv_cutoff_scale(regulator: str, target_alpha_t0_at_kmax: float) -> float:
    a = float(target_alpha_t0_at_kmax)
    if not (0.0 < a < 1.0):
        raise ValueError(f"target_alpha_t0_at_kmax must be in (0, 1), got {a}")

    ratio = a / (1.0 - a)

    if regulator == "simple":
        return math.sqrt(ratio)
    if regulator == "smooth":
        return ratio ** 0.25

    raise ValueError(f"Unknown regulator: {regulator}")


def alpha_at_kmax_given_uv(regulator: str, uv_cutoff_scale: float) -> float:
    if regulator == "simple":
        x = 1.0 / (uv_cutoff_scale ** 2)
        return 1.0 / (1.0 + x)
    if regulator == "smooth":
        x = 1.0 / (uv_cutoff_scale ** 2)
        return 1.0 / (1.0 + x ** 2)
    raise ValueError(f"Unknown regulator: {regulator}")


def round_up(value: float, step: float) -> float:
    if step <= 0.0:
        raise ValueError(f"step must be > 0, got {step}")
    return math.ceil(value / step) * step


def calibrate_uv_cutoff_scale(
    regulator: str,
    target_alpha_t0_at_kmax: float,
    uv_cutoff_scale_min: float,
    uv_round_step: float,
) -> dict:
    raw_uv = required_uv_cutoff_scale(regulator, target_alpha_t0_at_kmax)
    recommended_uv = max(float(uv_cutoff_scale_min), float(raw_uv))
    recommended_uv = round_up(recommended_uv, float(uv_round_step))

    achieved_alpha = alpha_at_kmax_given_uv(regulator, recommended_uv)

    return {
        "regulator": str(regulator),
        "target_alpha_t0_at_kmax": float(target_alpha_t0_at_kmax),
        "raw_min_uv_cutoff_scale": float(raw_uv),
        "recommended_uv_cutoff_scale": float(recommended_uv),
        "achieved_alpha_t0_at_kmax": float(achieved_alpha),
        "uv_round_step": float(uv_round_step),
        "uv_cutoff_scale_min": float(uv_cutoff_scale_min),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    raw_cfg = load_json(args.config)
    ensure_parent_dir(args.out_json)

    ds, dataset_key = instantiate_dataset(raw_cfg, args.num_samples)
    x = sample_dataset(ds, args.num_samples)

    B, C, L = x.shape
    if not (0 <= args.channel < C):
        raise ValueError(f"--channel must be in [0, {C - 1}], got {args.channel}")

    x_ch = x[:, args.channel:args.channel + 1, :]
    k_grid = make_k_grid_1d(L).float().reshape(-1)
    k_sq = make_k_sq_1d(L).float().reshape(-1)
    power = average_dct_power(x_ch).reshape(-1)

    fit = fit_fixed_point_spectrum(
        power=power,
        k_sq=k_sq,
        fit_min_mode=args.fit_min_mode,
        fit_max_mode=args.fit_max_mode,
        m_grid_min=args.m_grid_min,
        m_grid_max=args.m_grid_max,
        m_grid_size=args.m_grid_size,
    )

    k_cutoff_calibration = calibrate_k_cutoff(
        x=x_ch,
        power=power,
        k_grid=k_grid,
        energy_fracs=args.candidate_energy_fracs,
        recon_error_threshold=args.recon_error_threshold,
    )

    regulator = args.regulator
    if regulator is None:
        regulator = str(raw_cfg.get("regulator", "smooth"))

    uv_calibration = calibrate_uv_cutoff_scale(
        regulator=regulator,
        target_alpha_t0_at_kmax=args.target_alpha_t0_at_kmax,
        uv_cutoff_scale_min=args.uv_cutoff_scale_min,
        uv_round_step=args.uv_round_step,
    )

    T_calibration = calibrate_T(
        k_grid=k_grid,
        k_cutoff=k_cutoff_calibration["recommended"]["k_cutoff"],
        T_candidates=args.t_candidates,
        uv_cutoff_scale=uv_calibration["recommended_uv_cutoff_scale"],
        target_mean_shell_width=args.target_mean_shell_width,
        max_shell_width_target=args.max_shell_width_target,
    )

    recommended_params = {
        "fixed_point_m": float(fit["fixed_point_m"]),
        "fixed_point_v": float(fit["fixed_point_v"]),
        "k_cutoff": float(k_cutoff_calibration["recommended"]["k_cutoff"]),
        "T": int(T_calibration["recommended"]["T"]),
        "uv_cutoff_scale": float(uv_calibration["recommended_uv_cutoff_scale"]),
        "regulator": str(regulator),
    }

    result = {
        "source_config": {
            "config_path": os.path.abspath(args.config),
            "dataset": dataset_key,
            "normalize": raw_cfg.get("normalize", None),
            "num_samples_used": int(B),
            "channel_used": int(args.channel),
            "signal_length": int(L),
        },
        "fixed_point_fit": {
            "fixed_point_m": float(fit["fixed_point_m"]),
            "fixed_point_v": float(fit["fixed_point_v"]),
            "fit_rel_l2_linear": float(fit["fit_rel_l2_linear"]),
            "fit_r2_linear": float(fit["fit_r2_linear"]),
            "fit_rmse_log": float(fit["fit_rmse_log"]),
            "fit_min_mode": int(fit["fit_min_mode"]),
            "fit_max_mode_exclusive": int(fit["fit_max_mode_exclusive"]),
        },
        "k_cutoff_calibration": k_cutoff_calibration,
        "uv_cutoff_scale_calibration": uv_calibration,
        "T_calibration": T_calibration,
        "recommended_rgdm_params": recommended_params,
        "config_patch": recommended_params,
        "current_config_reference": {
            "T": raw_cfg.get("T", None),
            "k_cutoff": raw_cfg.get("k_cutoff", None),
            "uv_cutoff_scale": raw_cfg.get("uv_cutoff_scale", None),
            "fixed_point_m": raw_cfg.get("fixed_point_m", None),
            "fixed_point_v": raw_cfg.get("fixed_point_v", None),
            "regulator": raw_cfg.get("regulator", None),
        },
    }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(to_python(result), f, indent=2)

    print("=== Calibration summary ===")
    print(f"dataset                : {dataset_key}")
    print(f"normalize              : {raw_cfg.get('normalize', None)}")
    print(f"num_samples_used       : {B}")
    print(f"fixed_point_m          : {fit['fixed_point_m']:.8f}")
    print(f"fixed_point_v          : {fit['fixed_point_v']:.8f}")
    print(f"k_cutoff               : {k_cutoff_calibration['recommended']['k_cutoff']:.8f}")
    print(f"T                      : {T_calibration['recommended']['T']}")
    print(f"uv_cutoff_scale        : {uv_calibration['recommended_uv_cutoff_scale']:.8f}")
    print(f"regulator              : {regulator}")
    print(f"saved JSON             : {os.path.abspath(args.out_json)}")


if __name__ == "__main__":
    main()