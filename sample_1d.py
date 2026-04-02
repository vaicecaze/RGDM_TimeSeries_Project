'''
Sampling utility for trained 1D diffusion models.

This script loads a trained DDPM or RGDM checkpoint, rebuilds the corresponding
UNet and sampler from the JSON config, and generates new 1D samples. It can
also save the full reverse trajectory when --return_all_steps is used.

Typical use:
    python sample_1d.py --config configs/your_config.json --ckpt path/to/ckpt.pt \
        --outdir sample_out --weights ema

To also save trajectory.pt for reverse-process analysis:
    python sample_1d.py --config configs/your_config.json --ckpt path/to/ckpt.pt \
        --outdir sample_out --weights ema --return_all_steps

To choose the RGDM backend explicitly:
    python sample_1d.py --config configs/your_config.json --ckpt path/to/ckpt.pt \
        --outdir sample_out --weights ema --rgdm_impl current

    python sample_1d.py --config configs/your_config.json --ckpt path/to/ckpt.pt \
        --outdir sample_out --weights ema --rgdm_impl old
'''

import os
import json
import argparse
import warnings
import inspect
import importlib

import torch

try:
    from ml_collections import ConfigDict
except ImportError as exc:
    raise ImportError(
        "sample_1d.py requires ml_collections. Install it with:\n"
        "pip install ml-collections"
    ) from exc

from model_1d import UNet1D
from ddpm_diffusion_1d import DDPMDiffusionSampler1D


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample 1D signals from a trained DDPM or RGDM model."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the JSON config used for training.",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to the checkpoint file (.pt).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="sample_1d",
        help="Directory where samples and figures will be saved.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Optional override for the number of generated samples.",
    )
    parser.add_argument(
        "--return_all_steps",
        action="store_true",
        help="If set, also saves the full reverse trajectory.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="ema",
        choices=["ema", "raw"],
        help="Which checkpoint weights to use: ema or raw model.",
    )
    parser.add_argument(
        "--rgdm_impl",
        type=str,
        default=None,
        choices=["current", "old"],
        help=(
            "Which RGDM backend to use when method='rgdm'. "
            "If omitted, uses cfg.rgdm_impl if present, otherwise 'current'."
        ),
    )
    return parser.parse_args()


def load_config(config_path: str) -> tuple[ConfigDict, dict]:
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = json.load(f)
    return ConfigDict(raw_config), raw_config


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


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


@torch.no_grad()
def save_signal_preview(
    samples: torch.Tensor,
    save_path: str,
    max_plots: int = 16,
    title: str | None = None,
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
def save_trajectory_preview(
    trajectory: list[torch.Tensor],
    save_path: str,
    sample_index: int = 0,
    num_snapshots: int = 8,
    title: str | None = None,
) -> None:
    import matplotlib.pyplot as plt

    if len(trajectory) == 0:
        raise ValueError("Trajectory is empty.")
    if sample_index < 0 or sample_index >= trajectory[0].shape[0]:
        raise ValueError(
            f"sample_index must be in [0, {trajectory[0].shape[0] - 1}], got {sample_index}"
        )
    if num_snapshots <= 0:
        raise ValueError(f"num_snapshots must be > 0, got {num_snapshots}")

    total = len(trajectory)
    chosen_ids = torch.linspace(0, total - 1, steps=min(num_snapshots, total)).long().tolist()

    fig, axes = plt.subplots(
        len(chosen_ids),
        1,
        figsize=(9, 1.6 * len(chosen_ids)),
        squeeze=False,
    )

    for row, idx in enumerate(chosen_ids):
        x = trajectory[idx][sample_index, 0].detach().cpu().numpy()
        axes[row, 0].plot(x)
        axes[row, 0].set_xlim(0, len(x) - 1)
        axes[row, 0].grid(True, alpha=0.25)
        axes[row, 0].set_ylabel(f"s{idx}", rotation=0, labelpad=14)

    if title is not None:
        fig.suptitle(title)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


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


def _warn_ignored_rgdm_kwargs(candidate_kwargs: dict, used_kwargs: dict) -> None:
    ignored = sorted(k for k in candidate_kwargs.keys() if k not in used_kwargs)
    if ignored:
        warnings.warn(
            "The selected RGDiffusionSampler1D backend does not accept the following "
            f"RGDM config-driven arguments, so sample_1d.py is ignoring them: {ignored}",
            stacklevel=2,
        )


def build_sampler(
    cfg: ConfigDict,
    model: torch.nn.Module,
    rgdm_impl: str,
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
        RGDiffusionSampler1D, module_name = load_rgdm_sampler_class(rgdm_impl)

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
        _warn_ignored_rgdm_kwargs(candidate_kwargs, used_kwargs)
        sampler = RGDiffusionSampler1D(**used_kwargs)
        return sampler, module_name

    raise NotImplementedError(
        f"sample_1d.py supports only method='ddpm' or method='rgdm'. Got: {cfg.method}"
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


def _print_rgdm_config_summary(cfg: ConfigDict) -> None:
    interesting_keys = [
        "regulator",
        "k_cutoff",
        "uv_cutoff_scale",
        "fixed_point_m",
        "fixed_point_v",
        "prediction_target",
        "reverse_noise_scale",
        "shell_noise_scale",
        "mask_floor",
        "mask_power",
        "sampling_mask_floor",
        "sampling_mask_power",
        "loss_mask_floor",
        "loss_mask_power",
        "reverse_rg_strength",
        "reverse_mean_mode",
        "reverse_noise_rg_strength",
        "rgdm_impl",
    ]
    for key in interesting_keys:
        if key in cfg:
            print(f"{key}: {cfg.get(key)}")


def main() -> None:
    args = parse_args()
    cfg, raw_cfg = load_config(args.config)

    if cfg.method.lower() not in {"ddpm", "rgdm"}:
        raise NotImplementedError(
            f"sample_1d.py supports only method='ddpm' or method='rgdm'. Got: {cfg.method}"
        )

    rgdm_impl = resolve_rgdm_impl(cfg, args.rgdm_impl)

    ensure_dir(args.outdir)

    used_config = dict(raw_cfg)
    used_config["weights"] = args.weights
    if cfg.method.lower() == "rgdm":
        used_config["rgdm_impl"] = rgdm_impl
    with open(os.path.join(args.outdir, "used_config.json"), "w", encoding="utf-8") as f:
        json.dump(used_config, f, indent=2)

    set_seed(int(cfg.get("seed", 0)))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_samples = args.num_samples if args.num_samples is not None else int(cfg.sample_size)

    if num_samples <= 0:
        raise ValueError(f"num_samples must be > 0, got {num_samples}")

    print(f"Device: {device}")
    print(f"Method: {cfg.method.lower()}")
    print(f"Loading checkpoint: {args.ckpt}")
    print(f"Using weights: {args.weights}")

    if cfg.method.lower() == "rgdm":
        print(f"RGDM backend: {rgdm_impl}")
        _print_rgdm_config_summary(cfg)

    model = build_model(cfg).to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    state_dict, state_name = select_state_dict(ckpt, args.weights)
    print(f"Using {state_name} weights from checkpoint.")

    model.load_state_dict(state_dict)
    model.eval()

    sampler, rgdm_module_name = build_sampler(cfg, model, rgdm_impl=rgdm_impl)
    sampler = sampler.to(device)

    if rgdm_module_name is not None:
        print(f"Loaded RGDM module: {rgdm_module_name}")

    if args.return_all_steps:
        trajectory = sampler(
            batch_size=num_samples,
            device=device,
            return_all_steps=True,
        )
        samples = trajectory[-1]

        torch.save(samples.cpu(), os.path.join(args.outdir, "samples.pt"))
        torch.save([x.cpu() for x in trajectory], os.path.join(args.outdir, "trajectory.pt"))

        save_signal_preview(
            samples,
            os.path.join(args.outdir, "samples.png"),
            max_plots=min(num_samples, 16),
            title=f"{cfg.method.upper()} generated samples ({args.weights} weights)",
        )
        save_trajectory_preview(
            trajectory,
            os.path.join(args.outdir, "trajectory.png"),
            sample_index=0,
            num_snapshots=8,
            title=f"{cfg.method.upper()} reverse trajectory (sample 0, {args.weights} weights)",
        )
    else:
        samples = sampler(
            batch_size=num_samples,
            device=device,
            return_all_steps=False,
        )

        torch.save(samples.cpu(), os.path.join(args.outdir, "samples.pt"))
        save_signal_preview(
            samples,
            os.path.join(args.outdir, "samples.png"),
            max_plots=min(num_samples, 16),
            title=f"{cfg.method.upper()} generated samples ({args.weights} weights)",
        )

    print(f"Saved outputs to: {args.outdir}")
    print(f"Generated sample shape: {tuple(samples.shape)}")


if __name__ == "__main__":
    warnings.simplefilter("ignore", FutureWarning)
    main()