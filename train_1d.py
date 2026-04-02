'''
Training script for 1D DDPM / RGDM models.

This script loads a JSON config, builds the dataset and UNet, trains the model,
saves checkpoints and preview samples, and supports both RGDM backends:
    - current  : rgdm_diffusion_1d.py
    - old      : rgdm_diffusion_1d_OLD.py

Typical use:
    python train_1d.py --config configs/your_config.json

To choose the RGDM backend explicitly:
    python train_1d.py --config configs/your_config.json --rgdm_impl current
    python train_1d.py --config configs/your_config.json --rgdm_impl old

Preview sampling can use raw or EMA weights:
    python train_1d.py --config configs/your_config.json --preview_weights ema
'''

import os
import json
import copy
import math
import inspect
import argparse
import warnings
import importlib
from typing import Iterator

import torch
from torch.utils.data import DataLoader

try:
    from ml_collections import ConfigDict
except ImportError as exc:
    raise ImportError(
        "train_1d.py requires ml_collections. Install it with:\n"
        "pip install ml-collections"
    ) from exc

from timeseries_dataset import get_timeseries_dataset
from model_1d import UNet1D
from ddpm_diffusion_1d import DDPMDiffusionTrainer1D, DDPMDiffusionSampler1D


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a 1D diffusion model on synthetic time series."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a JSON config file.",
    )
    parser.add_argument(
        "--preview_weights",
        type=str,
        default="ema",
        choices=["ema", "raw"],
        help=(
            "Which weights to use for preview sampling during training. "
            "'raw' is often more informative for short sanity checks."
        ),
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


def ema(source: torch.nn.Module, target: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        source_state = source.state_dict()
        target_state = target.state_dict()
        for key in source_state.keys():
            target_state[key].data.mul_(decay).add_(
                source_state[key].data, alpha=1.0 - decay
            )


def infinite_loader(dataloader: DataLoader) -> Iterator[torch.Tensor]:
    while True:
        for batch in dataloader:
            yield batch


def make_warmup_cosine_lambda(
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
):
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)

        if total_steps <= warmup_steps:
            return 1.0

        progress = (step - warmup_steps) / float(total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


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


def _cfg_to_dataset_kwargs(cfg: ConfigDict) -> dict:
    """
    Build a broad dataset kwargs dictionary.

    The current dataset factory is expected to filter kwargs against the selected
    dataset class signature internally, so it is safe to pass both sine-specific
    and RG-specific fields here.
    """
    return {
        "n_samples": cfg.n_samples,
        "length": cfg.signal_length,
        "signal_length": cfg.signal_length,
        "channels": cfg.channels,
        "normalize": cfg.get("normalize", "per_sample"),
        "return_metadata": False,
        "seed": cfg.get("seed", 0),

        # shared / newer dataset options
        "global_std_calibration_samples": cfg.get("global_std_calibration_samples", 256),

        # synthetic_sines options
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

        # synthetic_rg_field / synthetic_rg_hierarchical options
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


def build_dataset_and_loader(cfg: ConfigDict) -> tuple[torch.utils.data.Dataset, DataLoader]:
    dataset = get_timeseries_dataset(
        cfg.dataset,
        **_cfg_to_dataset_kwargs(cfg),
    )

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, dataloader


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


def build_ddpm_objects(
    cfg: ConfigDict,
    model: torch.nn.Module,
    sampler_model: torch.nn.Module,
):
    trainer = DDPMDiffusionTrainer1D(
        model=model,
        beta_1=cfg.beta_1,
        beta_T=cfg.beta_T,
        T=cfg.T,
    )

    sampler = DDPMDiffusionSampler1D(
        model=sampler_model,
        beta_1=cfg.beta_1,
        beta_T=cfg.beta_T,
        T=cfg.T,
        signal_length=cfg.signal_length,
        channels=cfg.channels,
        clip_denoised=cfg.get("clip_denoised", True),
    )
    return trainer, sampler


def resolve_rgdm_impl(cfg: ConfigDict, cli_rgdm_impl: str | None) -> str:
    if cli_rgdm_impl is not None:
        return cli_rgdm_impl
    return str(cfg.get("rgdm_impl", "current")).lower()


def load_rgdm_backend(rgdm_impl: str):
    if rgdm_impl == "current":
        module_name = "rgdm_diffusion_1d"
    elif rgdm_impl == "old":
        module_name = "rgdm_diffusion_1d_OLD"
    else:
        raise ValueError(f"Unknown rgdm_impl: {rgdm_impl}")

    module = importlib.import_module(module_name)
    return module.RGDiffusionTrainer1D, module.RGDiffusionSampler1D, module_name


def _filtered_kwargs(cls, kwargs: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _maybe_add_cfg_key(kwargs: dict, cfg: ConfigDict, key: str) -> None:
    if key in cfg:
        kwargs[key] = cfg[key]


def build_rgdm_objects(
    cfg: ConfigDict,
    model: torch.nn.Module,
    sampler_model: torch.nn.Module,
    trainer_cls,
    sampler_cls,
):
    trainer_kwargs = {
        "model": model,
        "T": cfg.T,
        "signal_length": cfg.signal_length,
        "beta_1": cfg.beta_1,
        "beta_T": cfg.beta_T,
        "m0": cfg.m0,
        "mL": cfg.mL,
        "k_cutoff": cfg.k_cutoff,
        "channels": cfg.channels,
        "regulator": cfg.get("regulator", "simple"),
    }
    sampler_kwargs = {
        "model": sampler_model,
        "T": cfg.T,
        "signal_length": cfg.signal_length,
        "beta_1": cfg.beta_1,
        "beta_T": cfg.beta_T,
        "m0": cfg.m0,
        "mL": cfg.mL,
        "k_cutoff": cfg.k_cutoff,
        "channels": cfg.channels,
        "regulator": cfg.get("regulator", "simple"),
        "clip_denoised": cfg.get("clip_denoised", True),
    }

    optional_rgdm_keys = [
        "visible_loss_weight",
        "fullband_loss_weight",
        "mask_floor",
        "mask_power",
        "sampling_mask_floor",
        "sampling_mask_power",
        "loss_mask_floor",
        "loss_mask_power",
        "reverse_noise_scale",
        "reverse_rg_strength",
        "reverse_mean_mode",
        "reverse_noise_rg_strength",
        "shell_noise_scale",
        "uv_cutoff_scale",
        "fixed_point_v",
        "fixed_point_m",
        "prediction_target",
        "clip_x0_target",
        "x0_loss_use_fixed_point_whitening",
        "x0_signal_loss_weight",
        "x0_visible_loss_weight",
        "clip_x0_est_for_loss",
        "spectral_loss_weight",
        "spectral_weight_gamma",
        "spectral_weight_power",
        "timestep_biased_fraction",
        "timestep_bias_power",
        "cutoff_schedule_flatten_power",
    ]
    for key in optional_rgdm_keys:
        _maybe_add_cfg_key(trainer_kwargs, cfg, key)
        _maybe_add_cfg_key(sampler_kwargs, cfg, key)

    trainer = trainer_cls(**_filtered_kwargs(trainer_cls, trainer_kwargs))
    sampler = sampler_cls(**_filtered_kwargs(sampler_cls, sampler_kwargs))
    return trainer, sampler


def maybe_extract_tensor(batch) -> torch.Tensor:
    if isinstance(batch, torch.Tensor):
        return batch
    if isinstance(batch, (list, tuple)) and len(batch) > 0:
        if isinstance(batch[0], torch.Tensor):
            return batch[0]
    raise TypeError(
        "Dataloader batch must be a Tensor or a tuple/list whose first element is a Tensor."
    )


def build_train_and_preview_objects(
    cfg: ConfigDict,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    preview_weights: str,
    rgdm_impl: str,
):
    method = cfg.method.lower()
    sampler_model = ema_model if preview_weights == "ema" else model

    if method == "ddpm":
        trainer, sampler = build_ddpm_objects(cfg, model, sampler_model)
        rgdm_module_name = None
    elif method == "rgdm":
        trainer_cls, sampler_cls, rgdm_module_name = load_rgdm_backend(rgdm_impl)
        trainer, sampler = build_rgdm_objects(
            cfg=cfg,
            model=model,
            sampler_model=sampler_model,
            trainer_cls=trainer_cls,
            sampler_cls=sampler_cls,
        )
    else:
        raise NotImplementedError(
            f"train_1d.py supports only method='ddpm' or method='rgdm'. Got: {cfg.method}"
        )

    return trainer, sampler, rgdm_module_name


def main() -> None:
    args = parse_args()
    cfg, raw_cfg = load_config(args.config)

    if cfg.method.lower() not in {"ddpm", "rgdm"}:
        raise NotImplementedError(
            f"train_1d.py supports only method='ddpm' or method='rgdm'. Got: {cfg.method}"
        )

    rgdm_impl = resolve_rgdm_impl(cfg, args.rgdm_impl)

    if "seed" in cfg:
        set_seed(int(cfg.seed))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ensure_dir(cfg.logdir)
    ensure_dir(os.path.join(cfg.logdir, "ckpt"))
    ensure_dir(os.path.join(cfg.logdir, "preview"))

    saved_config = dict(raw_cfg)
    saved_config["preview_weights"] = args.preview_weights
    if cfg.method.lower() == "rgdm":
        saved_config["rgdm_impl"] = rgdm_impl
    with open(os.path.join(cfg.logdir, "saved_config.json"), "w", encoding="utf-8") as f:
        json.dump(saved_config, f, indent=2)

    _, dataloader = build_dataset_and_loader(cfg)
    data_iter = infinite_loader(dataloader)

    model = build_model(cfg).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()

    trainer, sampler, rgdm_module_name = build_train_and_preview_objects(
        cfg=cfg,
        model=model,
        ema_model=ema_model,
        preview_weights=args.preview_weights,
        rgdm_impl=rgdm_impl,
    )
    trainer = trainer.to(device)
    sampler = sampler.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=make_warmup_cosine_lambda(
            total_steps=cfg.total_steps,
            warmup_steps=cfg.get("warmup", 0),
            min_lr_ratio=cfg.get("min_lr_ratio", 0.1),
        ),
    )

    model_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device}")
    print(f"Method: {cfg.method.lower()}")
    print(f"Dataset: {cfg.dataset}")
    print(f"Preview weights: {args.preview_weights}")
    print(f"Model parameters: {model_params:,}")
    if cfg.method.lower() == "rgdm":
        print(f"RGDM backend: {rgdm_impl}")
        print(f"RGDM module: {rgdm_module_name}")
        print(f"Regulator: {cfg.get('regulator', 'simple')}")
        if "k_cutoff" in cfg:
            print(f"k_cutoff: {cfg.k_cutoff}")

    first_batch = maybe_extract_tensor(next(iter(dataloader)))
    real_preview = first_batch[: min(cfg.sample_size, first_batch.shape[0])]
    save_signal_preview(
        real_preview,
        os.path.join(cfg.logdir, "preview", "real_batch.png"),
        max_plots=min(cfg.sample_size, real_preview.shape[0]),
        title="Real training samples",
    )

    model.train()

    for step in range(cfg.total_steps):
        batch = maybe_extract_tensor(next(data_iter)).to(device)

        optimizer.zero_grad(set_to_none=True)

        loss_tensor = trainer(batch)
        loss = loss_tensor.mean()

        if not torch.isfinite(loss):
            raise RuntimeError(f"Encountered non-finite loss at step {step}: {loss.item()}")

        loss.backward()

        if cfg.get("grad_clip", None) is not None and cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        optimizer.step()
        scheduler.step()
        ema(model, ema_model, cfg.ema_decay)

        if step % cfg.log_step == 0 or step == cfg.total_steps - 1:
            current_lr = optimizer.param_groups[0]["lr"]
            print(f"[{step:07d}] loss={loss.item():.6f} lr={current_lr:.8f}")

        if cfg.sample_step > 0 and (step % cfg.sample_step == 0 or step == cfg.total_steps - 1):
            model_was_training = model.training
            ema_was_training = ema_model.training

            model.eval()
            ema_model.eval()

            sampler.model = ema_model if args.preview_weights == "ema" else model

            with torch.no_grad():
                generated = sampler(batch_size=cfg.sample_size, device=device)

            save_signal_preview(
                generated,
                os.path.join(cfg.logdir, "preview", f"{step:07d}.png"),
                max_plots=cfg.sample_size,
                title=f"{cfg.method.upper()} generated samples @ step {step} ({args.preview_weights} weights)",
            )
            torch.save(
                generated.cpu(),
                os.path.join(cfg.logdir, "preview", f"{step:07d}_samples.pt"),
            )

            if model_was_training:
                model.train()
            if ema_was_training:
                ema_model.train()

        if cfg.save_step > 0 and (step % cfg.save_step == 0 or step == cfg.total_steps - 1):
            ckpt = {
                "step": step,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "config": raw_cfg,
            }
            ckpt_path = os.path.join(cfg.logdir, "ckpt", f"{step:07d}.pt")
            torch.save(ckpt, ckpt_path)

    print("Training completed.")


if __name__ == "__main__":
    warnings.simplefilter("ignore", FutureWarning)
    main()