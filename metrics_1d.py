'''
Utility functions for evaluating 1D real and generated signals.

This file provides reusable metrics for:
- average DCT magnitude and power spectra
- normalized spectra and cumulative spectral energy
- spectral distances between real and generated data
- autocorrelation curves and autocorrelation distances
- simple signal summary statistics
- diversity metrics such as pairwise L2 distance
- nearest-neighbor distance from generated samples to real samples
- extra helpers such as spectral centroid, dominant mode, roughness, and energy below a cutoff mode

Typical use:
- import the functions inside evaluation scripts:
    from metrics_1d import average_dct_power, spectral_distance, average_autocorrelation
- compare real and generated batches of shape (B, C, L):
    real_power = average_dct_power(x_real)
    gen_power = average_dct_power(x_gen)
    dist = spectral_distance(real_power, gen_power, metric="l2")
- compute additional diagnostics:
    acf_dist = autocorrelation_distance(x_real, x_gen, max_lag=32)
    stats = summary_stats(x_gen)
    div = pairwise_l2_diversity(x_gen)

Important:
- input signal tensors must have shape (batch, channels, length)
- this file is a metrics/helper module, not a standalone training or sampling script
- it can still be run directly to execute built-in smoke tests
'''

from typing import Optional

import torch

from spectral_utils import dct_1d_batch


def _check_signal_tensor(x: torch.Tensor, name: str = "x") -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x)}")
    if x.dim() != 3:
        raise ValueError(f"{name} must have shape (B, C, L), got {tuple(x.shape)}")
    if x.shape[0] <= 0 or x.shape[1] <= 0 or x.shape[2] <= 1:
        raise ValueError(f"{name} must have valid shape (B, C, L), got {tuple(x.shape)}")


def average_dct_magnitude(x: torch.Tensor) -> torch.Tensor:
    """
    Compute average absolute DCT spectrum over batch and channels.

    Args:
        x: Tensor of shape (B, C, L)

    Returns:
        Tensor of shape (L,)
    """
    _check_signal_tensor(x, "x")
    x_hat = dct_1d_batch(x)
    return x_hat.abs().mean(dim=(0, 1))


def average_dct_power(x: torch.Tensor) -> torch.Tensor:
    """
    Compute average DCT power spectrum over batch and channels.

    Args:
        x: Tensor of shape (B, C, L)

    Returns:
        Tensor of shape (L,)
    """
    _check_signal_tensor(x, "x")
    x_hat = dct_1d_batch(x)
    return x_hat.pow(2).mean(dim=(0, 1))


def normalize_spectrum(s: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Normalize a nonnegative 1D spectrum so it sums to 1.

    Args:
        s: Tensor of shape (L,)
        eps: numerical floor

    Returns:
        Tensor of shape (L,)
    """
    if not isinstance(s, torch.Tensor):
        raise TypeError(f"s must be a torch.Tensor, got {type(s)}")
    if s.dim() != 1:
        raise ValueError(f"s must have shape (L,), got {tuple(s.shape)}")

    s = s.clamp(min=0.0)
    return s / s.sum().clamp(min=eps)


def cumulative_energy_from_power(power: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute cumulative normalized energy from a power spectrum.

    Args:
        power: Tensor of shape (L,)

    Returns:
        Tensor of shape (L,), monotone in [0, 1]
    """
    if not isinstance(power, torch.Tensor):
        raise TypeError(f"power must be a torch.Tensor, got {type(power)}")
    if power.dim() != 1:
        raise ValueError(f"power must have shape (L,), got {tuple(power.shape)}")

    power = power.clamp(min=0.0)
    total = power.sum().clamp(min=eps)
    return torch.cumsum(power, dim=0) / total


def spectral_distance(
    real_power: torch.Tensor,
    gen_power: torch.Tensor,
    metric: str = "l1",
    max_bins: Optional[int] = None,
    normalize: bool = True,
) -> float:
    """
    Compare two 1D power spectra.

    Args:
        real_power: Tensor of shape (L,)
        gen_power: Tensor of shape (L,)
        metric: 'l1' or 'l2'
        max_bins: optional truncation of the frequency axis
        normalize: if True, compare normalized spectra

    Returns:
        Python float
    """
    if not isinstance(real_power, torch.Tensor) or not isinstance(gen_power, torch.Tensor):
        raise TypeError("real_power and gen_power must be torch.Tensors")
    if real_power.dim() != 1 or gen_power.dim() != 1:
        raise ValueError("real_power and gen_power must have shape (L,)")
    if real_power.shape[0] != gen_power.shape[0]:
        raise ValueError(
            f"real_power and gen_power must have same length, got "
            f"{real_power.shape[0]} and {gen_power.shape[0]}"
        )

    if max_bins is not None:
        max_bins = min(max_bins, real_power.shape[0])
        real_power = real_power[:max_bins]
        gen_power = gen_power[:max_bins]

    if normalize:
        real_power = normalize_spectrum(real_power)
        gen_power = normalize_spectrum(gen_power)

    if metric == "l1":
        return float(torch.abs(real_power - gen_power).sum().item())
    if metric == "l2":
        return float(torch.sqrt(torch.sum((real_power - gen_power) ** 2)).item())

    raise ValueError(f"Unknown metric: {metric}")


def _center_signals(x: torch.Tensor) -> torch.Tensor:
    """
    Center each sample/channel independently along time.
    """
    return x - x.mean(dim=-1, keepdim=True)


def autocorrelation_1d_batch(
    x: torch.Tensor,
    max_lag: int = 32,
    normalize: bool = True,
    center: bool = True,
) -> torch.Tensor:
    """
    Compute per-sample per-channel autocorrelation up to max_lag.

    Args:
        x: Tensor of shape (B, C, L)
        max_lag: largest lag to compute
        normalize: if True, divide by lag-0 variance
        center: if True, remove sample/channel mean before computation

    Returns:
        Tensor of shape (B, C, max_lag + 1)
    """
    _check_signal_tensor(x, "x")

    B, C, L = x.shape
    if max_lag < 0:
        raise ValueError(f"max_lag must be >= 0, got {max_lag}")
    max_lag = min(max_lag, L - 1)

    if center:
        x = _center_signals(x)

    acfs = []
    for lag in range(max_lag + 1):
        a = x[..., : L - lag]
        b = x[..., lag:]
        acf_lag = (a * b).mean(dim=-1)  # (B, C)
        acfs.append(acf_lag)

    acf = torch.stack(acfs, dim=-1)  # (B, C, max_lag+1)

    if normalize:
        denom = acf[..., :1].clamp(min=1e-12)
        acf = acf / denom

    return acf


def average_autocorrelation(
    x: torch.Tensor,
    max_lag: int = 32,
    normalize: bool = True,
    center: bool = True,
) -> torch.Tensor:
    """
    Average autocorrelation across batch and channels.

    Args:
        x: Tensor of shape (B, C, L)

    Returns:
        Tensor of shape (max_lag + 1,)
    """
    acf = autocorrelation_1d_batch(
        x=x,
        max_lag=max_lag,
        normalize=normalize,
        center=center,
    )
    return acf.mean(dim=(0, 1))


def autocorrelation_distance(
    x_real: torch.Tensor,
    x_gen: torch.Tensor,
    max_lag: int = 32,
    metric: str = "l1",
    normalize: bool = True,
    center: bool = True,
) -> float:
    """
    Compare average autocorrelation curves of real and generated samples.

    Returns:
        Python float
    """
    _check_signal_tensor(x_real, "x_real")
    _check_signal_tensor(x_gen, "x_gen")
    if x_real.shape[1] != x_gen.shape[1] or x_real.shape[2] != x_gen.shape[2]:
        raise ValueError(
            f"x_real and x_gen must have matching channel/length dimensions, got "
            f"{tuple(x_real.shape)} and {tuple(x_gen.shape)}"
        )

    acf_real = average_autocorrelation(
        x_real, max_lag=max_lag, normalize=normalize, center=center
    )
    acf_gen = average_autocorrelation(
        x_gen, max_lag=max_lag, normalize=normalize, center=center
    )

    if metric == "l1":
        return float(torch.abs(acf_real - acf_gen).sum().item())
    if metric == "l2":
        return float(torch.sqrt(torch.sum((acf_real - acf_gen) ** 2)).item())

    raise ValueError(f"Unknown metric: {metric}")


def summary_stats(x: torch.Tensor) -> dict:
    """
    Compute simple signal-level summary statistics.

    For each sample/channel:
    - time mean
    - time std
    - RMS
    - total variation

    Then aggregate over batch and channels.

    Returns:
        dict of Python floats
    """
    _check_signal_tensor(x, "x")

    sample_means = x.mean(dim=-1)  # (B, C)
    sample_stds = x.std(dim=-1, unbiased=False)  # (B, C)
    sample_rms = torch.sqrt((x.pow(2)).mean(dim=-1).clamp(min=1e-12))  # (B, C)
    sample_tv = torch.abs(x[..., 1:] - x[..., :-1]).mean(dim=-1)  # (B, C)

    return {
        "mean_mean": float(sample_means.mean().item()),
        "std_mean": float(sample_means.std(unbiased=False).item()),
        "mean_std": float(sample_stds.mean().item()),
        "std_std": float(sample_stds.std(unbiased=False).item()),
        "mean_rms": float(sample_rms.mean().item()),
        "std_rms": float(sample_rms.std(unbiased=False).item()),
        "mean_total_variation": float(sample_tv.mean().item()),
        "std_total_variation": float(sample_tv.std(unbiased=False).item()),
    }


def pairwise_l2_diversity(
    x: torch.Tensor,
    num_pairs: int = 256,
    seed: int = 0,
) -> float:
    """
    Estimate diversity via average pairwise L2 distance between generated samples.

    Args:
        x: Tensor of shape (B, C, L)
        num_pairs: number of random pairs to sample
        seed: random seed for reproducibility

    Returns:
        Python float
    """
    _check_signal_tensor(x, "x")

    B = x.shape[0]
    if B < 2:
        return 0.0
    if num_pairs <= 0:
        raise ValueError(f"num_pairs must be > 0, got {num_pairs}")

    flat = x.reshape(B, -1)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    dists = []
    for _ in range(num_pairs):
        i = int(torch.randint(0, B, (1,), generator=gen).item())
        j = int(torch.randint(0, B - 1, (1,), generator=gen).item())
        if j >= i:
            j += 1
        dist = torch.norm(flat[i] - flat[j], p=2)
        dists.append(dist)

    return float(torch.stack(dists).mean().item())


def nearest_neighbor_distance(
    x_gen: torch.Tensor,
    x_real: torch.Tensor,
    metric: str = "l2",
    chunk_size: Optional[int] = None,
) -> dict:
    """
    For each generated sample, compute distance to its nearest real sample.

    Args:
        x_gen: Tensor of shape (B1, C, L)
        x_real: Tensor of shape (B2, C, L)
        metric: 'l2' or 'l1'
        chunk_size: optional chunking for memory efficiency

    Returns:
        dict with mean/min/max/std nearest-neighbor distance
    """
    _check_signal_tensor(x_gen, "x_gen")
    _check_signal_tensor(x_real, "x_real")

    if x_gen.shape[1] != x_real.shape[1] or x_gen.shape[2] != x_real.shape[2]:
        raise ValueError(
            f"x_gen and x_real must have matching channel/length dimensions, got "
            f"{tuple(x_gen.shape)} and {tuple(x_real.shape)}"
        )

    gen_flat = x_gen.reshape(x_gen.shape[0], -1)
    real_flat = x_real.reshape(x_real.shape[0], -1)

    if chunk_size is None or chunk_size <= 0:
        chunk_size = gen_flat.shape[0]

    nn_dists = []
    for start in range(0, gen_flat.shape[0], chunk_size):
        end = min(start + chunk_size, gen_flat.shape[0])
        chunk = gen_flat[start:end]  # (b, D)

        if metric == "l2":
            d = torch.cdist(chunk, real_flat, p=2)  # (b, B2)
        elif metric == "l1":
            d = torch.cdist(chunk, real_flat, p=1)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        nn = d.min(dim=1).values
        nn_dists.append(nn)

    nn_dists = torch.cat(nn_dists, dim=0)

    return {
        "mean": float(nn_dists.mean().item()),
        "std": float(nn_dists.std(unbiased=False).item()),
        "min": float(nn_dists.min().item()),
        "max": float(nn_dists.max().item()),
    }


def spectral_centroid_from_power(power: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Compute the spectral centroid from a 1D power spectrum.

    Args:
        power: Tensor of shape (L,)

    Returns:
        Python float
    """
    if not isinstance(power, torch.Tensor):
        raise TypeError(f"power must be a torch.Tensor, got {type(power)}")
    if power.dim() != 1:
        raise ValueError(f"power must have shape (L,), got {tuple(power.shape)}")

    idx = torch.arange(power.shape[0], dtype=power.dtype, device=power.device)
    denom = power.sum().clamp(min=eps)
    centroid = (idx * power).sum() / denom
    return float(centroid.item())


def dominant_mode_from_power(power: torch.Tensor) -> int:
    """
    Return the mode index with maximal power.
    """
    if not isinstance(power, torch.Tensor):
        raise TypeError(f"power must be a torch.Tensor, got {type(power)}")
    if power.dim() != 1:
        raise ValueError(f"power must have shape (L,), got {tuple(power.shape)}")
    return int(torch.argmax(power).item())


def roughness_total_variation(x: torch.Tensor) -> torch.Tensor:
    """
    Compute per-sample/channel total variation.

    Args:
        x: Tensor of shape (B, C, L)

    Returns:
        Tensor of shape (B, C)
    """
    _check_signal_tensor(x, "x")
    return torch.abs(x[..., 1:] - x[..., :-1]).mean(dim=-1)


def energy_below_mode(power: torch.Tensor, cutoff_mode: int, eps: float = 1e-12) -> float:
    """
    Fraction of spectral energy below or equal to a given mode index.
    """
    if not isinstance(power, torch.Tensor):
        raise TypeError(f"power must be a torch.Tensor, got {type(power)}")
    if power.dim() != 1:
        raise ValueError(f"power must have shape (L,), got {tuple(power.shape)}")
    if cutoff_mode < 0:
        raise ValueError(f"cutoff_mode must be >= 0, got {cutoff_mode}")

    cutoff_mode = min(cutoff_mode, power.shape[0] - 1)
    total = power.sum().clamp(min=eps)
    return float(power[: cutoff_mode + 1].sum().item() / total.item())


if __name__ == "__main__":
    # Smoke tests
    torch.manual_seed(0)

    B, C, L = 16, 1, 256
    x_real = torch.randn(B, C, L)
    x_gen = torch.randn(B, C, L) * 0.8

    print("Testing DCT summaries...")
    avg_mag = average_dct_magnitude(x_real)
    avg_pow = average_dct_power(x_real)
    print("Average magnitude shape:", avg_mag.shape)
    print("Average power shape    :", avg_pow.shape)

    print("Testing spectrum utilities...")
    norm_pow = normalize_spectrum(avg_pow)
    cum_pow = cumulative_energy_from_power(avg_pow)
    print("Normalized power sum:", float(norm_pow.sum().item()))
    print("Cumulative last value:", float(cum_pow[-1].item()))

    print("Testing spectral distance...")
    d_l1 = spectral_distance(avg_pow, average_dct_power(x_gen), metric="l1")
    d_l2 = spectral_distance(avg_pow, average_dct_power(x_gen), metric="l2")
    print("Spectral L1:", d_l1)
    print("Spectral L2:", d_l2)

    print("Testing autocorrelation...")
    acf = autocorrelation_1d_batch(x_real, max_lag=16)
    avg_acf = average_autocorrelation(x_real, max_lag=16)
    acf_dist = autocorrelation_distance(x_real, x_gen, max_lag=16, metric="l1")
    print("ACF batch shape:", acf.shape)
    print("Average ACF shape:", avg_acf.shape)
    print("ACF distance:", acf_dist)

    print("Testing summary stats...")
    stats = summary_stats(x_real)
    print(stats)

    print("Testing diversity...")
    div = pairwise_l2_diversity(x_gen, num_pairs=64, seed=0)
    print("Pairwise L2 diversity:", div)

    print("Testing nearest-neighbor distance...")
    nn = nearest_neighbor_distance(x_gen, x_real, metric="l2", chunk_size=8)
    print(nn)

    print("Testing extra helpers...")
    centroid = spectral_centroid_from_power(avg_pow)
    dom = dominant_mode_from_power(avg_pow)
    frac = energy_below_mode(avg_pow, cutoff_mode=20)
    tv = roughness_total_variation(x_real)
    print("Spectral centroid:", centroid)
    print("Dominant mode:", dom)
    print("Energy below mode 20:", frac)
    print("TV shape:", tv.shape)

    print("All smoke tests passed.")