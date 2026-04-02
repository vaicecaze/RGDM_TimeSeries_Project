'''
Utility functions for 1D spectral/RG operations used throughout the project.

This file provides:
- DCT / inverse DCT helpers on batched 1D signals
- DCT wavenumber grids k and k^2
- low-pass masks from spectral cutoffs
- RG-style projections in DCT space
- colored Gaussian noise sampling with prescribed per-mode variance
- simple spectral summaries such as per-mode energy and average spectrum magnitude

Typical use:
- import the helpers inside diffusion / dataset / analysis scripts:
    from spectral_utils import dct_1d_batch, idct_1d_batch, make_k_grid_1d, make_k_sq_1d
    from spectral_utils import make_lowpass_mask_from_cutoff, rg_project_from_mask
- build a spectral grid:
    k = make_k_grid_1d(signal_length)
    k_sq = make_k_sq_1d(signal_length)
- project a signal onto low frequencies:
    mask = make_lowpass_mask_from_cutoff(k, cutoff)
    x_lp = rg_project_from_mask(x, mask)
- sample colored noise in DCT space:
    xi, xi_hat = sample_colored_noise_from_variance(beta_bar_t, channels=C)

Important:
- DCT/IDCT operations require torch_dct:
    pip install torch-dct
- signal tensors are expected to have shape (B, C, L)
- masks are expected to have shape (1, 1, L) or (B, 1, L)
'''

import math
from typing import Optional

import torch

try:
    import torch_dct as dct
except ImportError:
    dct = None


def _check_dct_backend() -> None:
    if dct is None:
        raise ImportError(
            "spectral_utils.py requires torch_dct for DCT/IDCT operations.\n"
            "Install it with:\n"
            "pip install torch-dct"
        )


def _check_signal_tensor(x: torch.Tensor, name: str = "x") -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x)}")
    if x.dim() != 3:
        raise ValueError(f"{name} must have shape (B, C, L), got {tuple(x.shape)}")


def _check_mask_tensor(mask: torch.Tensor, name: str = "mask") -> None:
    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(mask)}")
    if mask.dim() != 3:
        raise ValueError(f"{name} must have shape (1,1,L) or (B,1,L), got {tuple(mask.shape)}")
    if mask.shape[1] != 1:
        raise ValueError(f"{name} second dimension must be 1, got {tuple(mask.shape)}")


def dct_1d_batch(x: torch.Tensor) -> torch.Tensor:
    """
    Apply orthonormal 1D DCT independently to each channel.

    Args:
        x: Tensor of shape (B, C, L)

    Returns:
        x_hat: Tensor of shape (B, C, L)
    """
    _check_dct_backend()
    _check_signal_tensor(x, "x")

    B, C, L = x.shape
    x_flat = x.reshape(B * C, L)
    x_hat = dct.dct(x_flat, norm="ortho")
    return x_hat.reshape(B, C, L)


def idct_1d_batch(x_hat: torch.Tensor) -> torch.Tensor:
    """
    Apply orthonormal inverse 1D DCT independently to each channel.

    Args:
        x_hat: Tensor of shape (B, C, L)

    Returns:
        x: Tensor of shape (B, C, L)
    """
    _check_dct_backend()
    _check_signal_tensor(x_hat, "x_hat")

    B, C, L = x_hat.shape
    x_hat_flat = x_hat.reshape(B * C, L)
    x = dct.idct(x_hat_flat, norm="ortho")
    return x.reshape(B, C, L)


def make_k_grid_1d(
    signal_length: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Build 1D wavenumber grid for DCT modes:
        k_i = i * pi / L,  i = 0, ..., L-1

    Returns:
        k of shape (1, 1, L)
    """
    if signal_length <= 1:
        raise ValueError(f"signal_length must be > 1, got {signal_length}")

    i = torch.arange(signal_length, device=device, dtype=dtype)
    k = i * (math.pi / signal_length)
    return k.view(1, 1, signal_length)


def make_k_sq_1d(
    signal_length: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Returns:
        k^2 grid of shape (1, 1, L)
    """
    k = make_k_grid_1d(signal_length, device=device, dtype=dtype)
    return k ** 2


def make_lowpass_mask_from_cutoff(
    k: torch.Tensor,
    cutoff: torch.Tensor | float,
) -> torch.Tensor:
    """
    Build a low-pass mask:
        mask[..., i] = 1 if k_i <= cutoff else 0

    Args:
        k: Tensor of shape (1, 1, L)
        cutoff:
            - float, or
            - tensor of shape (1,1,1), or
            - tensor of shape (B,1,1), or
            - tensor of shape (1,1,L), or
            - tensor of shape (B,1,L)

    Returns:
        mask broadcastable to (B, C, L), with same dtype/device as k
    """
    _check_mask_tensor(k, "k")
    if k.shape[0] != 1:
        raise ValueError(f"k must have shape (1,1,L), got {tuple(k.shape)}")

    if isinstance(cutoff, (float, int)):
        cutoff = torch.tensor(
            [[[float(cutoff)]]],
            device=k.device,
            dtype=k.dtype,
        )
    elif isinstance(cutoff, torch.Tensor):
        cutoff = cutoff.to(device=k.device, dtype=k.dtype)
        if cutoff.dim() == 0:
            cutoff = cutoff.view(1, 1, 1)
        elif cutoff.dim() != 3:
            raise ValueError(
                f"cutoff must be float or tensor with 3 dims, got shape {tuple(cutoff.shape)}"
            )
        if cutoff.shape[1] != 1:
            raise ValueError(f"cutoff second dimension must be 1, got {tuple(cutoff.shape)}")
    else:
        raise TypeError(f"cutoff must be float or torch.Tensor, got {type(cutoff)}")

    return (k <= cutoff).to(dtype=k.dtype)


def rg_project_from_mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Apply RG-style low-pass projection:
        x -> DCT(x) -> mask high modes -> IDCT

    Args:
        x:    (B, C, L)
        mask: (1,1,L) or (B,1,L)

    Returns:
        x_proj: (B, C, L)
    """
    _check_signal_tensor(x, "x")
    _check_mask_tensor(mask, "mask")

    if mask.shape[-1] != x.shape[-1]:
        raise ValueError(
            f"Mask length {mask.shape[-1]} does not match signal length {x.shape[-1]}"
        )
    if mask.shape[0] not in (1, x.shape[0]):
        raise ValueError(
            f"Mask batch dimension must be 1 or {x.shape[0]}, got {mask.shape[0]}"
        )

    x_hat = dct_1d_batch(x)
    x_hat = x_hat * mask
    x_proj = idct_1d_batch(x_hat)
    return x_proj


def rg_project_from_cutoff(
    x: torch.Tensor,
    k: torch.Tensor,
    cutoff: torch.Tensor | float,
) -> torch.Tensor:
    """
    Low-pass project x by thresholding modes whose wavenumber exceeds cutoff.
    """
    mask = make_lowpass_mask_from_cutoff(k, cutoff)
    return rg_project_from_mask(x, mask)


def sample_standard_noise_hat(
    batch_size: int,
    channels: int,
    signal_length: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Sample standard Gaussian noise directly in DCT space.

    Returns:
        eps_hat: (B, C, L)
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if channels <= 0:
        raise ValueError(f"channels must be > 0, got {channels}")
    if signal_length <= 1:
        raise ValueError(f"signal_length must be > 1, got {signal_length}")

    return torch.randn(batch_size, channels, signal_length, device=device, dtype=dtype)


def sample_colored_noise_from_variance(
    beta_bar_t: torch.Tensor,
    channels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample colored Gaussian noise whose DCT-space covariance is diagonal
    with per-mode variance beta_bar_t.

    Args:
        beta_bar_t:
            Tensor with shape (1,1,L) or (B,1,L)
        channels:
            Number of channels C

    Returns:
        xi:     real-space colored noise, shape (B, C, L)
        xi_hat: DCT-space colored noise, shape (B, C, L)
    """
    _check_mask_tensor(beta_bar_t, "beta_bar_t")

    if channels <= 0:
        raise ValueError(f"channels must be > 0, got {channels}")

    B = beta_bar_t.shape[0]
    L = beta_bar_t.shape[-1]
    device = beta_bar_t.device
    dtype = beta_bar_t.dtype

    eps_hat = torch.randn(B, channels, L, device=device, dtype=dtype)
    xi_hat = torch.sqrt(beta_bar_t.clamp(min=1e-12)) * eps_hat
    xi = idct_1d_batch(xi_hat)
    return xi, xi_hat


def sample_colored_noise_from_std(
    sqrt_beta_bar_t: torch.Tensor,
    channels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Same as sample_colored_noise_from_variance, but the input is the
    per-mode standard deviation sqrt_beta_bar_t.

    Args:
        sqrt_beta_bar_t:
            Tensor with shape (1,1,L) or (B,1,L)
        channels:
            Number of channels C

    Returns:
        xi:     real-space colored noise, shape (B, C, L)
        xi_hat: DCT-space colored noise, shape (B, C, L)
    """
    _check_mask_tensor(sqrt_beta_bar_t, "sqrt_beta_bar_t")

    if channels <= 0:
        raise ValueError(f"channels must be > 0, got {channels}")

    B = sqrt_beta_bar_t.shape[0]
    L = sqrt_beta_bar_t.shape[-1]
    device = sqrt_beta_bar_t.device
    dtype = sqrt_beta_bar_t.dtype

    eps_hat = torch.randn(B, channels, L, device=device, dtype=dtype)
    xi_hat = sqrt_beta_bar_t.clamp(min=1e-12) * eps_hat
    xi = idct_1d_batch(xi_hat)
    return xi, xi_hat


def apply_modewise_affine(
    x_hat: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    shift: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Utility for modewise operations in DCT space.

    Args:
        x_hat: (B, C, L)
        scale: None, (1,1,L), or (B,1,L)
        shift: None, (1,1,L), or (B,1,L)

    Returns:
        y_hat: (B, C, L)
    """
    _check_signal_tensor(x_hat, "x_hat")

    y_hat = x_hat

    if scale is not None:
        _check_mask_tensor(scale, "scale")
        if scale.shape[-1] != x_hat.shape[-1]:
            raise ValueError("scale length does not match x_hat length")
        if scale.shape[0] not in (1, x_hat.shape[0]):
            raise ValueError("scale batch dimension is incompatible with x_hat")
        y_hat = y_hat * scale

    if shift is not None:
        _check_mask_tensor(shift, "shift")
        if shift.shape[-1] != x_hat.shape[-1]:
            raise ValueError("shift length does not match x_hat length")
        if shift.shape[0] not in (1, x_hat.shape[0]):
            raise ValueError("shift batch dimension is incompatible with x_hat")
        y_hat = y_hat + shift

    return y_hat


def spectral_energy(x: torch.Tensor) -> torch.Tensor:
    """
    Compute per-mode DCT energy.

    Args:
        x: (B, C, L)

    Returns:
        energy: (B, C, L), where energy = DCT(x)^2
    """
    _check_signal_tensor(x, "x")
    x_hat = dct_1d_batch(x)
    return x_hat ** 2


def average_spectrum_magnitude(x: torch.Tensor, dim_batch: bool = True) -> torch.Tensor:
    """
    Compute average absolute DCT spectrum.

    Args:
        x: (B, C, L)
        dim_batch:
            - True  -> average over batch, returns (C, L)
            - False -> keep batch dimension, returns (B, C, L)

    Returns:
        spectrum magnitude
    """
    _check_signal_tensor(x, "x")
    mag = dct_1d_batch(x).abs()
    if dim_batch:
        return mag.mean(dim=0)
    return mag


def make_piecewise_cutoff_schedule(
    signal_length: int,
    T: int,
    start_fraction: float = 1.0,
    end_fraction: float = 0.05,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Convenience helper to build a monotone cutoff schedule in k-space.

    cutoff_t decreases linearly from:
        start_fraction * k_max
    to:
        end_fraction * k_max

    Returns:
        cutoff schedule of shape (T, 1, 1)
    """
    if T <= 0:
        raise ValueError(f"T must be > 0, got {T}")
    if not (0.0 < end_fraction <= start_fraction):
        raise ValueError(
            f"Need 0 < end_fraction <= start_fraction, got "
            f"{end_fraction} <= {start_fraction}"
        )

    k = make_k_grid_1d(signal_length, device=device, dtype=dtype)
    k_max = float(k.max().item())

    start = start_fraction * k_max
    end = end_fraction * k_max

    cutoff = torch.linspace(start, end, T, device=device, dtype=dtype)
    return cutoff.view(T, 1, 1)


if __name__ == "__main__":
    # Smoke tests
    torch.manual_seed(0)

    B, C, L = 4, 2, 256
    x = torch.randn(B, C, L)

    print("Testing k-grid...")
    k = make_k_grid_1d(L)
    k_sq = make_k_sq_1d(L)
    print("k shape   :", k.shape)
    print("k_sq shape:", k_sq.shape)

    if dct is not None:
        print("Testing DCT/IDCT invertibility...")
        x_hat = dct_1d_batch(x)
        x_rec = idct_1d_batch(x_hat)
        max_err = (x - x_rec).abs().max().item()
        print("Max reconstruction error:", max_err)

        print("Testing low-pass projection...")
        cutoff = 0.15 * float(k.max().item())
        mask = make_lowpass_mask_from_cutoff(k, cutoff)
        x_lp = rg_project_from_mask(x, mask)
        print("Projected shape:", x_lp.shape)

        print("Testing colored noise sampling...")
        beta_bar = torch.linspace(0.01, 0.1, L).view(1, 1, L)
        xi, xi_hat = sample_colored_noise_from_variance(beta_bar, channels=C)
        print("Colored noise shape     :", xi.shape)
        print("Colored noise hat shape :", xi_hat.shape)

        print("Testing spectral summaries...")
        energy = spectral_energy(x)
        avg_mag = average_spectrum_magnitude(x, dim_batch=True)
        print("Energy shape  :", energy.shape)
        print("Avg mag shape :", avg_mag.shape)
    else:
        print("torch_dct not installed; DCT-based smoke tests skipped.")