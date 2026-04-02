'''
1D RGDM implementation with soft spectral visibility masks and hybrid RG/DDPM-style reverse sampling.

Architecture:
- RGDMNoiseSchedule1D builds the spectral diffusion process in DCT space: it creates
  the wavenumber grid, a decreasing cutoff schedule, modewise alpha_bar / beta_bar,
  decoupled soft masks for sampling and loss, and DDPM-like posterior coefficients
  for an optional full-band reverse mean.
- RGDiffusionTrainer1D trains a denoiser on the full noisy signal x_t in real space,
  but the loss is computed in DCT space as a weighted combination of:
    (1) an RG-visible denoising loss on the currently visible modes
    (2) a full-band auxiliary denoising loss.
- RGDiffusionSampler1D performs reverse generation from white noise using a hybrid
  update: already visible modes follow an x0-based reverse mean, newly revealed
  spectral shells receive fresh stochastic noise, and the reverse mean can interpolate
  between a pure RG-constrained branch and a DDPM-like full-band posterior branch.

Implementation idea:
- diffusion is frequency-dependent through DCT coefficients rather than uniform in
  signal space
- visibility of modes is controlled by soft masks instead of hard projections
- training uses the whole signal as model input, while RG structure appears through
  spectral weighting and shell-aware reverse sampling
- sampling progressively reconstructs finer scales while retaining the option to relax
  toward a more DDPM-like reverse dynamics

In short, this version is a hybrid 1D RGDM: spectrally structured like an RG process,
but trained and sampled with softer masks and a partially DDPM-inspired reverse step.
'''

import torch
import torch.nn as nn
from typing import Optional

from spectral_utils import (
    dct_1d_batch,
    idct_1d_batch,
    make_k_grid_1d,
    make_k_sq_1d,
)


def extract(v: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    """
    Extract time-indexed coefficients and reshape for broadcasting.

    Supported buffer shapes:
        (T,)       -> returns (B,1,1)
        (T,1,1)    -> returns (B,1,1)
        (T,1,L)    -> returns (B,1,L)

    Args:
        v: schedule tensor
        t: timestep tensor of shape (B,)
        x_shape: typically (B, C, L)

    Returns:
        Tensor broadcastable to x_shape.
    """
    if not isinstance(v, torch.Tensor):
        raise TypeError(f"v must be a torch.Tensor, got {type(v)}")
    if t.dim() != 1:
        raise ValueError(f"t must have shape (B,), got {tuple(t.shape)}")
    if x_shape[0] != t.shape[0]:
        raise ValueError(
            f"Batch mismatch: x_shape[0]={x_shape[0]} but t has batch size {t.shape[0]}"
        )

    if v.dim() == 1:
        out = torch.gather(v, dim=0, index=t).float()
        return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))

    if v.dim() != 3:
        raise ValueError(
            f"v must have shape (T,), (T,1,1), or (T,1,L); got {tuple(v.shape)}"
        )

    out = v.index_select(0, t).float()  # (B,1,1) or (B,1,L)
    return out


def _validate_mask_hparams(name_floor: str, floor: float, name_power: str, power: float) -> None:
    if not (0.0 <= floor <= 1.0):
        raise ValueError(f"{name_floor} must be in [0, 1], got {floor}")
    if power <= 0.0:
        raise ValueError(f"{name_power} must be > 0, got {power}")


def _resolve_decoupled_mask_hparams(
    mask_floor: float,
    mask_power: float,
    sampling_mask_floor: Optional[float],
    sampling_mask_power: Optional[float],
    loss_mask_floor: Optional[float],
    loss_mask_power: Optional[float],
) -> tuple[float, float, float, float]:
    """
    Resolve decoupled mask hyperparameters while preserving backward compatibility.

    If a decoupled value is omitted, it falls back to the legacy generic value.
    """
    smf = mask_floor if sampling_mask_floor is None else float(sampling_mask_floor)
    smp = mask_power if sampling_mask_power is None else float(sampling_mask_power)
    lmf = mask_floor if loss_mask_floor is None else float(loss_mask_floor)
    lmp = mask_power if loss_mask_power is None else float(loss_mask_power)

    _validate_mask_hparams("sampling_mask_floor", smf, "sampling_mask_power", smp)
    _validate_mask_hparams("loss_mask_floor", lmf, "loss_mask_power", lmp)

    return smf, smp, lmf, lmp


def _soft_visibility_mask(
    alpha_bar_t: torch.Tensor,
    mask_floor: float,
    mask_power: float,
    force_full_visibility: bool,
) -> torch.Tensor:
    """
    Build a soft visibility mask from alpha_bar, decoupled from the forward dynamics.

    For t=0 we force full visibility so the final reconstruction is not attenuated
    by the mask itself.
    """
    if force_full_visibility:
        return torch.ones_like(alpha_bar_t)

    alpha_clamped = alpha_bar_t.clamp(min=0.0, max=1.0)
    return mask_floor + (1.0 - mask_floor) * (alpha_clamped ** mask_power)


class RGDMNoiseSchedule1D(nn.Module):
    """
    Decoupled-soft-mask 1D RGDM schedule.

    Builds:
    - the 1D DCT wavenumber grid
    - a monotone cutoff schedule
    - a modewise alpha_bar schedule
    - a colored-noise beta_bar schedule
    - explicit decoupled sampling / loss masks
    - a loss-side lambda_t weight for the RG-visible denoising loss
    - DDPM-like posterior coefficients for an approximate full-band reverse mean

    Convention:
    - t=0       : least noised step
    - t=T-1     : most noised step

    Important detail:
    - alpha_bar controls the forward noising process
    - sampling masks and loss masks are decoupled from alpha_bar:
          mask = floor + (1 - floor) * alpha_bar^power
      for t > 0
    - t=0 is forced to full visibility (all ones) for both families of masks
    - beta normalization uses the SAMPLING masks
    - loss lambda_t uses the LOSS masks

    Posterior-style full-band branch:
    We construct an approximate Markov bridge between t-1 and t by matching the
    marginal schedules modewise:
        x_{t-1}^hat | x0 ~ N(sqrt(alpha_bar_{t-1}) * x0^hat, beta_bar_{t-1})
        x_t^hat     | x0 ~ N(sqrt(alpha_bar_t)     * x0^hat, beta_bar_t)

    with the induced transition
        x_t^hat = sqrt(alpha_rel_t) * x_{t-1}^hat + eps_t
        alpha_rel_t = alpha_bar_t / alpha_bar_{t-1}
        trans_beta_t = beta_bar_t - alpha_rel_t * beta_bar_{t-1}

    This yields a posterior mean of the form
        mu_full_post = posterior_x0_coef_t * x0_hat + posterior_xt_coef_t * x_t_hat
    which is the modewise analogue of the DDPM posterior mean.
    """

    def __init__(
        self,
        T: int,
        signal_length: int,
        beta_1: float,
        beta_T: float,
        m0: float,
        mL: float,
        k_cutoff: float,
        regulator: str = "simple",
        alpha_clip_min: float = 1e-5,
        beta_clip_min: float = 1e-10,
        mask_floor: float = 0.01,
        mask_power: float = 1.0,
        sampling_mask_floor: Optional[float] = None,
        sampling_mask_power: Optional[float] = None,
        loss_mask_floor: Optional[float] = None,
        loss_mask_power: Optional[float] = None,
    ) -> None:
        super().__init__()

        if T <= 0:
            raise ValueError(f"T must be > 0, got {T}")
        if signal_length <= 1:
            raise ValueError(f"signal_length must be > 1, got {signal_length}")
        if beta_1 <= 0 or beta_T <= 0:
            raise ValueError(f"beta_1 and beta_T must be > 0, got {beta_1}, {beta_T}")
        if beta_T < beta_1:
            raise ValueError(f"beta_T must be >= beta_1, got {beta_T} < {beta_1}")
        if m0 <= 0 or mL <= 0:
            raise ValueError(f"m0 and mL must be > 0, got {m0}, {mL}")
        if k_cutoff <= 0:
            raise ValueError(f"k_cutoff must be > 0, got {k_cutoff}")
        if regulator not in {"simple", "smooth"}:
            raise ValueError(f"Unknown regulator: {regulator}")

        self.T = int(T)
        self.signal_length = int(signal_length)
        self.regulator = regulator

        smf, smp, lmf, lmp = _resolve_decoupled_mask_hparams(
            mask_floor=mask_floor,
            mask_power=mask_power,
            sampling_mask_floor=sampling_mask_floor,
            sampling_mask_power=sampling_mask_power,
            loss_mask_floor=loss_mask_floor,
            loss_mask_power=loss_mask_power,
        )
        self.sampling_mask_floor = smf
        self.sampling_mask_power = smp
        self.loss_mask_floor = lmf
        self.loss_mask_power = lmp

        # Legacy aliases for backward compatibility / logging.
        self.mask_floor = float(mask_floor)
        self.mask_power = float(mask_power)

        k = make_k_grid_1d(signal_length)
        k_sq = make_k_sq_1d(signal_length)

        self.register_buffer("k", k.float())        # (1,1,L)
        self.register_buffer("k_sq", k_sq.float())  # (1,1,L)

        k_max = float(k.max().item())
        if k_cutoff > k_max:
            raise ValueError(
                f"k_cutoff={k_cutoff} exceeds k_max={k_max:.6f}. "
                f"Choose a smaller value."
            )

        # Largest cutoff at t=0, smallest at t=T-1
        cutoff_schedule = torch.linspace(
            k_max,
            k_cutoff,
            T,
            dtype=torch.float32,
        ).view(T, 1, 1)
        self.register_buffer("cutoff", cutoff_schedule)  # (T,1,1)

        # Monotone mass schedule used in colored variance
        mass_schedule = torch.linspace(m0, mL, T, dtype=torch.float32).view(T, 1, 1)
        self.register_buffer("mass", mass_schedule)  # (T,1,1)

        # Scalar beta schedule used only to normalize the retained colored variance per step
        beta_scalar = torch.linspace(beta_1, beta_T, T, dtype=torch.float32).view(T, 1, 1)
        self.register_buffer("beta_scalar", beta_scalar)  # (T,1,1)

        alpha_list = []
        beta_list = []
        sampling_current_mask_list = []
        loss_current_mask_list = []

        for t in range(T):
            cutoff_t = cutoff_schedule[t : t + 1]  # (1,1,1)
            mass_t = mass_schedule[t : t + 1]      # (1,1,1)

            if regulator == "simple":
                alpha_bar_t = 1.0 / (1.0 + k_sq / (cutoff_t ** 2 + 1e-12))
            elif regulator == "smooth":
                alpha_bar_t = 1.0 / (1.0 + (k_sq / (cutoff_t ** 2 + 1e-12)) ** 2)
            else:
                raise RuntimeError("Unreachable regulator branch.")

            force_full_visibility = (t == 0)

            sampling_current_mask_t = _soft_visibility_mask(
                alpha_bar_t=alpha_bar_t,
                mask_floor=self.sampling_mask_floor,
                mask_power=self.sampling_mask_power,
                force_full_visibility=force_full_visibility,
            )

            loss_current_mask_t = _soft_visibility_mask(
                alpha_bar_t=alpha_bar_t,
                mask_floor=self.loss_mask_floor,
                mask_power=self.loss_mask_power,
                force_full_visibility=force_full_visibility,
            )

            # Colored variance: larger for lower modes, smaller for higher modes
            beta_bar_t = (1.0 - alpha_bar_t) / (k_sq + mass_t ** 2 + 1e-8)

            # Normalize using the SAMPLING masks, not the loss masks.
            beta_target_t = beta_scalar[t : t + 1]  # (1,1,1)
            retained_weight_sum = sampling_current_mask_t.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            retained_beta_mean = (
                (beta_bar_t * sampling_current_mask_t).sum(dim=-1, keepdim=True) / retained_weight_sum
            ).clamp(min=1e-12)
            beta_bar_t = beta_bar_t / retained_beta_mean * beta_target_t

            alpha_list.append(alpha_bar_t)
            beta_list.append(beta_bar_t)
            sampling_current_mask_list.append(sampling_current_mask_t)
            loss_current_mask_list.append(loss_current_mask_t)

        alpha_bar = torch.cat(alpha_list, dim=0).clamp(min=alpha_clip_min, max=1.0)   # (T,1,L)
        beta_bar = torch.cat(beta_list, dim=0).clamp(min=beta_clip_min)                # (T,1,L)
        sampling_current_mask = torch.cat(sampling_current_mask_list, dim=0).clamp(0.0, 1.0)  # (T,1,L)
        loss_current_mask = torch.cat(loss_current_mask_list, dim=0).clamp(0.0, 1.0)          # (T,1,L)

        sampling_prev_mask_list = []
        sampling_shell_mask_list = []
        alpha_rel_list = []
        sqrt_alpha_rel_list = []
        trans_beta_list = []
        posterior_x0_coef_list = []
        posterior_xt_coef_list = []

        zero_mask = torch.zeros_like(sampling_current_mask[0:1])
        one_mask = torch.ones_like(sampling_current_mask[0:1])

        for t in range(T):
            if t == 0:
                sampling_prev_mask_t = sampling_current_mask[t : t + 1].clone()
                sampling_shell_mask_t = zero_mask.clone()

                alpha_rel_t = one_mask.clone()
                sqrt_alpha_rel_t = one_mask.clone()
                trans_beta_t = zero_mask.clone()

                # Not used in practice because t=0 branch returns x0_hat_est directly,
                # but keep sensible values for completeness.
                posterior_x0_coef_t = one_mask.clone()
                posterior_xt_coef_t = zero_mask.clone()
            else:
                alpha_bar_prev_t = alpha_bar[t - 1 : t].clone()   # (1,1,L)
                alpha_bar_t = alpha_bar[t : t + 1].clone()        # (1,1,L)
                beta_bar_prev_t = beta_bar[t - 1 : t].clone()     # (1,1,L)
                beta_bar_t = beta_bar[t : t + 1].clone()          # (1,1,L)

                sampling_prev_mask_t = sampling_current_mask[t - 1 : t].clone()
                sampling_shell_mask_t = (
                    sampling_prev_mask_t - sampling_current_mask[t : t + 1]
                ).clamp(min=0.0, max=1.0)

                alpha_rel_t = (alpha_bar_t / alpha_bar_prev_t.clamp(min=1e-12)).clamp(min=1e-12, max=1.0)
                sqrt_alpha_rel_t = torch.sqrt(alpha_rel_t)

                # Implied step variance for the approximate Markov bridge.
                trans_beta_t = (beta_bar_t - alpha_rel_t * beta_bar_prev_t).clamp(min=beta_clip_min)

                # Modewise DDPM-like posterior coefficients:
                # mu = c_x0 * x0_hat + c_xt * x_t_hat
                posterior_xt_coef_t = (
                    beta_bar_prev_t * sqrt_alpha_rel_t / beta_bar_t.clamp(min=1e-12)
                )
                posterior_x0_coef_t = (
                    torch.sqrt(alpha_bar_prev_t) - posterior_xt_coef_t * torch.sqrt(alpha_bar_t)
                )

            sampling_prev_mask_list.append(sampling_prev_mask_t)
            sampling_shell_mask_list.append(sampling_shell_mask_t)
            alpha_rel_list.append(alpha_rel_t)
            sqrt_alpha_rel_list.append(sqrt_alpha_rel_t)
            trans_beta_list.append(trans_beta_t)
            posterior_x0_coef_list.append(posterior_x0_coef_t)
            posterior_xt_coef_list.append(posterior_xt_coef_t)

        sampling_prev_mask = torch.cat(sampling_prev_mask_list, dim=0).clamp(min=0.0, max=1.0)
        sampling_shell_mask = torch.cat(sampling_shell_mask_list, dim=0).clamp(min=0.0, max=1.0)
        alpha_rel = torch.cat(alpha_rel_list, dim=0).clamp(min=1e-12, max=1.0)
        sqrt_alpha_rel = torch.cat(sqrt_alpha_rel_list, dim=0).clamp(min=1e-12)
        trans_beta = torch.cat(trans_beta_list, dim=0).clamp(min=beta_clip_min)
        posterior_x0_coef = torch.cat(posterior_x0_coef_list, dim=0)
        posterior_xt_coef = torch.cat(posterior_xt_coef_list, dim=0)

        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(alpha_bar))
        self.register_buffer("beta_bar", beta_bar)
        self.register_buffer("sqrt_beta_bar", torch.sqrt(beta_bar))

        # Approximate per-step transition quantities for the posterior-style mean
        self.register_buffer("alpha_rel", alpha_rel)
        self.register_buffer("sqrt_alpha_rel", sqrt_alpha_rel)
        self.register_buffer("trans_beta", trans_beta)
        self.register_buffer("sqrt_trans_beta", torch.sqrt(trans_beta))
        self.register_buffer("posterior_x0_coef", posterior_x0_coef)
        self.register_buffer("posterior_xt_coef", posterior_xt_coef)

        # Sampling-side masks
        self.register_buffer("sampling_current_mask", sampling_current_mask)
        self.register_buffer("sampling_prev_mask", sampling_prev_mask)
        self.register_buffer("sampling_shell_mask", sampling_shell_mask)
        self.register_buffer("sqrt_sampling_shell_mask", torch.sqrt(sampling_shell_mask.clamp(min=0.0)))

        # Loss-side masks
        self.register_buffer("loss_current_mask", loss_current_mask)

        # Backward-compatibility aliases:
        # current_mask / cutoff_mask / prev_mask / shell_mask now refer to the SAMPLING masks.
        self.register_buffer("current_mask", sampling_current_mask.clone())
        self.register_buffer("cutoff_mask", sampling_current_mask.clone())
        self.register_buffer("prev_mask", sampling_prev_mask.clone())
        self.register_buffer("shell_mask", sampling_shell_mask.clone())
        self.register_buffer("sqrt_shell_mask", torch.sqrt(sampling_shell_mask.clamp(min=0.0)))

        # Loss-side weighting uses the LOSS masks.
        retained_beta_mass_for_loss = (
            beta_bar * loss_current_mask
        ).sum(dim=-1, keepdim=True).clamp(min=1e-8)
        loss_lambda_t = 1.0 / retained_beta_mass_for_loss
        self.register_buffer("loss_lambda_t", loss_lambda_t.float())

        # Backward-compatibility alias: lambda_t now means the LOSS-side lambda.
        self.register_buffer("lambda_t", loss_lambda_t.float())


class RGDiffusionTrainer1D(nn.Module):
    """
    Full-input RGDM training objective with decoupled soft visible weighting.

    Main idea:
    - the model sees the FULL noisy signal x_t
    - RGDM stays in the schedule and in the loss weighting
    - the loss has:
        (1) a soft RG-visible spectral denoising term using the LOSS masks
        (2) a full-band auxiliary denoising term

    Important detail:
    - visible weighting uses loss_current_mask
    - sampling masks are completely separate
    """

    def __init__(
        self,
        model: nn.Module,
        T: int,
        signal_length: int,
        beta_1: float,
        beta_T: float,
        m0: float,
        mL: float,
        k_cutoff: float,
        channels: int = 1,
        regulator: str = "simple",
        visible_loss_weight: float = 0.10,
        fullband_loss_weight: float = 1.0,
        mask_floor: float = 0.01,
        mask_power: float = 1.0,
        sampling_mask_floor: Optional[float] = None,
        sampling_mask_power: Optional[float] = None,
        loss_mask_floor: Optional[float] = None,
        loss_mask_power: Optional[float] = None,
    ) -> None:
        super().__init__()

        if channels <= 0:
            raise ValueError(f"channels must be > 0, got {channels}")
        if visible_loss_weight < 0:
            raise ValueError(f"visible_loss_weight must be >= 0, got {visible_loss_weight}")
        if fullband_loss_weight < 0:
            raise ValueError(f"fullband_loss_weight must be >= 0, got {fullband_loss_weight}")

        self.model = model
        self.T = int(T)
        self.signal_length = int(signal_length)
        self.channels = int(channels)
        self.visible_loss_weight = float(visible_loss_weight)
        self.fullband_loss_weight = float(fullband_loss_weight)

        self.schedule = RGDMNoiseSchedule1D(
            T=T,
            signal_length=signal_length,
            beta_1=beta_1,
            beta_T=beta_T,
            m0=m0,
            mL=mL,
            k_cutoff=k_cutoff,
            regulator=regulator,
            mask_floor=mask_floor,
            mask_power=mask_power,
            sampling_mask_floor=sampling_mask_floor,
            sampling_mask_power=sampling_mask_power,
            loss_mask_floor=loss_mask_floor,
            loss_mask_power=loss_mask_power,
        )

    def forward(self, x_0: torch.Tensor) -> torch.Tensor:
        if x_0.dim() != 3:
            raise ValueError(f"x_0 must have shape (B, C, L), got {tuple(x_0.shape)}")
        B, C, L = x_0.shape
        if C != self.channels:
            raise ValueError(f"Expected {self.channels} channels, got {C}")
        if L != self.signal_length:
            raise ValueError(f"Expected signal length {self.signal_length}, got {L}")

        t = torch.randint(
            low=0,
            high=self.T,
            size=(B,),
            device=x_0.device,
            dtype=torch.long,
        )

        sqrt_alpha_bar_t = extract(self.schedule.sqrt_alpha_bar, t, x_0.shape)  # (B,1,L)
        sqrt_beta_bar_t = extract(self.schedule.sqrt_beta_bar, t, x_0.shape)    # (B,1,L)
        loss_current_mask_t = extract(self.schedule.loss_current_mask, t, x_0.shape)  # (B,1,L)
        loss_lambda_t = extract(self.schedule.loss_lambda_t, t, x_0.shape)      # (B,1,1)

        x0_hat = dct_1d_batch(x_0)                                              # (B,C,L)

        eps_hat = torch.randn_like(x0_hat)                                      # (B,C,L)
        xi_hat = sqrt_beta_bar_t * eps_hat                                      # (B,C,L)
        x_t_hat = sqrt_alpha_bar_t * x0_hat + xi_hat
        x_t = idct_1d_batch(x_t_hat)

        # Full-input RGDM: the model sees the whole x_t
        xi_theta = self.model(x_t, t)
        xi_theta_hat = dct_1d_batch(xi_theta)

        spectral_error = (xi_hat - xi_theta_hat) ** 2

        # (1) Loss-side RG-visible denoising loss
        visible_loss = spectral_error * loss_current_mask_t * loss_lambda_t

        # (2) Full-band auxiliary denoising loss
        fullband_loss = spectral_error

        loss = (
            self.visible_loss_weight * visible_loss
            + self.fullband_loss_weight * fullband_loss
        )
        return loss


class RGDiffusionSampler1D(nn.Module):
    """
    Full-input RGDM reverse sampler with decoupled soft shell opening and
    an optional hybrid full-band / RG-constrained reverse mean.

    Main idea:
    - the model sees the FULL current x_t
    - the model predicts full-band noise
    - RGDM remains in the reverse construction through the SAMPLING masks:
        * preserve currently visible modes with soft weights
        * inject fresh shell noise only on the RG shell
    - but the reverse mean can be relaxed toward a full-band branch using:
          reverse_rg_strength in [0, 1]

    Reverse mean modes:
    - reverse_mean_mode="hybrid_x0":
          full-band branch = plain x0_hat_est
    - reverse_mean_mode="hybrid_posterior":
          full-band branch = DDPM-like posterior mean
                posterior_x0_coef * x0_hat_est + posterior_xt_coef * x_t_hat

    Interpretation:
    - reverse_rg_strength = 1.0 -> pure RG-constrained mean
    - reverse_rg_strength = 0.0 -> pure full-band branch
    - intermediate values      -> hybrid interpolation

    Important detail:
    - RG mean uses sampling_prev_mask
    - shell noise amplitude uses sqrt(sampling_shell_mask), so the shell weight acts
      linearly on variance rather than quadratically
    """

    def __init__(
        self,
        model: nn.Module,
        T: int,
        signal_length: int,
        beta_1: float,
        beta_T: float,
        m0: float,
        mL: float,
        k_cutoff: float,
        channels: int = 1,
        regulator: str = "simple",
        clip_denoised: bool = False,
        reverse_noise_scale: float = 1.0,
        reverse_rg_strength: float = 1.0,
        reverse_mean_mode: str = "hybrid_posterior",
        mask_floor: float = 0.01,
        mask_power: float = 1.0,
        sampling_mask_floor: Optional[float] = None,
        sampling_mask_power: Optional[float] = None,
        loss_mask_floor: Optional[float] = None,
        loss_mask_power: Optional[float] = None,
    ) -> None:
        super().__init__()

        if channels <= 0:
            raise ValueError(f"channels must be > 0, got {channels}")
        if reverse_noise_scale < 0:
            raise ValueError(f"reverse_noise_scale must be >= 0, got {reverse_noise_scale}")
        if not (0.0 <= reverse_rg_strength <= 1.0):
            raise ValueError(
                f"reverse_rg_strength must be in [0, 1], got {reverse_rg_strength}"
            )
        if reverse_mean_mode not in {"hybrid_x0", "hybrid_posterior"}:
            raise ValueError(
                "reverse_mean_mode must be one of "
                "{'hybrid_x0', 'hybrid_posterior'}, "
                f"got {reverse_mean_mode}"
            )

        self.model = model
        self.T = int(T)
        self.signal_length = int(signal_length)
        self.channels = int(channels)
        self.clip_denoised = bool(clip_denoised)
        self.reverse_noise_scale = float(reverse_noise_scale)
        self.reverse_rg_strength = float(reverse_rg_strength)
        self.reverse_mean_mode = str(reverse_mean_mode)

        self.schedule = RGDMNoiseSchedule1D(
            T=T,
            signal_length=signal_length,
            beta_1=beta_1,
            beta_T=beta_T,
            m0=m0,
            mL=mL,
            k_cutoff=k_cutoff,
            regulator=regulator,
            mask_floor=mask_floor,
            mask_power=mask_power,
            sampling_mask_floor=sampling_mask_floor,
            sampling_mask_power=sampling_mask_power,
            loss_mask_floor=loss_mask_floor,
            loss_mask_power=loss_mask_power,
        )

    @torch.no_grad()
    def _init_latent(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        """
        Initialize from white Gaussian noise.
        """
        B = batch_size
        C = self.channels
        L = self.signal_length
        return torch.randn(B, C, L, device=device)

    @torch.no_grad()
    def sample_step(self, x_t: torch.Tensor, time_step: int) -> torch.Tensor:
        """
        One reverse RGDM step: x_t -> x_{t-1}
        """
        if x_t.dim() != 3:
            raise ValueError(f"x_t must have shape (B, C, L), got {tuple(x_t.shape)}")
        if time_step < 0 or time_step >= self.T:
            raise ValueError(f"time_step must be in [0, {self.T - 1}], got {time_step}")

        B, C, L = x_t.shape
        if C != self.channels:
            raise ValueError(f"Expected {self.channels} channels, got {C}")
        if L != self.signal_length:
            raise ValueError(f"Expected signal length {self.signal_length}, got {L}")

        device = x_t.device
        t = torch.full((B,), time_step, device=device, dtype=torch.long)

        sampling_prev_mask = extract(self.schedule.sampling_prev_mask, t, x_t.shape)             # (B,1,L)
        sqrt_sampling_shell_mask = extract(
            self.schedule.sqrt_sampling_shell_mask, t, x_t.shape
        )                                                                                        # (B,1,L)
        sqrt_alpha_bar_t = extract(self.schedule.sqrt_alpha_bar, t, x_t.shape)                   # (B,1,L)

        posterior_x0_coef_t = extract(self.schedule.posterior_x0_coef, t, x_t.shape)             # (B,1,L)
        posterior_xt_coef_t = extract(self.schedule.posterior_xt_coef, t, x_t.shape)             # (B,1,L)

        # Full-input RGDM: the model sees the whole current x_t
        xi_theta = self.model(x_t, t)
        xi_theta_hat = dct_1d_batch(xi_theta)

        x_hat = dct_1d_batch(x_t)
        sqrt_alpha_bar_safe = sqrt_alpha_bar_t.clamp(min=0.12)
        x0_hat_est = (x_hat - xi_theta_hat) / sqrt_alpha_bar_safe

        if self.clip_denoised:
            x0_est = idct_1d_batch(x0_hat_est)
            x0_est = torch.clamp(x0_est, -1.0, 1.0)
            x0_hat_est = dct_1d_batch(x0_est)

        if time_step > 0:
            beta_prev = self.schedule.beta_bar[time_step - 1 : time_step].expand(B, -1, -1).to(device)

            # RG-constrained reverse mean:
            # visible-at-(t-1) mean contribution only.
            rg_mean_component = x0_hat_est * sampling_prev_mask

            # Full-band reverse mean branch:
            if self.reverse_mean_mode == "hybrid_x0":
                fullband_mean_component = x0_hat_est
            elif self.reverse_mean_mode == "hybrid_posterior":
                fullband_mean_component = (
                    posterior_x0_coef_t * x0_hat_est
                    + posterior_xt_coef_t * x_hat
                )
            else:
                raise RuntimeError("Unreachable reverse_mean_mode branch.")

            # Hybrid reverse mean:
            # eta = 1 -> RG-constrained mean
            # eta = 0 -> full-band branch
            eta = self.reverse_rg_strength
            mean_component = eta * rg_mean_component + (1.0 - eta) * fullband_mean_component

            # Fresh stochasticity still enters only through the RG shell.
            eps_hat = torch.randn(B, C, L, device=device, dtype=x0_hat_est.dtype)
            xi_prev_hat = (
                self.reverse_noise_scale
                * torch.sqrt(beta_prev.clamp(min=1e-12))
                * eps_hat
                * sqrt_sampling_shell_mask
            )

            x_prev_hat = mean_component + xi_prev_hat
        else:
            # At t=0 the sampler returns the final x0 estimate.
            x_prev_hat = x0_hat_est

        x_prev = idct_1d_batch(x_prev_hat)
        return x_prev

    @torch.no_grad()
    def forward(
        self,
        batch_size: int,
        device: torch.device | str,
        return_all_steps: bool = False,
    ) -> torch.Tensor | list[torch.Tensor]:
        """
        Generate samples.

        Args:
            batch_size: number of samples
            device: target device
            return_all_steps: if True, return the whole reverse trajectory

        Returns:
            If return_all_steps=False:
                final samples of shape (B, C, L)
            If return_all_steps=True:
                list [x_T, x_{T-1}, ..., x_0]
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        x_t = self._init_latent(batch_size=batch_size, device=device)

        if return_all_steps:
            trajectory = [x_t.detach().clone()]

        for time_step in reversed(range(self.T)):
            x_t = self.sample_step(x_t, time_step)
            if return_all_steps:
                trajectory.append(x_t.detach().clone())

        if return_all_steps:
            trajectory[-1] = x_t
            return trajectory
        return x_t


if __name__ == "__main__":
    # Smoke test
    class DummyModel(nn.Module):
        def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            del t
            return torch.zeros_like(x)

    B, C, L, T = 8, 1, 256, 80
    x = torch.randn(B, C, L)

    model = DummyModel()

    trainer = RGDiffusionTrainer1D(
        model=model,
        T=T,
        signal_length=L,
        beta_1=1e-4,
        beta_T=2e-2,
        m0=1.0,
        mL=0.05,
        k_cutoff=0.05,
        channels=C,
        regulator="simple",
        visible_loss_weight=0.10,
        fullband_loss_weight=1.0,
        mask_floor=0.01,
        mask_power=1.0,
        sampling_mask_floor=None,
        sampling_mask_power=None,
        loss_mask_floor=0.05,
        loss_mask_power=0.75,
    )

    sampler = RGDiffusionSampler1D(
        model=model,
        T=T,
        signal_length=L,
        beta_1=1e-4,
        beta_T=2e-2,
        m0=1.0,
        mL=0.05,
        k_cutoff=0.05,
        channels=C,
        regulator="simple",
        clip_denoised=False,
        reverse_noise_scale=1.0,
        reverse_rg_strength=0.5,
        reverse_mean_mode="hybrid_posterior",
        mask_floor=0.01,
        mask_power=1.0,
        sampling_mask_floor=0.01,
        sampling_mask_power=1.0,
        loss_mask_floor=0.05,
        loss_mask_power=0.75,
    )

    loss = trainer(x)
    print("Trainer loss shape:", loss.shape)  # expected: (8, 1, 256)

    samples = sampler(batch_size=4, device=x.device)
    print("Sample shape:", samples.shape)     # expected: (4, 1, 256)

    traj = sampler(batch_size=2, device=x.device, return_all_steps=True)
    print("Trajectory length:", len(traj))    # expected: T + 1
    print("Trajectory[0] shape:", traj[0].shape)

    schedule = sampler.schedule
    print("sampling_current_mask shape :", schedule.sampling_current_mask.shape)
    print("sampling_prev_mask shape    :", schedule.sampling_prev_mask.shape)
    print("sampling_shell_mask shape   :", schedule.sampling_shell_mask.shape)
    print("loss_current_mask shape     :", schedule.loss_current_mask.shape)
    print("posterior_x0_coef shape     :", schedule.posterior_x0_coef.shape)
    print("posterior_xt_coef shape     :", schedule.posterior_xt_coef.shape)
    print("trans_beta shape            :", schedule.trans_beta.shape)
    print("sampling shell mass @ t=0   :", float(schedule.sampling_shell_mask[0].sum().item()))
    print("legacy mask_floor           :", schedule.mask_floor)
    print("legacy mask_power           :", schedule.mask_power)
    print("sampling_mask_floor         :", schedule.sampling_mask_floor)
    print("sampling_mask_power         :", schedule.sampling_mask_power)
    print("loss_mask_floor             :", schedule.loss_mask_floor)
    print("loss_mask_power             :", schedule.loss_mask_power)
    print("reverse_rg_strength         :", sampler.reverse_rg_strength)
    print("reverse_mean_mode           :", sampler.reverse_mean_mode)