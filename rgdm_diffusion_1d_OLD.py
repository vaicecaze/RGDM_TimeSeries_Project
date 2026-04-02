'''
1D RGDM implementation based on a spectral coarse-to-fine diffusion process.

Architecture:
- RGDMNoiseSchedule1D builds the diffusion schedule in DCT space: wavenumber grid,
  exponential RG scale schedule, hard cutoff masks, modewise alpha_bar / beta_bar,
  residual-noise weights, and reverse posterior coefficients.
- RGDiffusionTrainer1D trains a denoiser on RG-projected noisy signals: x_t is
  generated in DCT space, mapped back to signal space, then the network predicts
  the projected residual noise on the currently visible modes.
- RGDiffusionSampler1D performs reverse generation with a projected posterior mean
  and modewise reverse noise consistent with the spectral schedule.

Implementation idea:
- the signal is represented in DCT space rather than Fourier space
- diffusion is frequency-dependent, with low and high modes treated differently
- the model only sees the modes retained by the current RG cutoff
- sampling reconstructs the signal through timestep-wise posterior updates in DCT space

In short, this RGDM is a 1D diffusion model whose forward and reverse dynamics are
organized by spectral scale, so generation follows an explicit renormalization-group
logic rather than a purely uniform DDPM noise schedule.
'''

import math

import torch
import torch.nn as nn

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

    return v.index_select(0, t).float()


def make_hyperparam(
    beta_1: float,
    beta_T: float,
    T_ddpm: int,
    T: int,
    signal_length: int,
    m0: float,
    mL: float,
    k_cutoff: float,
) -> tuple[float, float, float]:
    """
    Build the exponential RG schedule hyperparameters from DDPM-style SNR endpoints.
    """
    b_list = torch.linspace(beta_1, beta_T, T_ddpm, dtype=torch.float64)
    a_list = 1.0 - b_list
    ab_list = torch.cumprod(a_list, dim=0)
    bb_list = 1.0 - ab_list

    v_0 = float((ab_list[0] / bb_list[0]).item())
    v_Tm1 = float((ab_list[-1] / bb_list[-1]).item())

    scale = (32.0 / float(signal_length)) ** 2
    v_0 *= scale
    v_Tm1 *= scale

    if T <= 1:
        tau = 1.0
    else:
        tau = 2.0 * float(T - 1) / math.log(v_0 / v_Tm1)

    Lam0 = float(m0) * math.sqrt(v_0)
    epsilon = Lam0**2 * math.exp(-2.0 * float(T - 1) / tau) / (float(k_cutoff) ** 2 + float(mL) ** 2)
    return tau, Lam0, epsilon


class RGDMNoiseSchedule1D(nn.Module):
    """
    1D RGDM schedule in DCT space.

    Builds:
    - the 1D DCT wavenumber grid
    - the exponential RG scale schedule
    - hard cutoff masks
    - modewise alpha_bar / beta_bar schedules
    - residual-noise weights
    - one-step reverse coefficients for posterior sampling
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
        beta_clip_min: float = 1e-12,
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

        k = make_k_grid_1d(signal_length).float()         # (1,1,L)
        k_sq = make_k_sq_1d(signal_length).float()        # (1,1,L)
        k_max = float(k.max().item())

        if k_cutoff > k_max:
            raise ValueError(
                f"k_cutoff={k_cutoff} exceeds k_max={k_max:.6f}. "
                f"Choose a smaller value."
            )

        tau, Lam0, epsilon = make_hyperparam(
            beta_1=beta_1,
            beta_T=beta_T,
            T_ddpm=1000,
            T=T,
            signal_length=signal_length,
            m0=m0,
            mL=mL,
            k_cutoff=k_cutoff,
        )

        t = torch.arange(0, T, dtype=torch.float32)
        Lt_sq = (Lam0**2) * torch.exp(-2.0 * t / tau)
        Lt_sq = Lt_sq.view(T, 1, 1)

        denom = k_sq + float(mL) ** 2
        r_tk = Lt_sq / denom
        cutoff = torch.where(r_tk < epsilon, 0.0, 1.0).float()

        alpha_bar = (r_tk / (1.0 + r_tk)).clamp(min=beta_clip_min, max=1.0)
        beta_bar = (
            (float(m0) ** 2) / denom / (1.0 + r_tk)
        ).clamp(min=beta_clip_min)

        prefactor = torch.sum((float(m0) ** 2) / denom).clamp(min=1e-12)
        retained_mass = torch.sum((cutoff * beta_bar).reshape(T, -1), dim=-1).clamp(min=1e-12)
        w_t = torch.sqrt(prefactor / retained_mass).view(T, 1, 1)

        if T > 1:
            r_tm1k = r_tk[:-1]
            r_tk_next = r_tk[1:]

            a = math.exp(-2.0 / tau) * (1.0 + r_tm1k) / (1.0 + r_tk_next)
            a = torch.cat([alpha_bar[0:1], a], dim=0).clamp(min=beta_clip_min, max=1.0)

            b = -math.expm1(-2.0 / tau) * (float(m0) ** 2) / denom / (1.0 + r_tk_next)
            b = torch.cat([beta_bar[0:1], b], dim=0).clamp(min=beta_clip_min)
        else:
            a = alpha_bar.clone()
            b = beta_bar.clone()

        sqrt_recip_alphas_bar = torch.rsqrt(alpha_bar.clamp(min=beta_clip_min))
        coef_pred_x0 = sqrt_recip_alphas_bar / w_t.clamp(min=1e-12)

        ab_prev = torch.cat([torch.ones_like(alpha_bar[0:1]), alpha_bar[:-1]], dim=0)
        bb_prev = torch.cat([torch.zeros_like(beta_bar[0:1]), beta_bar[:-1]], dim=0)

        coef1 = torch.sqrt(ab_prev.clamp(min=beta_clip_min)) * b / beta_bar.clamp(min=beta_clip_min)
        coef2 = torch.sqrt(a.clamp(min=beta_clip_min)) * bb_prev / beta_bar.clamp(min=beta_clip_min)

        sqbb_T = torch.sqrt(beta_bar[-1:]).float()

        self.register_buffer("k", k)
        self.register_buffer("k_sq", k_sq)
        self.register_buffer("cutoff", cutoff)
        self.register_buffer("alpha_bar", alpha_bar.float())
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(alpha_bar).float())
        self.register_buffer("beta_bar", beta_bar.float())
        self.register_buffer("sqrt_beta_bar", torch.sqrt(beta_bar).float())
        self.register_buffer("w_t", w_t.float())
        self.register_buffer("sqrt_recip_alphas_bar", sqrt_recip_alphas_bar.float())
        self.register_buffer("coef_pred_x0", coef_pred_x0.float())
        self.register_buffer("coef1", coef1.float())
        self.register_buffer("coef2", coef2.float())
        self.register_buffer("sqrt_betas", torch.sqrt(b).float())
        self.register_buffer("sqbb_T", sqbb_T)
        self.register_buffer("tau_tensor", torch.tensor(tau, dtype=torch.float32).view(1, 1, 1))
        self.register_buffer("Lam0_tensor", torch.tensor(Lam0, dtype=torch.float32).view(1, 1, 1))
        self.register_buffer("epsilon_tensor", torch.tensor(epsilon, dtype=torch.float32).view(1, 1, 1))


class RGDiffusionTrainer1D(nn.Module):
    """
    1D RGDM training objective.

    Training logic:
    1. Sample timestep t
    2. DCT-transform x_0
    3. Build x_t in DCT space with the projected signal and projected colored noise
    4. Inverse DCT to signal space
    5. Predict projected residual noise in signal space
    6. Project the predicted residual noise through the current cutoff
    7. Match it to the rescaled residual-noise target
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
    ) -> None:
        super().__init__()

        if channels <= 0:
            raise ValueError(f"channels must be > 0, got {channels}")

        self.model = model
        self.T = int(T)
        self.signal_length = int(signal_length)
        self.channels = int(channels)

        self.schedule = RGDMNoiseSchedule1D(
            T=T,
            signal_length=signal_length,
            beta_1=beta_1,
            beta_T=beta_T,
            m0=m0,
            mL=mL,
            k_cutoff=k_cutoff,
            regulator=regulator,
        )

    def make_xt(self, x_0: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sqrt_alpha_bar_t = extract(self.schedule.sqrt_alpha_bar, t, x_0.shape)
        sqrt_beta_bar_t = extract(self.schedule.sqrt_beta_bar, t, x_0.shape)
        cutoff_t = extract(self.schedule.cutoff, t, x_0.shape)
        w_t = extract(self.schedule.w_t, t, x_0.shape)

        x0_hat = dct_1d_batch(x_0)
        x_signal = idct_1d_batch(cutoff_t * sqrt_alpha_bar_t * x0_hat)

        noise = torch.randn_like(x_0)
        noise_hat = dct_1d_batch(noise)
        noise_signal = idct_1d_batch(cutoff_t * sqrt_beta_bar_t * noise_hat)

        return x_signal + noise_signal, w_t * noise_signal, cutoff_t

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

        x_t, res_noise, cutoff_t = self.make_xt(x_0, t)

        pred_res_noise = self.model(x_t, t)
        pred_res_noise_hat = dct_1d_batch(pred_res_noise)
        pred_res_noise = idct_1d_batch(cutoff_t * pred_res_noise_hat)

        losses = (pred_res_noise - res_noise) ** 2
        return torch.mean(losses)


class RGDiffusionSampler1D(nn.Module):
    """
    1D RGDM reverse sampler.

    Reverse logic:
    1. Initialize x_T from the terminal projected Gaussian
    2. Project x_t through the current cutoff
    3. Predict projected residual noise
    4. Reconstruct x_0 in DCT space
    5. Compute the posterior mean of q(x_{t-1} | x_t, x_0)
    6. Add visible-step noise and complementary projected noise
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
        shell_noise_scale: float = 0.5,
        reverse_noise_scale: float = 1.0,
    ) -> None:
        super().__init__()

        if channels <= 0:
            raise ValueError(f"channels must be > 0, got {channels}")
        if shell_noise_scale < 0:
            raise ValueError(f"shell_noise_scale must be >= 0, got {shell_noise_scale}")
        if reverse_noise_scale < 0:
            raise ValueError(f"reverse_noise_scale must be >= 0, got {reverse_noise_scale}")

        self.model = model
        self.T = int(T)
        self.signal_length = int(signal_length)
        self.channels = int(channels)
        self.clip_denoised = bool(clip_denoised)
        self.shell_noise_scale = float(shell_noise_scale)
        self.reverse_noise_scale = float(reverse_noise_scale)

        self.schedule = RGDMNoiseSchedule1D(
            T=T,
            signal_length=signal_length,
            beta_1=beta_1,
            beta_T=beta_T,
            m0=m0,
            mL=mL,
            k_cutoff=k_cutoff,
            regulator=regulator,
        )

    @torch.no_grad()
    def _init_latent(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        B = batch_size
        C = self.channels
        L = self.signal_length

        x_t = torch.randn(B, C, L, device=device)
        x_t_hat = dct_1d_batch(x_t)
        x_t = idct_1d_batch(self.schedule.sqbb_T.to(device) * x_t_hat)
        return x_t

    @torch.no_grad()
    def q_mean(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        cutoff_t = extract(self.schedule.cutoff, t, x_t.shape)

        x_t_hat = cutoff_t * dct_1d_batch(x_t)

        res_noise = self.model(idct_1d_batch(x_t_hat), t)
        res_noise_hat = cutoff_t * dct_1d_batch(res_noise)

        x0_hat = (
            extract(self.schedule.sqrt_recip_alphas_bar, t, x_t.shape) * x_t_hat
            - extract(self.schedule.coef_pred_x0, t, x_t.shape) * res_noise_hat
        )

        mean_hat = (
            extract(self.schedule.coef1, t, x_t.shape) * x0_hat
            + extract(self.schedule.coef2, t, x_t.shape) * x_t_hat
        )

        return idct_1d_batch(mean_hat)

    @torch.no_grad()
    def sample_step(self, x_t: torch.Tensor, time_step: int) -> torch.Tensor:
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

        mean = self.q_mean(x_t, t)

        if time_step > 0:
            cutoff_t = extract(self.schedule.cutoff, t, x_t.shape)
            noise = torch.randn_like(x_t)
            noise_hat = dct_1d_batch(noise)

            noise1 = cutoff_t * extract(self.schedule.sqrt_betas, t, x_t.shape) * noise_hat
            noise2 = (1.0 - cutoff_t) * extract(self.schedule.sqrt_beta_bar, t - 1, x_t.shape) * noise_hat

            corr_noise = idct_1d_batch(noise1) + idct_1d_batch(noise2)
            x_prev = mean + self.reverse_noise_scale * corr_noise
        else:
            x_prev = mean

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

        if self.clip_denoised:
            x_t = torch.clamp(x_t, -1.0, 1.0)

        if return_all_steps:
            trajectory[-1] = x_t
            return trajectory
        return x_t


if __name__ == "__main__":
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
        k_cutoff=0.35,
        channels=C,
        regulator="smooth",
    )

    sampler = RGDiffusionSampler1D(
        model=model,
        T=T,
        signal_length=L,
        beta_1=1e-4,
        beta_T=2e-2,
        m0=1.0,
        mL=0.05,
        k_cutoff=0.35,
        channels=C,
        regulator="smooth",
        clip_denoised=False,
        shell_noise_scale=0.5,
        reverse_noise_scale=1.0,
    )

    loss = trainer(x)
    print("Trainer loss:", float(loss.item()))

    samples = sampler(batch_size=4, device=x.device)
    print("Sample shape:", samples.shape)

    traj = sampler(batch_size=2, device=x.device, return_all_steps=True)
    print("Trajectory length:", len(traj))
    print("Trajectory[0] shape:", traj[0].shape)