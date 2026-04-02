'''
Standard 1D DDPM implementation for time-series generation.

Architecture:
- DDPMDiffusionTrainer1D implements the forward noising process and the standard
  DDPM training objective: for a random timestep t, it constructs x_t from x_0
  using a linear beta schedule and trains the denoiser to predict the added
  Gaussian noise epsilon.
- DDPMDiffusionSampler1D implements the reverse diffusion process: starting from
  pure Gaussian noise x_T, it repeatedly estimates x_0 from the model-predicted
  epsilon, computes the DDPM posterior mean/variance, and samples x_{t-1} until
  reaching the final generated signal x_0.

Implementation idea:
- the diffusion process is uniform in signal space, not frequency-dependent
- the noise schedule is defined by linearly spaced betas between beta_1 and beta_T
- the denoiser receives tensors of shape (B, C, L) together with timestep indices t
- sampling uses the classical DDPM formulas q(x_{t-1} | x_t, x_0) and predicted-noise
  parameterization

In short, this file provides a plain 1D DDPM baseline: a UNet-like denoiser is trained
to predict Gaussian noise, and generation is performed by iteratively denoising from
white noise back to a signal.
'''

import torch
import torch.nn as nn
import torch.nn.functional as F


def extract(v: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    """
    Extract coefficients at batch timesteps t and reshape for broadcasting.

    Args:
        v: Tensor of shape (T,)
        t: Tensor of shape (B,)
        x_shape: target shape, typically (B, C, L)

    Returns:
        Tensor of shape (B, 1, 1, ..., 1) broadcastable to x_shape.
        For 1D signals this is (B, 1, 1).
    """
    if v.dim() != 1:
        raise ValueError(f"v must have shape (T,), got {tuple(v.shape)}")
    if t.dim() != 1:
        raise ValueError(f"t must have shape (B,), got {tuple(t.shape)}")
    if x_shape[0] != t.shape[0]:
        raise ValueError(
            f"Batch mismatch: x_shape[0]={x_shape[0]} but t has batch size {t.shape[0]}"
        )

    out = torch.gather(v, dim=0, index=t).float()
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))


class DDPMDiffusionTrainer1D(nn.Module):
    """
    Standard DDPM training objective for 1D signals.

    Input:
        x_0: (B, C, L)

    Output:
        per-element MSE loss tensor of shape (B, C, L)
    """

    def __init__(self, model: nn.Module, beta_1: float, beta_T: float, T: int) -> None:
        super().__init__()

        if T <= 0:
            raise ValueError(f"T must be > 0, got {T}")
        if beta_1 <= 0 or beta_T <= 0:
            raise ValueError(f"beta_1 and beta_T must be > 0, got {beta_1}, {beta_T}")
        if beta_T < beta_1:
            raise ValueError(f"beta_T must be >= beta_1, got {beta_T} < {beta_1}")

        self.model = model
        self.T = int(T)

        betas = torch.linspace(beta_1, beta_T, T, dtype=torch.float64)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_bar", alphas_bar)
        self.register_buffer("sqrt_alphas_bar", torch.sqrt(alphas_bar))
        self.register_buffer(
            "sqrt_one_minus_alphas_bar",
            torch.sqrt(1.0 - alphas_bar)
        )

    def forward(self, x_0: torch.Tensor) -> torch.Tensor:
        if x_0.dim() != 3:
            raise ValueError(f"x_0 must have shape (B, C, L), got {tuple(x_0.shape)}")

        B = x_0.shape[0]
        t = torch.randint(
            low=0,
            high=self.T,
            size=(B,),
            device=x_0.device,
            dtype=torch.long,
        )
        noise = torch.randn_like(x_0)

        x_t = (
            extract(self.sqrt_alphas_bar, t, x_0.shape) * x_0
            + extract(self.sqrt_one_minus_alphas_bar, t, x_0.shape) * noise
        )

        pred_noise = self.model(x_t, t)
        loss = F.mse_loss(pred_noise, noise, reduction="none")
        return loss


class DDPMDiffusionSampler1D(nn.Module):
    """
    Standard DDPM reverse sampler for 1D signals.

    Sampling starts from x_T ~ N(0, I) with shape (B, C, L).

    Args:
        model: denoiser predicting epsilon
        beta_1, beta_T: linear beta schedule endpoints
        T: number of diffusion steps
        signal_length: sequence length L
        channels: number of channels C
        clip_denoised: whether to clip predicted x_0 to [-1, 1]
    """

    def __init__(
        self,
        model: nn.Module,
        beta_1: float,
        beta_T: float,
        T: int,
        signal_length: int,
        channels: int = 1,
        clip_denoised: bool = True,
    ) -> None:
        super().__init__()

        if T <= 0:
            raise ValueError(f"T must be > 0, got {T}")
        if signal_length <= 1:
            raise ValueError(f"signal_length must be > 1, got {signal_length}")
        if channels <= 0:
            raise ValueError(f"channels must be > 0, got {channels}")
        if beta_1 <= 0 or beta_T <= 0:
            raise ValueError(f"beta_1 and beta_T must be > 0, got {beta_1}, {beta_T}")
        if beta_T < beta_1:
            raise ValueError(f"beta_T must be >= beta_1, got {beta_T} < {beta_1}")

        self.model = model
        self.T = int(T)
        self.signal_length = int(signal_length)
        self.channels = int(channels)
        self.clip_denoised = bool(clip_denoised)

        betas = torch.linspace(beta_1, beta_T, T, dtype=torch.float64)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        alphas_bar_prev = F.pad(alphas_bar, (1, 0), value=1.0)[:T]

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_bar", alphas_bar)
        self.register_buffer("alphas_bar_prev", alphas_bar_prev)

        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer("sqrt_alphas_bar", torch.sqrt(alphas_bar))
        self.register_buffer(
            "sqrt_one_minus_alphas_bar",
            torch.sqrt(1.0 - alphas_bar)
        )
        self.register_buffer(
            "sqrt_recip_alphas_bar",
            torch.sqrt(1.0 / alphas_bar)
        )
        self.register_buffer(
            "sqrt_recipm1_alphas_bar",
            torch.sqrt(1.0 / alphas_bar - 1.0)
        )

        # q(x_{t-1} | x_t, x_0)
        posterior_var = betas * (1.0 - alphas_bar_prev) / (1.0 - alphas_bar)
        posterior_log_var_clipped = torch.log(posterior_var.clamp(min=1e-20))

        posterior_mean_coef1 = (
            betas * torch.sqrt(alphas_bar_prev) / (1.0 - alphas_bar)
        )
        posterior_mean_coef2 = (
            (1.0 - alphas_bar_prev) * torch.sqrt(alphas) / (1.0 - alphas_bar)
        )

        self.register_buffer("posterior_var", posterior_var)
        self.register_buffer("posterior_log_var_clipped", posterior_log_var_clipped)
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)

    def predict_xstart_from_eps(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Reconstruct x_0 estimate from x_t and predicted epsilon.
        """
        return (
            extract(self.sqrt_recip_alphas_bar, t, x_t.shape) * x_t
            - extract(self.sqrt_recipm1_alphas_bar, t, x_t.shape) * eps
        )

    def q_mean_variance(
        self,
        x_0: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Mean and log-variance of q(x_{t-1} | x_t, x_0).
        """
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_0
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_log_var = extract(self.posterior_log_var_clipped, t, x_t.shape)
        return posterior_mean, posterior_log_var

    def p_mean_variance(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute reverse-process mean/logvar using model-predicted epsilon.
        """
        eps = self.model(x_t, t)
        x_0 = self.predict_xstart_from_eps(x_t, t, eps)

        if self.clip_denoised:
            x_0 = torch.clamp(x_0, -1.0, 1.0)

        model_mean, model_log_var = self.q_mean_variance(x_0, x_t, t)
        return model_mean, model_log_var, x_0

    @torch.no_grad()
    def sample_step(
        self,
        x_t: torch.Tensor,
        time_step: int,
    ) -> torch.Tensor:
        """
        One reverse diffusion step: x_t -> x_{t-1}
        """
        if time_step < 0 or time_step >= self.T:
            raise ValueError(f"time_step must be in [0, {self.T - 1}], got {time_step}")

        B = x_t.shape[0]
        t = torch.full(
            (B,),
            fill_value=time_step,
            device=x_t.device,
            dtype=torch.long,
        )

        mean, log_var, _ = self.p_mean_variance(x_t, t)

        if time_step > 0:
            noise = torch.randn_like(x_t)
            x_prev = mean + torch.exp(0.5 * log_var) * noise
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
                list of tensors [x_T, x_{T-1}, ..., x_0]
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        x_t = torch.randn(
            (batch_size, self.channels, self.signal_length),
            device=device,
        )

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

    B, C, L, T = 8, 1, 256, 200
    model = DummyModel()

    trainer = DDPMDiffusionTrainer1D(
        model=model,
        beta_1=1e-4,
        beta_T=2e-2,
        T=T,
    )
    sampler = DDPMDiffusionSampler1D(
        model=model,
        beta_1=1e-4,
        beta_T=2e-2,
        T=T,
        signal_length=L,
        channels=C,
    )

    x = torch.randn(B, C, L)
    loss = trainer(x)
    print("Trainer loss shape:", loss.shape)  # expected: (8, 1, 256)

    samples = sampler(batch_size=4, device=x.device)
    print("Sample shape:", samples.shape)     # expected: (4, 1, 256)