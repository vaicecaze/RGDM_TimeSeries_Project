'''
Evaluate one or more checkpoints from a DDPM or RGDM run against real dataset samples and a DDPM baseline. The script can sample checkpoints directly, compute spectral/autocorrelation/diversity metrics, save plots and generated samples, and write ranked CSV/JSON summaries for model selection.

Typical usage:
- evaluate a run from a checkpoint directory:
  python eval_checkpoints_vs_ddpm.py --run_config CONFIG.json --run_ckpt_dir CKPT_DIR --ddpm_config DDPM_CONFIG.json --ddpm_ckpt DDPM_CKPT.pt --outdir OUTDIR
- evaluate specific checkpoints only:
  python eval_checkpoints_vs_ddpm.py --run_config CONFIG.json --run_ckpt_dir CKPT_DIR --run_steps 1000 2000 3000 --ddpm_config DDPM_CONFIG.json --ddpm_ckpt DDPM_CKPT.pt --outdir OUTDIR
- choose the RGDM backend explicitly when method="rgdm":
  add --rgdm_impl current   or   --rgdm_impl old

Main outputs:
- generated samples and previews for each evaluated checkpoint
- spectrum / autocorrelation / histogram plots
- per-checkpoint metrics JSON files
- summary.csv and summary_noncollapsed.csv for comparison and ranking
'''

import math
from typing import Optional, Sequence

import torch
from torch.utils.data import Dataset

from spectral_utils import idct_1d_batch, make_k_grid_1d, make_k_sq_1d


class _BaseSyntheticDataset(Dataset):
    """
    Common utilities for synthetic 1D datasets.

    Normalization modes:
        - "none"        : leave the signal untouched
        - "per_sample"  : center each channel and divide by max abs value
        - "standardize" : center each channel and divide by its std
        - "global_std"  : center each channel and divide by one dataset-wide std
                           estimated once at initialization time
    """

    def __init__(
        self,
        n_samples: int,
        length: int,
        channels: int,
        normalize: str = "none",
        return_metadata: bool = False,
        seed: int = 0,
        global_std_calibration_samples: int = 256,
    ) -> None:
        if n_samples <= 0:
            raise ValueError(f"n_samples must be > 0, got {n_samples}")
        if length <= 1:
            raise ValueError(f"length must be > 1, got {length}")
        if channels <= 0:
            raise ValueError(f"channels must be > 0, got {channels}")
        if normalize not in {"none", "per_sample", "standardize", "global_std"}:
            raise ValueError(
                "normalize must be one of "
                "{'none', 'per_sample', 'standardize', 'global_std'}, "
                f"got {normalize}"
            )
        if global_std_calibration_samples <= 0:
            raise ValueError(
                "global_std_calibration_samples must be > 0, got "
                f"{global_std_calibration_samples}"
            )

        self.n_samples = int(n_samples)
        self.length = int(length)
        self.channels = int(channels)
        self.normalize = str(normalize)
        self.return_metadata = bool(return_metadata)
        self.seed = int(seed)
        self.global_std_calibration_samples = int(global_std_calibration_samples)

        self._global_std = 1.0
        if self.normalize == "global_std":
            self._global_std = float(
                self._estimate_global_std(self.global_std_calibration_samples)
            )

    def __len__(self) -> int:
        return self.n_samples

    def _make_generator(self, idx: int, channel_id: int = 0, stream_id: int = 0) -> torch.Generator:
        """
        Deterministic per-sample/per-channel/per-stream generator.
        """
        gen = torch.Generator()
        gen.manual_seed(
            self.seed
            + idx * 10_000
            + channel_id * 1_000_000
            + stream_id * 100_000_000
        )
        return gen

    @staticmethod
    def _rand_uniform(
        gen: torch.Generator,
        low: float,
        high: float,
        shape: Optional[torch.Size] = None,
    ) -> torch.Tensor:
        if shape is None:
            shape = torch.Size([1])
        return torch.empty(shape, dtype=torch.float32).uniform_(low, high, generator=gen)

    def _make_raw_sample(self, idx: int) -> tuple[torch.Tensor, dict]:
        raise NotImplementedError

    def _estimate_global_std(self, n_calib: int) -> float:
        """
        Estimate one dataset-wide time-domain standard deviation from raw samples.

        We center each channel before accumulating variance so that a possible
        deterministic / stochastic DC component does not dominate the calibration.
        """
        total_sq = 0.0
        total_count = 0

        n_use = min(int(n_calib), self.n_samples)
        with torch.no_grad():
            for idx in range(n_use):
                x, _ = self._make_raw_sample(idx)  # (C, L), unnormalized
                x = x - x.mean(dim=-1, keepdim=True)
                total_sq += float((x ** 2).sum().item())
                total_count += int(x.numel())

        if total_count == 0:
            return 1.0
        std = math.sqrt(max(total_sq / total_count, 1e-12))
        return max(std, 1e-6)

    def _normalize_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize a tensor of shape (C, L) channelwise.
        """
        if self.normalize == "none":
            return x

        if self.normalize == "per_sample":
            x = x - x.mean(dim=-1, keepdim=True)
            scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            return x / scale

        if self.normalize == "standardize":
            x = x - x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-6)
            return x / std

        if self.normalize == "global_std":
            x = x - x.mean(dim=-1, keepdim=True)
            return x / max(self._global_std, 1e-6)

        raise RuntimeError(f"Unexpected normalize mode: {self.normalize}")

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= self.n_samples:
            raise IndexError(f"Index {idx} out of range for dataset of size {self.n_samples}")

        x, metadata = self._make_raw_sample(int(idx))
        x = self._normalize_tensor(x)

        if self.return_metadata:
            metadata = dict(metadata)
            metadata["index"] = int(idx)
            metadata["length"] = self.length
            metadata["channels"] = self.channels
            metadata["normalize"] = self.normalize
            if self.normalize == "global_std":
                metadata["global_std"] = float(self._global_std)
            return x, metadata

        return x


class SyntheticSineDataset(_BaseSyntheticDataset):
    """
    Synthetic multiscale 1D dataset built in real space.

    Each channel is a random combination of:
        - several sinusoids at different frequencies
        - an optional linear trend
        - an optional localized high-frequency burst
        - optional additive Gaussian noise

    This is a good generic multiscale dataset, but it is *not* especially aligned
    with RGDM assumptions because bursts, trends, sparse mixtures, and per-sample
    normalization can induce:
        - non-Gaussian DCT coefficients
        - strong mode coupling
        - sample-dependent spectral distortions

    It is kept for backward compatibility and for baseline experiments.
    """

    def __init__(
        self,
        n_samples: int = 50_000,
        length: int = 256,
        channels: int = 1,
        min_components: int = 2,
        max_components: int = 6,
        freq_low: float = 1.0,
        freq_high: float = 24.0,
        amplitude_low: float = 0.2,
        amplitude_high: float = 1.0,
        add_trend: bool = True,
        trend_scale: float = 0.3,
        add_burst: bool = True,
        burst_scale: float = 0.4,
        burst_freq_low: float = 16.0,
        burst_freq_high: float = 48.0,
        burst_width_low: float = 0.03,
        burst_width_high: float = 0.12,
        noise_std: float = 0.02,
        normalize: str = "per_sample",
        return_metadata: bool = False,
        seed: int = 0,
        global_std_calibration_samples: int = 256,
    ) -> None:
        if min_components <= 0:
            raise ValueError(f"min_components must be > 0, got {min_components}")
        if max_components < min_components:
            raise ValueError(
                "max_components must be >= min_components, got "
                f"{max_components} < {min_components}"
            )
        if freq_low <= 0 or freq_high <= 0:
            raise ValueError("Frequencies must be positive.")
        if freq_high < freq_low:
            raise ValueError(f"freq_high must be >= freq_low, got {freq_high} < {freq_low}")
        if amplitude_low <= 0 or amplitude_high <= 0:
            raise ValueError("Amplitudes must be positive.")
        if amplitude_high < amplitude_low:
            raise ValueError(
                "amplitude_high must be >= amplitude_low, got "
                f"{amplitude_high} < {amplitude_low}"
            )
        if burst_freq_low <= 0 or burst_freq_high <= 0:
            raise ValueError("Burst frequencies must be positive.")
        if burst_freq_high < burst_freq_low:
            raise ValueError(
                "burst_freq_high must be >= burst_freq_low, got "
                f"{burst_freq_high} < {burst_freq_low}"
            )
        if burst_width_low <= 0 or burst_width_high <= 0:
            raise ValueError("Burst widths must be positive.")
        if burst_width_high < burst_width_low:
            raise ValueError(
                "burst_width_high must be >= burst_width_low, got "
                f"{burst_width_high} < {burst_width_low}"
            )
        if noise_std < 0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")

        self.min_components = int(min_components)
        self.max_components = int(max_components)
        self.freq_low = float(freq_low)
        self.freq_high = float(freq_high)
        self.amplitude_low = float(amplitude_low)
        self.amplitude_high = float(amplitude_high)
        self.add_trend = bool(add_trend)
        self.trend_scale = float(trend_scale)
        self.add_burst = bool(add_burst)
        self.burst_scale = float(burst_scale)
        self.burst_freq_low = float(burst_freq_low)
        self.burst_freq_high = float(burst_freq_high)
        self.burst_width_low = float(burst_width_low)
        self.burst_width_high = float(burst_width_high)
        self.noise_std = float(noise_std)

        # Fixed time grid on [0, 1]
        self.t = torch.linspace(0.0, 1.0, int(length), dtype=torch.float32)

        super().__init__(
            n_samples=n_samples,
            length=length,
            channels=channels,
            normalize=normalize,
            return_metadata=return_metadata,
            seed=seed,
            global_std_calibration_samples=global_std_calibration_samples,
        )

    def _make_one_channel(self, idx: int, channel_id: int) -> tuple[torch.Tensor, dict]:
        gen = self._make_generator(idx, channel_id, stream_id=0)
        x = torch.zeros(self.length, dtype=torch.float32)

        n_comp = int(
            torch.randint(
                low=self.min_components,
                high=self.max_components + 1,
                size=(1,),
                generator=gen,
            ).item()
        )

        component_freqs = []
        component_amps = []
        component_phases = []

        for _ in range(n_comp):
            amp = float(self._rand_uniform(gen, self.amplitude_low, self.amplitude_high).item())
            freq = float(self._rand_uniform(gen, self.freq_low, self.freq_high).item())
            phase = float(self._rand_uniform(gen, 0.0, 2.0 * math.pi).item())

            x = x + amp * torch.sin(2.0 * math.pi * freq * self.t + phase)

            component_freqs.append(freq)
            component_amps.append(amp)
            component_phases.append(phase)

        trend_params = None
        if self.add_trend:
            slope = float(self._rand_uniform(gen, -1.0, 1.0).item())
            offset = float(self._rand_uniform(gen, -0.5, 0.5).item())
            x = x + self.trend_scale * (slope * (self.t - 0.5) + offset)
            trend_params = {"slope": slope, "offset": offset}

        burst_params = None
        if self.add_burst:
            center = float(self._rand_uniform(gen, 0.2, 0.8).item())
            width = float(self._rand_uniform(gen, self.burst_width_low, self.burst_width_high).item())
            burst_freq = float(self._rand_uniform(gen, self.burst_freq_low, self.burst_freq_high).item())

            env = torch.exp(-0.5 * ((self.t - center) / max(width, 1e-6)) ** 2)
            burst = self.burst_scale * env * torch.sin(2.0 * math.pi * burst_freq * self.t)
            x = x + burst

            burst_params = {
                "center": center,
                "width": width,
                "burst_freq": burst_freq,
            }

        if self.noise_std > 0.0:
            x = x + self.noise_std * torch.randn(self.length, generator=gen)

        metadata = {
            "n_components": n_comp,
            "component_freqs": component_freqs,
            "component_amps": component_amps,
            "component_phases": component_phases,
            "trend": trend_params,
            "burst": burst_params,
        }
        return x, metadata

    def _make_raw_sample(self, idx: int) -> tuple[torch.Tensor, dict]:
        channels = []
        meta_channels = []

        for channel_id in range(self.channels):
            x_ch, meta = self._make_one_channel(idx, channel_id)
            channels.append(x_ch)
            meta_channels.append(meta)

        x = torch.stack(channels, dim=0)  # (C, L)
        metadata = {
            "dataset_type": "synthetic_sines",
            "channel_metadata": meta_channels,
        }
        return x, metadata


def _resolve_shell_edges(length: int, shell_edges: Optional[Sequence[int]]) -> list[int]:
    """
    Resolve shell edges as a sorted list [0, ..., length].

    If shell_edges is None, use a default hierarchy that is intentionally denser
    around the typical energy-cutoff region observed in earlier sine experiments.
    """
    if shell_edges is None:
        default_edges = [0, 26, 38, 45, 48, 64, 96, length]
        edges = [e for e in default_edges if 0 <= e <= length]
    else:
        edges = [int(e) for e in shell_edges]

    if 0 not in edges:
        edges = [0] + edges
    if length not in edges:
        edges = edges + [length]

    edges = sorted(set(edges))

    if len(edges) < 2:
        raise ValueError(f"Need at least two shell edges, got {edges}")
    if edges[0] != 0 or edges[-1] != length:
        raise ValueError(f"Shell edges must start at 0 and end at {length}, got {edges}")
    if any(edges[i + 1] <= edges[i] for i in range(len(edges) - 1)):
        raise ValueError(f"Shell edges must be strictly increasing, got {edges}")

    return edges


class SyntheticRGFieldDataset(_BaseSyntheticDataset):
    """
    RG-friendly spectral-first dataset.

    Construction:
        1. Sample DCT coefficients directly
        2. Make them approximately independent Gaussian modes
        3. Impose a target spectral variance law
               Var[x_hat_k] = v / (k^2 + m^2)
           or
               Var[x_hat_k] = v / (k^2 + m^2)^(p/2)
        4. Inverse DCT to obtain the signal in real space

    This is the cleanest sanity-check dataset for RGDM because it matches the
    Gaussian fixed-point intuition much better than the original sine mixture.

    Optional mild departures from the strict Gaussian fixed-point regime:
        - shell_random_scale > 0    : shellwise log-normal energy jitter
        - low_rank_scale > 0        : add weak low-rank spectral correlations
        - signal_noise_std > 0      : add small observation noise in real space

    Recommended normalization for RG experiments:
        normalize="global_std" or normalize="none"
    """

    def __init__(
        self,
        n_samples: int = 50_000,
        length: int = 256,
        channels: int = 1,
        variance_scale: float = 1.0,
        mass: float = 0.08,
        profile_exponent: float = 2.0,
        remove_dc: bool = True,
        shell_edges: Optional[Sequence[int]] = None,
        shell_random_scale: float = 0.0,
        low_rank_scale: float = 0.0,
        signal_noise_std: float = 0.0,
        normalize: str = "global_std",
        return_metadata: bool = False,
        seed: int = 0,
        global_std_calibration_samples: int = 256,
    ) -> None:
        if variance_scale <= 0:
            raise ValueError(f"variance_scale must be > 0, got {variance_scale}")
        if mass <= 0:
            raise ValueError(f"mass must be > 0, got {mass}")
        if profile_exponent <= 0:
            raise ValueError(f"profile_exponent must be > 0, got {profile_exponent}")
        if shell_random_scale < 0:
            raise ValueError(f"shell_random_scale must be >= 0, got {shell_random_scale}")
        if low_rank_scale < 0:
            raise ValueError(f"low_rank_scale must be >= 0, got {low_rank_scale}")
        if signal_noise_std < 0:
            raise ValueError(f"signal_noise_std must be >= 0, got {signal_noise_std}")

        self.variance_scale = float(variance_scale)
        self.mass = float(mass)
        self.profile_exponent = float(profile_exponent)
        self.remove_dc = bool(remove_dc)
        self.shell_random_scale = float(shell_random_scale)
        self.low_rank_scale = float(low_rank_scale)
        self.signal_noise_std = float(signal_noise_std)

        k = make_k_grid_1d(int(length)).float().view(-1)
        k_sq = make_k_sq_1d(int(length)).float().view(-1)
        self.k = k
        self.k_sq = k_sq

        denom = (k_sq + self.mass ** 2).clamp(min=1e-12)
        self.base_variance = self.variance_scale / (denom ** (0.5 * self.profile_exponent))
        if self.remove_dc:
            self.base_variance[0] = 0.0

        self.shell_edges = _resolve_shell_edges(int(length), shell_edges)

        # Fixed low-rank pattern used only if low_rank_scale > 0.
        pattern_gen = torch.Generator().manual_seed(int(seed) + 777_777)
        low_rank_pattern = torch.randn(int(length), generator=pattern_gen, dtype=torch.float32)
        low_rank_pattern = low_rank_pattern - low_rank_pattern.mean()
        low_rank_pattern = low_rank_pattern / low_rank_pattern.std(unbiased=False).clamp(min=1e-6)
        if self.remove_dc:
            low_rank_pattern[0] = 0.0
        self.low_rank_pattern = low_rank_pattern

        super().__init__(
            n_samples=n_samples,
            length=length,
            channels=channels,
            normalize=normalize,
            return_metadata=return_metadata,
            seed=seed,
            global_std_calibration_samples=global_std_calibration_samples,
        )

    def _sample_one_channel(self, idx: int, channel_id: int) -> tuple[torch.Tensor, dict]:
        gen = self._make_generator(idx, channel_id, stream_id=0)

        z = torch.randn(self.length, generator=gen, dtype=torch.float32)
        coeff = torch.sqrt(self.base_variance.clamp(min=0.0)) * z

        shell_scales = []
        if self.shell_random_scale > 0.0:
            for shell_id in range(len(self.shell_edges) - 1):
                lo = self.shell_edges[shell_id]
                hi = self.shell_edges[shell_id + 1]
                log_scale = float(torch.randn(1, generator=gen).item()) * self.shell_random_scale
                scale = math.exp(log_scale)
                coeff[lo:hi] = coeff[lo:hi] * scale
                shell_scales.append(scale)
        else:
            shell_scales = [1.0 for _ in range(len(self.shell_edges) - 1)]

        low_rank_latent = 0.0
        if self.low_rank_scale > 0.0:
            low_rank_latent = float(torch.randn(1, generator=gen).item())
            coeff = coeff + self.low_rank_scale * low_rank_latent * torch.sqrt(
                self.base_variance.clamp(min=0.0)
            ) * self.low_rank_pattern

        if self.remove_dc:
            coeff[0] = 0.0

        x = idct_1d_batch(coeff.view(1, 1, -1))[0, 0]

        if self.signal_noise_std > 0.0:
            x = x + self.signal_noise_std * torch.randn(self.length, generator=gen, dtype=torch.float32)

        metadata = {
            "shell_scales": shell_scales,
            "low_rank_latent": low_rank_latent,
            "spectral_profile": "fixed_point",
            "variance_scale": self.variance_scale,
            "mass": self.mass,
            "profile_exponent": self.profile_exponent,
        }
        return x, metadata

    def _make_raw_sample(self, idx: int) -> tuple[torch.Tensor, dict]:
        channels = []
        meta_channels = []
        for channel_id in range(self.channels):
            x_ch, meta = self._sample_one_channel(idx, channel_id)
            channels.append(x_ch)
            meta_channels.append(meta)

        x = torch.stack(channels, dim=0)
        metadata = {
            "dataset_type": "synthetic_rg_field",
            "remove_dc": self.remove_dc,
            "shell_edges": list(self.shell_edges),
            "channel_metadata": meta_channels,
        }
        return x, metadata


class SyntheticHierarchicalRGFieldDataset(_BaseSyntheticDataset):
    """
    Hierarchical RG-friendly spectral-first dataset.

    This dataset starts from the same fixed-point spectral law as
    SyntheticRGFieldDataset but adds controlled coarse-to-fine dependence.

    Shell generation logic:
        - modes are generated shell by shell
        - shell s is conditionally Gaussian given shells < s
        - both the shell mean and the shell variance are weak functions of the
          already visible lower modes

    This creates a nontrivial multiscale dependency while staying much closer to
    the RG picture than the original sine+burst dataset.

    Default shell edges intentionally concentrate around the typical 50-95% energy
    region observed in earlier experiments:
        [0, 26, 38, 45, 48, 64, 96, L]

    Recommended normalization for RG experiments:
        normalize="global_std" or normalize="none"
    """

    def __init__(
        self,
        n_samples: int = 50_000,
        length: int = 256,
        channels: int = 1,
        variance_scale: float = 1.0,
        mass: float = 0.08,
        profile_exponent: float = 2.0,
        remove_dc: bool = True,
        shell_edges: Optional[Sequence[int]] = None,
        shell_gain_scale: float = 0.20,
        shell_mean_scale: float = 0.10,
        cross_shell_correlation_scale: float = 0.05,
        global_amplitude_jitter: float = 0.0,
        signal_noise_std: float = 0.0,
        normalize: str = "global_std",
        return_metadata: bool = False,
        seed: int = 0,
        global_std_calibration_samples: int = 256,
    ) -> None:
        if variance_scale <= 0:
            raise ValueError(f"variance_scale must be > 0, got {variance_scale}")
        if mass <= 0:
            raise ValueError(f"mass must be > 0, got {mass}")
        if profile_exponent <= 0:
            raise ValueError(f"profile_exponent must be > 0, got {profile_exponent}")
        if shell_gain_scale < 0:
            raise ValueError(f"shell_gain_scale must be >= 0, got {shell_gain_scale}")
        if shell_mean_scale < 0:
            raise ValueError(f"shell_mean_scale must be >= 0, got {shell_mean_scale}")
        if cross_shell_correlation_scale < 0:
            raise ValueError(
                "cross_shell_correlation_scale must be >= 0, got "
                f"{cross_shell_correlation_scale}"
            )
        if global_amplitude_jitter < 0:
            raise ValueError(
                f"global_amplitude_jitter must be >= 0, got {global_amplitude_jitter}"
            )
        if signal_noise_std < 0:
            raise ValueError(f"signal_noise_std must be >= 0, got {signal_noise_std}")

        self.variance_scale = float(variance_scale)
        self.mass = float(mass)
        self.profile_exponent = float(profile_exponent)
        self.remove_dc = bool(remove_dc)
        self.shell_gain_scale = float(shell_gain_scale)
        self.shell_mean_scale = float(shell_mean_scale)
        self.cross_shell_correlation_scale = float(cross_shell_correlation_scale)
        self.global_amplitude_jitter = float(global_amplitude_jitter)
        self.signal_noise_std = float(signal_noise_std)

        k = make_k_grid_1d(int(length)).float().view(-1)
        k_sq = make_k_sq_1d(int(length)).float().view(-1)
        self.k = k
        self.k_sq = k_sq

        denom = (k_sq + self.mass ** 2).clamp(min=1e-12)
        self.base_variance = self.variance_scale / (denom ** (0.5 * self.profile_exponent))
        if self.remove_dc:
            self.base_variance[0] = 0.0

        self.shell_edges = _resolve_shell_edges(int(length), shell_edges)
        self.n_shells = len(self.shell_edges) - 1

        # each shell receives a deterministic pattern so that
        # lower shells can induce structured means / correlations in higher shells.
        self.shell_patterns = []
        self.shell_patterns_cross = []
        pattern_seed = int(seed) + 1_357_911
        for shell_id in range(self.n_shells):
            lo = self.shell_edges[shell_id]
            hi = self.shell_edges[shell_id + 1]
            size = hi - lo

            gen_a = torch.Generator().manual_seed(pattern_seed + 10_000 * shell_id + 17)
            gen_b = torch.Generator().manual_seed(pattern_seed + 10_000 * shell_id + 53)

            pat_a = torch.randn(size, generator=gen_a, dtype=torch.float32)
            pat_b = torch.randn(size, generator=gen_b, dtype=torch.float32)

            pat_a = pat_a - pat_a.mean()
            pat_b = pat_b - pat_b.mean()

            std_a = pat_a.std(unbiased=False).clamp(min=1e-6)
            std_b = pat_b.std(unbiased=False).clamp(min=1e-6)

            pat_a = pat_a / std_a
            pat_b = pat_b / std_b

            if self.remove_dc and lo == 0 and size > 0:
                pat_a[0] = 0.0
                pat_b[0] = 0.0

            self.shell_patterns.append(pat_a)
            self.shell_patterns_cross.append(pat_b)

        super().__init__(
            n_samples=n_samples,
            length=length,
            channels=channels,
            normalize=normalize,
            return_metadata=return_metadata,
            seed=seed,
            global_std_calibration_samples=global_std_calibration_samples,
        )

    def _sample_one_channel(self, idx: int, channel_id: int) -> tuple[torch.Tensor, dict]:
        gen = self._make_generator(idx, channel_id, stream_id=0)

        coeff = torch.zeros(self.length, dtype=torch.float32)

        if self.global_amplitude_jitter > 0.0:
            global_scale = math.exp(
                float(torch.randn(1, generator=gen).item()) * self.global_amplitude_jitter
            )
        else:
            global_scale = 1.0

        shell_metadata = []

        for shell_id in range(self.n_shells):
            lo = self.shell_edges[shell_id]
            hi = self.shell_edges[shell_id + 1]
            size = hi - lo

            var_shell = self.base_variance[lo:hi]
            std_shell = torch.sqrt(var_shell.clamp(min=0.0))

            z = torch.randn(size, generator=gen, dtype=torch.float32)

            if shell_id == 0:
                gain = 1.0
                mean_scalar = 0.0
                cross_scalar = 0.0
                coeff_shell = global_scale * std_shell * z
            else:
                visible = coeff[:lo]
                visible_var = self.base_variance[:lo].clamp(min=1e-8)
                visible_std = torch.sqrt(visible_var)

                visible_whitened = visible / visible_std
                feat_mean = float(visible_whitened.mean().item())
                feat_energy = float((visible_whitened.pow(2).mean() - 1.0).item())

                # Extra feature emphasizing the coarsest visible modes.
                n_coarse = max(1, lo // 4)
                coarse_feat = float(visible_whitened[:n_coarse].mean().item())

                gain_feature = math.tanh(0.75 * feat_energy + 0.25 * coarse_feat)
                gain = math.exp(self.shell_gain_scale * gain_feature)

                mean_feature = math.tanh(feat_mean + 0.5 * coarse_feat)
                mean_scalar = self.shell_mean_scale * mean_feature

                if self.cross_shell_correlation_scale > 0.0:
                    prev_lo = self.shell_edges[shell_id - 1]
                    prev_hi = self.shell_edges[shell_id]
                    prev_shell = coeff[prev_lo:prev_hi]
                    prev_shell_std = torch.sqrt(
                        self.base_variance[prev_lo:prev_hi].clamp(min=1e-8)
                    )
                    prev_feature = float((prev_shell / prev_shell_std).mean().item())
                    cross_scalar = self.cross_shell_correlation_scale * math.tanh(prev_feature)
                else:
                    cross_scalar = 0.0

                coeff_shell = (
                    global_scale * gain * std_shell * z
                    + mean_scalar * std_shell * self.shell_patterns[shell_id]
                    + cross_scalar * std_shell * self.shell_patterns_cross[shell_id]
                )

            coeff[lo:hi] = coeff_shell

            shell_metadata.append(
                {
                    "shell_id": shell_id,
                    "lo": lo,
                    "hi": hi,
                    "gain": float(gain),
                    "mean_scalar": float(mean_scalar),
                    "cross_scalar": float(cross_scalar),
                }
            )

        if self.remove_dc:
            coeff[0] = 0.0

        x = idct_1d_batch(coeff.view(1, 1, -1))[0, 0]

        if self.signal_noise_std > 0.0:
            x = x + self.signal_noise_std * torch.randn(self.length, generator=gen, dtype=torch.float32)

        metadata = {
            "global_scale": float(global_scale),
            "spectral_profile": "hierarchical_fixed_point",
            "variance_scale": self.variance_scale,
            "mass": self.mass,
            "profile_exponent": self.profile_exponent,
            "shell_metadata": shell_metadata,
        }
        return x, metadata

    def _make_raw_sample(self, idx: int) -> tuple[torch.Tensor, dict]:
        channels = []
        meta_channels = []
        for channel_id in range(self.channels):
            x_ch, meta = self._sample_one_channel(idx, channel_id)
            channels.append(x_ch)
            meta_channels.append(meta)

        x = torch.stack(channels, dim=0)
        metadata = {
            "dataset_type": "synthetic_rg_hierarchical",
            "remove_dc": self.remove_dc,
            "shell_edges": list(self.shell_edges),
            "channel_metadata": meta_channels,
        }
        return x, metadata


import inspect


def _filter_kwargs_for_class(cls, kwargs: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def get_timeseries_dataset(dataset_key: str, **kwargs) -> Dataset:
    """
    Factory function for 1D datasets.

    Supported keys:
        - "synthetic_sines"
        - "synthetic_rg_field"
        - "synthetic_rg_gaussian"       (alias)
        - "synthetic_rg_hierarchical"
        - "synthetic_rg_hierarchy"      (alias)

    Convenience:
        If kwargs contains "signal_length" but not "length", it is remapped
        automatically for compatibility with existing JSON config files.
    """
    if "signal_length" in kwargs and "length" not in kwargs:
        kwargs["length"] = kwargs.pop("signal_length")

    if dataset_key == "synthetic_sines":
        return SyntheticSineDataset(**_filter_kwargs_for_class(SyntheticSineDataset, kwargs))

    if dataset_key in {"synthetic_rg_field", "synthetic_rg_gaussian"}:
        return SyntheticRGFieldDataset(**_filter_kwargs_for_class(SyntheticRGFieldDataset, kwargs))

    if dataset_key in {"synthetic_rg_hierarchical", "synthetic_rg_hierarchy"}:
        return SyntheticHierarchicalRGFieldDataset(
            **_filter_kwargs_for_class(SyntheticHierarchicalRGFieldDataset, kwargs)
        )

    raise ValueError(f"Unknown dataset_key: {dataset_key}")

if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Smoke tests
    # ------------------------------------------------------------------

    ds_sines = SyntheticSineDataset(
        n_samples=8,
        length=256,
        channels=1,
        seed=123,
        return_metadata=True,
    )
    x_sine, meta_sine = ds_sines[0]
    print("[sines] sample shape:", x_sine.shape)
    print("[sines] metadata keys:", meta_sine.keys())

    ds_rg = SyntheticRGFieldDataset(
        n_samples=8,
        length=256,
        channels=1,
        variance_scale=1.0,
        mass=0.08,
        profile_exponent=2.0,
        normalize="global_std",
        seed=123,
        return_metadata=True,
    )
    x_rg, meta_rg = ds_rg[0]
    print("[rg_field] sample shape:", x_rg.shape)
    print("[rg_field] dataset type:", meta_rg["dataset_type"])
    print("[rg_field] shell edges :", meta_rg["shell_edges"])

    ds_hier = SyntheticHierarchicalRGFieldDataset(
        n_samples=8,
        length=256,
        channels=1,
        variance_scale=1.0,
        mass=0.08,
        profile_exponent=2.0,
        shell_gain_scale=0.20,
        shell_mean_scale=0.10,
        cross_shell_correlation_scale=0.05,
        normalize="global_std",
        seed=123,
        return_metadata=True,
    )
    x_hier, meta_hier = ds_hier[0]
    print("[rg_hierarchical] sample shape:", x_hier.shape)
    print("[rg_hierarchical] dataset type:", meta_hier["dataset_type"])
    print("[rg_hierarchical] shell edges :", meta_hier["shell_edges"])

    loader = torch.utils.data.DataLoader(ds_hier, batch_size=4, shuffle=True)
    xb, mb = next(iter(loader))
    print("[rg_hierarchical] batch shape:", xb.shape)