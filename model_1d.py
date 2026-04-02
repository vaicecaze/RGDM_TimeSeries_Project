'''
1D UNet architecture used as the denoising network for DDPM and RGDM time-series experiments.

This file defines:
- sinusoidal timestep embeddings
- residual blocks with timestep conditioning
- optional self-attention over the sequence dimension
- downsampling / upsampling blocks
- the full UNet1D model

Typical use:
- import the model in training / sampling scripts:
    from model_1d import UNet1D
- build a denoiser with the diffusion horizon T and the desired architecture:
    model = UNet1D(
        T=200,
        in_channels=1,
        out_channels=1,
        ch=64,
        ch_mult=(1, 2, 2),
        attn=(),
        num_res_blocks=2,
        dropout=0.1,
    )
- call it on inputs of shape (B, C, L) and timesteps of shape (B,):
    y = model(x, t)

Important:
- input/output tensors must have shape (batch, channels, length)
- t must contain integer diffusion steps in [0, T-1]
- for cleaner skip connections, prefer signal lengths divisible by 2^(number of downsampling levels)

The file can also be run directly to perform a small smoke test.
'''

import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import init


def _valid_num_groups(num_channels: int, max_groups: int = 32) -> int:
    """
    Return a GroupNorm group count that divides num_channels.
    """
    max_groups = min(max_groups, num_channels)
    for g in range(max_groups, 0, -1):
        if num_channels % g == 0:
            return g
    return 1


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class TimeEmbedding(nn.Module):
    """
    Standard sinusoidal timestep embedding followed by an MLP.

    Input:
        t: (B,) integer timesteps in [0, T-1]

    Output:
        temb: (B, dim)
    """

    def __init__(self, T: int, d_model: int, dim: int) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even, got {d_model}")
        if T <= 0:
            raise ValueError(f"T must be > 0, got {T}")

        emb = torch.arange(0, d_model, step=2, dtype=torch.float32) / d_model
        emb = torch.exp(-emb * math.log(10000.0))
        pos = torch.arange(T, dtype=torch.float32)
        emb = pos[:, None] * emb[None, :]
        emb = torch.stack([torch.sin(emb), torch.cos(emb)], dim=-1).reshape(T, d_model)

        self.timembedding = nn.Sequential(
            nn.Embedding.from_pretrained(emb, freeze=True),
            nn.Linear(d_model, dim),
            Swish(),
            nn.Linear(dim, dim),
        )
        self.initialize()

    def initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                init.xavier_uniform_(module.weight)
                init.zeros_(module.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.timembedding(t)


class DownSample1D(nn.Module):
    """
    Strided 1D convolution for downsampling by factor 2.
    """

    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.main = nn.Conv1d(in_ch, in_ch, kernel_size=3, stride=2, padding=1)
        init.xavier_uniform_(self.main.weight)
        init.zeros_(self.main.bias)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        del temb
        return self.main(x)


class UpSample1D(nn.Module):
    """
    Nearest-neighbor upsampling by factor 2 followed by a 1D convolution.
    """

    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.main = nn.Conv1d(in_ch, in_ch, kernel_size=3, stride=1, padding=1)
        init.xavier_uniform_(self.main.weight)
        init.zeros_(self.main.bias)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        del temb
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.main(x)


class AttnBlock1D(nn.Module):
    """
    Self-attention over the sequence dimension.

    Input/Output:
        x: (B, C, L)
    """

    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.group_norm = nn.GroupNorm(_valid_num_groups(in_ch), in_ch)
        self.proj_q = nn.Conv1d(in_ch, in_ch, kernel_size=1)
        self.proj_k = nn.Conv1d(in_ch, in_ch, kernel_size=1)
        self.proj_v = nn.Conv1d(in_ch, in_ch, kernel_size=1)
        self.proj = nn.Conv1d(in_ch, in_ch, kernel_size=1)
        self.initialize()

    def initialize(self) -> None:
        for module in [self.proj_q, self.proj_k, self.proj_v, self.proj]:
            init.xavier_uniform_(module.weight)
            init.zeros_(module.bias)
        init.xavier_uniform_(self.proj.weight, gain=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        h = self.group_norm(x)

        q = self.proj_q(h).permute(0, 2, 1)  # (B, L, C)
        k = self.proj_k(h)                   # (B, C, L)
        w = torch.bmm(q, k) * (C ** -0.5)    # (B, L, L)
        w = F.softmax(w, dim=-1)

        v = self.proj_v(h).permute(0, 2, 1)  # (B, L, C)
        h = torch.bmm(w, v).permute(0, 2, 1) # (B, C, L)
        h = self.proj(h)

        return x + h


class ResBlock1D(nn.Module):
    """
    Residual block with timestep conditioning and optional self-attention.

    Input:
        x:    (B, in_ch, L)
        temb: (B, tdim)

    Output:
        y:    (B, out_ch, L)
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        tdim: int,
        dropout: float,
        attn: bool = False,
    ) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.GroupNorm(_valid_num_groups(in_ch), in_ch),
            Swish(),
            nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
        )
        self.temb_proj = nn.Sequential(
            Swish(),
            nn.Linear(tdim, out_ch),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(_valid_num_groups(out_ch), out_ch),
            Swish(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
        )
        self.shortcut = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.attn = AttnBlock1D(out_ch) if attn else nn.Identity()
        self.initialize()

    def initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                init.xavier_uniform_(module.weight)
                init.zeros_(module.bias)
        # Small init on last conv in residual branch, as in many diffusion UNets
        init.xavier_uniform_(self.block2[-1].weight, gain=1e-5)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        h = h + self.temb_proj(temb)[:, :, None]
        h = self.block2(h)
        h = h + self.shortcut(x)
        h = self.attn(h)
        return h


class UNet1D(nn.Module):
    """
    1D UNet for diffusion on time series.

    Input:
        x: (B, in_channels, L)
        t: (B,)

    Output:
        y: (B, out_channels, L)

    Notes:
    - For clean skip-connection behavior, prefer signal lengths divisible by 2^(#downs).
    - 'attn' should contain level indices where attention is enabled, e.g. attn=(1,).
    """

    def __init__(
        self,
        T: int,
        in_channels: int = 1,
        out_channels: int = 1,
        ch: int = 64,
        ch_mult: Sequence[int] = (1, 2, 2),
        attn: Sequence[int] = (),
        num_res_blocks: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if T <= 0:
            raise ValueError(f"T must be > 0, got {T}")
        if in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {in_channels}")
        if out_channels <= 0:
            raise ValueError(f"out_channels must be > 0, got {out_channels}")
        if ch <= 0:
            raise ValueError(f"ch must be > 0, got {ch}")
        if num_res_blocks <= 0:
            raise ValueError(f"num_res_blocks must be > 0, got {num_res_blocks}")
        if len(ch_mult) == 0:
            raise ValueError("ch_mult must not be empty")

        tdim = ch * 4
        attn = set(attn)

        self.time_embedding = TimeEmbedding(T, ch, tdim)

        self.head = nn.Conv1d(in_channels, ch, kernel_size=3, stride=1, padding=1)
        init.xavier_uniform_(self.head.weight)
        init.zeros_(self.head.bias)

        self.downblocks = nn.ModuleList()
        chs = [ch]
        now_ch = ch

        # Down path
        for level, mult in enumerate(ch_mult):
            out_ch = ch * mult
            for _ in range(num_res_blocks):
                block = ResBlock1D(
                    in_ch=now_ch,
                    out_ch=out_ch,
                    tdim=tdim,
                    dropout=dropout,
                    attn=(level in attn),
                )
                self.downblocks.append(block)
                now_ch = out_ch
                chs.append(now_ch)
            if level != len(ch_mult) - 1:
                down = DownSample1D(now_ch)
                self.downblocks.append(down)
                chs.append(now_ch)

        # Middle
        self.middleblocks = nn.ModuleList([
            ResBlock1D(now_ch, now_ch, tdim, dropout, attn=True),
            ResBlock1D(now_ch, now_ch, tdim, dropout, attn=False),
        ])

        # Up path
        self.upblocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            out_ch = ch * mult
            for _ in range(num_res_blocks + 1):
                skip_ch = chs.pop()
                block = ResBlock1D(
                    in_ch=now_ch + skip_ch,
                    out_ch=out_ch,
                    tdim=tdim,
                    dropout=dropout,
                    attn=(level in attn),
                )
                self.upblocks.append(block)
                now_ch = out_ch
            if level != 0:
                up = UpSample1D(now_ch)
                self.upblocks.append(up)

        if len(chs) != 0:
            raise RuntimeError(f"Internal channel stack not fully consumed: remaining {len(chs)}")

        self.tail = nn.Sequential(
            nn.GroupNorm(_valid_num_groups(now_ch), now_ch),
            Swish(),
            nn.Conv1d(now_ch, out_channels, kernel_size=3, stride=1, padding=1),
        )
        init.xavier_uniform_(self.tail[-1].weight, gain=1e-5)
        init.zeros_(self.tail[-1].bias)

    @staticmethod
    def _match_length(h: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """
        Make sequence length of h match ref along the last dimension.
        This protects against off-by-one issues from repeated down/up-sampling.
        """
        target_len = ref.shape[-1]
        cur_len = h.shape[-1]
        if cur_len == target_len:
            return h
        if cur_len > target_len:
            return h[..., :target_len]
        pad = target_len - cur_len
        return F.pad(h, (0, pad))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"x must have shape (B, C, L), got {tuple(x.shape)}")
        if t.dim() != 1:
            raise ValueError(f"t must have shape (B,), got {tuple(t.shape)}")
        if x.shape[0] != t.shape[0]:
            raise ValueError(f"Batch mismatch: x has {x.shape[0]}, t has {t.shape[0]}")

        temb = self.time_embedding(t)

        h = self.head(x)
        hs = [h]

        for layer in self.downblocks:
            h = layer(h, temb)
            hs.append(h)

        for layer in self.middleblocks:
            h = layer(h, temb)

        for layer in self.upblocks:
            if isinstance(layer, ResBlock1D):
                skip = hs.pop()
                h = self._match_length(h, skip)
                h = torch.cat([h, skip], dim=1)
            h = layer(h, temb)

        h = self._match_length(h, x)
        h = self.tail(h)
        return h


if __name__ == "__main__":
    # Smoke test
    T = 200
    B = 8
    C = 1
    L = 256

    model = UNet1D(
        T=T,
        in_channels=C,
        out_channels=C,
        ch=64,
        ch_mult=(1, 2, 2),
        attn=(),
        num_res_blocks=2,
        dropout=0.1,
    )

    x = torch.randn(B, C, L)
    t = torch.randint(0, T, (B,))
    y = model(x, t)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape)
    assert y.shape == x.shape
    print("Smoke test passed.")