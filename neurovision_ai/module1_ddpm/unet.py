"""Time-conditioned UNet used by the DDPM module."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal timestep embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        scale = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -scale)
        emb = time.float()[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    """Residual convolution block with timestep conditioning."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = _group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = _group_norm(out_channels)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.res_conv = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = h + self.time_proj(time_emb)[:, :, None, None]
        h = self.norm2(self.conv2(self.act(h)))
        return self.act(h + self.res_conv(x))


class SelfAttention(nn.Module):
    """Multi-head self-attention over flattened spatial features."""

    def __init__(self, channels: int, heads: int = 8) -> None:
        super().__init__()
        self.norm = _group_norm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        residual = x
        tokens = self.norm(x).reshape(b, c, h * w).transpose(1, 2)
        attended, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        attended = attended.transpose(1, 2).reshape(b, c, h, w)
        return residual + attended


class DownBlock(nn.Module):
    """One residual block followed by 2x spatial downsampling."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.res = ResBlock(in_channels, out_channels, time_dim)
        self.down = nn.Conv2d(out_channels, out_channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.res(x, time_emb)
        skip = x
        x = self.down(x)
        return x, skip


class UpBlock(nn.Module):
    """One 2x upsampling block with an encoder skip connection."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
        self.res = ResBlock(out_channels + skip_channels, out_channels, time_dim)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.res(x, time_emb)


class UNet(nn.Module):
    """Full encoder-decoder UNet that predicts DDPM noise epsilon."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 4, 8),
        time_dim: int = 256,
    ) -> None:
        super().__init__()
        channels = [base_channels * mult for mult in channel_mults]
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.init_conv = nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1)

        down_specs = [(channels[0], channels[0])]
        down_specs.extend((channels[i - 1], channels[i]) for i in range(1, len(channels)))
        self.downs = nn.ModuleList([DownBlock(in_ch, out_ch, time_dim) for in_ch, out_ch in down_specs])

        mid_channels = channels[-1]
        self.mid1 = ResBlock(mid_channels, mid_channels, time_dim)
        self.attn1 = SelfAttention(mid_channels, heads=8)
        self.mid2 = ResBlock(mid_channels, mid_channels, time_dim)
        self.attn2 = SelfAttention(mid_channels, heads=8)

        reversed_channels = list(reversed(channels))
        up_blocks: list[UpBlock] = []
        in_ch = mid_channels
        for skip_ch in reversed_channels:
            out_ch = skip_ch
            up_blocks.append(UpBlock(in_ch, skip_ch, out_ch, time_dim))
            in_ch = out_ch
        self.ups = nn.ModuleList(up_blocks)

        self.final = nn.Sequential(
            ResBlock(channels[0], channels[0], time_dim),
            nn.Conv2d(channels[0], out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        time_emb = self.time_mlp(t)
        x = self.init_conv(x)

        skips: list[torch.Tensor] = []
        for down in self.downs:
            x, skip = down(x, time_emb)
            skips.append(skip)

        x = self.mid1(x, time_emb)
        x = self.attn1(x)
        x = self.mid2(x, time_emb)
        x = self.attn2(x)

        for up in self.ups:
            x = up(x, skips.pop(), time_emb)

        return self.final[1](self.final[0](x, time_emb))


if __name__ == "__main__":
    model = UNet()
    out = model(torch.randn(2, 1, 128, 128), torch.tensor([100, 200]))
    print(out.shape)
