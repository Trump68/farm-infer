from __future__ import annotations

import math

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            diff_y = skip.shape[-2] - x.shape[-2]
            diff_x = skip.shape[-1] - x.shape[-1]
            x = nn.functional.pad(
                x,
                [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
            )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net producing a downsampled multi-channel style mask at stride s.

    Encoder applies `depth` pooling steps (stride 2^depth at bottleneck).
    Decoder upsamples to stride `downsample_factor` (s), not full resolution.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 5,
        base_channels: int = 64,
        depth: int = 4,
        downsample_factor: int = 4,
        separate_size_head: bool = True,
    ) -> None:
        super().__init__()
        if downsample_factor < 1 or (downsample_factor & (downsample_factor - 1)) != 0:
            raise ValueError("downsample_factor must be a power of 2")

        encoder_stride = 2**depth
        if downsample_factor > encoder_stride:
            raise ValueError(
                f"downsample_factor ({downsample_factor}) must be <= 2^depth ({encoder_stride})"
            )

        self.depth = depth
        self.downsample_factor = downsample_factor
        self.decoder_levels = int(math.log2(encoder_stride / downsample_factor))

        channels = [base_channels * (2**i) for i in range(depth + 1)]
        self.inc = DoubleConv(in_channels, channels[0])
        self.downs = nn.ModuleList(Down(channels[i], channels[i + 1]) for i in range(depth))

        self.ups = nn.ModuleList()
        for step in range(self.decoder_levels):
            level = depth - step - 1
            self.ups.append(Up(channels[level + 1], channels[level]))

        out_ch = channels[depth - self.decoder_levels]
        self.separate_size_head = separate_size_head
        if separate_size_head:
            self.head_biu = nn.Conv2d(out_ch, 4, kernel_size=1)  # F, B, I, U
            self.head_size = nn.Conv2d(out_ch, 1, kernel_size=1)
        else:
            self.head = nn.Conv2d(out_ch, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        x = self.inc(x)
        skips.append(x)
        for down in self.downs:
            x = down(x)
            skips.append(x)

        for step, up in enumerate(self.ups):
            skip_idx = self.depth - step - 1
            x = up(x, skips[skip_idx])

        if self.separate_size_head:
            biu = torch.sigmoid(self.head_biu(x))
            size = self.head_size(x).clamp(0.0, 1.0)
            return torch.cat([biu, size], dim=1)

        return torch.sigmoid(self.head(x))

    @property
    def output_stride(self) -> int:
        return self.downsample_factor


def build_model(cfg: dict) -> UNet:
    m = cfg["model"]
    return UNet(
        in_channels=m["in_channels"],
        out_channels=m["out_channels"],
        base_channels=m["base_channels"],
        depth=m["depth"],
        downsample_factor=m["downsample_factor"],
        separate_size_head=m.get("separate_size_head", True),
    )
