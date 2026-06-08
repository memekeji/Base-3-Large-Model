import torch
import torch.nn as nn
import torch.nn.functional as F
from ..ternary.layers import TernaryConv2d, TernaryGroupNorm, TernarySiLU
from typing import Tuple
from dataclasses import dataclass

def _group_channels(channels: int, max_groups: int = 32) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if g <= max_groups and channels % g == 0:
            return g
    return 1


@dataclass
class VAEOutput:
    mean: torch.Tensor; logvar: torch.Tensor
    sample: torch.Tensor = None

class TernaryResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_groups=32):
        super().__init__()
        g = _group_channels(in_ch, num_groups)
        self.norm1 = TernaryGroupNorm(g, in_ch)
        self.conv1 = TernaryConv2d(in_ch, out_ch, 3, padding=1)
        g2 = _group_channels(out_ch, num_groups)
        self.norm2 = TernaryGroupNorm(g2, out_ch)
        self.conv2 = TernaryConv2d(out_ch, out_ch, 3, padding=1)
        self.skip = TernaryConv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = F.silu(self.norm1(x))
        h = self.conv1(h)
        h = F.silu(self.norm2(h))
        h = self.conv2(h)
        return h + self.skip(x)


class TernaryVAE(nn.Module):
    def __init__(self, in_channels=3, latent_channels=4, base_channels=64, ch_mult=(1,2,4,4)):
        super().__init__()
        self.latent_channels = latent_channels
        self.encoder = nn.ModuleList()
        ch = base_channels
        self.encoder.append(TernaryConv2d(in_channels, ch, 3, padding=1))
        for mult in ch_mult:
            out_ch = base_channels * mult
            self.encoder.append(TernaryResBlock(ch, out_ch))
            self.encoder.append(TernaryConv2d(out_ch, out_ch, 3, stride=2, padding=1))
            ch = out_ch
        self.encoder.append(TernaryResBlock(ch, ch))
        self.encoder.append(TernaryGroupNorm(_group_channels(ch), ch))
        self.mean_conv = TernaryConv2d(ch, latent_channels, 3, padding=1)
        self.logvar_conv = TernaryConv2d(ch, latent_channels, 3, padding=1)

        self.decoder_input = TernaryConv2d(latent_channels, ch, 3, padding=1)
        self.decoder = nn.ModuleList()
        for mult in reversed(ch_mult):
            out_ch = base_channels * mult
            self.decoder.append(TernaryResBlock(ch, out_ch))
            self.decoder.append(nn.Upsample(scale_factor=2, mode='nearest'))
            self.decoder.append(TernaryConv2d(out_ch, out_ch, 3, padding=1))
            ch = out_ch
        self.decoder.append(TernaryResBlock(ch, ch))
        self.decoder.append(TernaryGroupNorm(_group_channels(ch), ch))
        self.out_conv = TernaryConv2d(ch, in_channels, 3, padding=1)

    def encode(self, x):
        for layer in self.encoder:
            if isinstance(layer, TernaryResBlock) and x.shape[1] != layer.conv1.weight_data.shape[1]:
                x = x[:, :layer.conv1.weight_data.shape[1]]
            x = layer(x)
            if hasattr(layer, 'stride') and getattr(layer, 'stride', 1) > 1:
                pass
        x = F.silu(x)
        mean = self.mean_conv(x)
        logvar = self.logvar_conv(x)
        return mean, logvar

    def sample(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def decode(self, z):
        x = self.decoder_input(z)
        for layer in self.decoder:
            if isinstance(layer, TernaryResBlock) and x.shape[1] != layer.conv1.weight_data.shape[1]:
                x = x[:, :layer.conv1.weight_data.shape[1]]
            x = layer(x)
        x = F.silu(x)
        return self.out_conv(x)

    def decode_video(self, z):
        B, T, C, H, W = z.shape
        frames = []
        for t in range(T):
            f = self.decode(z[:, t])
            frames.append(f.unsqueeze(1))
        return torch.cat(frames, dim=1)
