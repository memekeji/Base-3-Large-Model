import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_channels(channels: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.linear_1 = nn.Linear(frequency_embedding_size, dim)
        self.linear_2 = nn.Linear(dim, dim)
        self.act = nn.SiLU()

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = self.timestep_embedding(t, self.frequency_embedding_size).to(self.linear_1.weight.dtype)
        return self.linear_2(self.act(self.linear_1(emb)))


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, context_dim: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = max(1, min(num_heads, dim))
        while dim % self.num_heads != 0 and self.num_heads > 1:
            self.num_heads -= 1
        self.head_dim = dim // self.num_heads
        self.inner_dim = self.head_dim * self.num_heads
        self.scale = self.head_dim**-0.5
        kv_dim = context_dim if context_dim is not None else dim
        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(kv_dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(kv_dim, self.inner_dim, bias=False)
        self.to_out = nn.Linear(self.inner_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, l, _ = x.shape
        context = x if context is None else context
        q = self.to_q(x).reshape(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(context).reshape(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(context).reshape(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        if hasattr(F, "scaled_dot_product_attention"):
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout.p if self.training else 0.0)
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = self.dropout(attn.softmax(dim=-1))
            out = attn @ v
        out = out.transpose(1, 2).reshape(b, l, self.inner_dim)
        return self.to_out(out)


class SpatialBlock(nn.Module):
    def __init__(self, channels: int, use_attention: bool = True, attention_heads: int = 8, cross_attention_dim: Optional[int] = None, temb_dim: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        self.use_attention = use_attention
        self.use_cross_attention = cross_attention_dim is not None
        self.use_temb = temb_dim is not None
        g = _group_channels(channels)
        self.norm1 = nn.GroupNorm(g, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        if self.use_temb:
            self.temb_proj = nn.Linear(temb_dim, channels * 2)
        if use_attention:
            self.norm_attn = nn.GroupNorm(g, channels)
            self.attn = Attention(channels, attention_heads, dropout=dropout)
            self.attn_gate = nn.Parameter(torch.zeros(()))
        if self.use_cross_attention:
            self.norm_cross = nn.GroupNorm(g, channels)
            self.cross_attn = Attention(channels, attention_heads, context_dim=cross_attention_dim, dropout=dropout)
            self.cross_attn_gate = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor, encoder_hidden_states: Optional[torch.Tensor] = None, temb: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, c, h, w = x.shape
        xf = x.reshape(b * t, c, h, w)
        out = self.conv1(F.silu(self.norm1(xf)))
        out = self.norm2(out)
        if self.use_temb and temb is not None:
            scale, shift = self.temb_proj(F.silu(temb)).chunk(2, dim=1)
            scale = scale[:, None, :, None, None].expand(b, t, c, 1, 1).reshape(b * t, c, 1, 1)
            shift = shift[:, None, :, None, None].expand(b, t, c, 1, 1).reshape(b * t, c, 1, 1)
            out = out * (1 + scale) + shift
        out = self.conv2(self.dropout(F.silu(out)))
        res = xf + out
        if self.use_attention:
            rn = self.norm_attn(res)
            seq = rn.reshape(b * t, c, h * w).transpose(1, 2)
            ao = self.attn(seq).transpose(1, 2).reshape(b * t, c, h, w)
            res = res + torch.tanh(self.attn_gate) * ao
        if self.use_cross_attention and encoder_hidden_states is not None:
            rn = self.norm_cross(res)
            seq = rn.reshape(b * t, c, h * w).transpose(1, 2)
            context = encoder_hidden_states[:, None].expand(b, t, -1, -1).reshape(b * t, encoder_hidden_states.shape[1], encoder_hidden_states.shape[2])
            ao = self.cross_attn(seq, context=context).transpose(1, 2).reshape(b * t, c, h, w)
            res = res + torch.tanh(self.cross_attn_gate) * ao
        return res.reshape(b, t, c, h, w)


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(_group_channels(channels), channels)
        self.attn = Attention(channels, num_heads)
        self.temporal_gate = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        nf = self.norm(x.reshape(b * t, c, h, w)).reshape(b, t, c, h, w)
        seq = nf.permute(0, 3, 4, 1, 2).reshape(b * h * w, t, c)
        ao = self.attn(seq).reshape(b, h, w, t, c).permute(0, 3, 4, 1, 2)
        return x + torch.tanh(self.temporal_gate) * ao


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_spatial_blocks: int = 2, use_attention: bool = True, downsample: bool = True, cross_attention_dim: Optional[int] = None, temb_dim: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.spatial = nn.ModuleList([SpatialBlock(out_channels, use_attention, cross_attention_dim=cross_attention_dim, temb_dim=temb_dim, dropout=dropout) for _ in range(num_spatial_blocks)])
        self.temporal = nn.ModuleList([TemporalBlock(out_channels) for _ in range(num_spatial_blocks)])
        self.ds = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1) if downsample else None

    def forward(self, x: torch.Tensor, encoder_hidden_states: Optional[torch.Tensor] = None, temb: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, c, h, w = x.shape
        x = self.proj(x.reshape(b * t, c, h, w))
        x = x.reshape(b, t, x.shape[1], x.shape[2], x.shape[3])
        for sp, tmp in zip(self.spatial, self.temporal):
            x = tmp(sp(x, encoder_hidden_states=encoder_hidden_states, temb=temb))
        if self.ds is not None:
            b, t, c, h, w = x.shape
            x = self.ds(x.reshape(b * t, c, h, w))
            x = x.reshape(b, t, c, x.shape[2], x.shape[3])
        return x


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, skip_channels: int, num_spatial_blocks: int = 2, use_attention: bool = True, upsample: bool = True, cross_attention_dim: Optional[int] = None, temb_dim: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        self.out_channels = out_channels
        if upsample:
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.up_conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        else:
            self.up = None
            self.proj = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.skip_proj = nn.Conv2d(skip_channels, out_channels, 1) if skip_channels != out_channels else nn.Identity()
        self.spatial = nn.ModuleList([SpatialBlock(out_channels, use_attention, cross_attention_dim=cross_attention_dim, temb_dim=temb_dim, dropout=dropout) for _ in range(num_spatial_blocks)])
        self.temporal = nn.ModuleList([TemporalBlock(out_channels) for _ in range(num_spatial_blocks)])

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None, encoder_hidden_states: Optional[torch.Tensor] = None, temb: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, c, h, w = x.shape
        xf = x.reshape(b * t, c, h, w)
        if self.up is not None:
            xf = self.up_conv(self.up(xf))
        else:
            xf = self.proj(xf)
        x = xf.reshape(b, t, xf.shape[1], xf.shape[2], xf.shape[3])
        if skip is not None:
            sf = skip.reshape(-1, skip.shape[2], skip.shape[3], skip.shape[4])
            sf = F.interpolate(self.skip_proj(sf), size=(x.shape[3], x.shape[4]), mode="bilinear", align_corners=False)
            x = x + sf.reshape(skip.shape[0], skip.shape[1], self.out_channels, x.shape[3], x.shape[4])
        for sp, tmp in zip(self.spatial, self.temporal):
            x = tmp(sp(x, encoder_hidden_states=encoder_hidden_states, temb=temb))
        return x


class TrainableUNet(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 4, model_channels: int = 320, num_frames: int = 16, channel_mult: Tuple[int, ...] = (1, 2, 4, 4), num_res_blocks: int = 2, attention_levels: Tuple[int, ...] = (1, 2, 3), dropout: float = 0.0, cross_attention_dim: Optional[int] = None):
        super().__init__()
        self.model_channels = model_channels
        self.num_frames = num_frames
        self.cross_attention_dim = cross_attention_dim
        self.time_embed = TimestepEmbedding(model_channels)
        self.conv_in = nn.Conv2d(in_channels, model_channels, 3, padding=1)
        ch = model_channels
        self.down_blocks = nn.ModuleList()
        skip_channels = []
        for level, mult in enumerate(channel_mult):
            skip_channels.append(ch)
            out_ch = model_channels * mult
            use_attn = level in attention_levels
            cross_dim = cross_attention_dim if use_attn else None
            self.down_blocks.append(DownBlock(ch, out_ch, num_res_blocks, use_attn, downsample=level != len(channel_mult) - 1, cross_attention_dim=cross_dim, temb_dim=model_channels, dropout=dropout))
            ch = out_ch
        self.mid_block = SpatialBlock(ch, True, cross_attention_dim=cross_attention_dim, temb_dim=model_channels, dropout=dropout)
        self.mid_temporal = TemporalBlock(ch)
        self.up_blocks = nn.ModuleList()
        for level, (mult, skip_ch) in enumerate(zip(reversed(channel_mult), reversed(skip_channels))):
            out_ch = model_channels * mult
            source_level = len(channel_mult) - 1 - level
            use_attn = source_level in attention_levels
            cross_dim = cross_attention_dim if use_attn else None
            self.up_blocks.append(UpBlock(ch, out_ch, skip_ch, num_res_blocks, use_attn, upsample=level != len(channel_mult) - 1, cross_attention_dim=cross_dim, temb_dim=model_channels, dropout=dropout))
            ch = out_ch
        self.norm_out = nn.GroupNorm(_group_channels(ch), ch)
        self.conv_out = nn.Conv2d(ch, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, encoder_hidden_states: Optional[torch.Tensor] = None, return_dict: bool = True):
        if x.dim() == 4:
            x = x.unsqueeze(1).expand(-1, self.num_frames, -1, -1, -1)
        if x.dim() != 5:
            raise ValueError("x 必须是 [B,T,C,H,W] 或 [B,C,H,W]")
        b, t, c, h, w = x.shape
        if timesteps.dim() == 0:
            timesteps = timesteps[None]
        if timesteps.shape[0] == 1 and b > 1:
            timesteps = timesteps.expand(b)
        temb = self.time_embed(timesteps.to(device=x.device))
        h0 = self.conv_in(x.reshape(b * t, c, h, w))
        h = h0.reshape(b, t, h0.shape[1], h0.shape[2], h0.shape[3])
        skips = []
        for block in self.down_blocks:
            skips.append(h)
            h = block(h, encoder_hidden_states=encoder_hidden_states, temb=temb)
        h = self.mid_block(h, encoder_hidden_states=encoder_hidden_states, temb=temb)
        h = self.mid_temporal(h)
        for block in self.up_blocks:
            h = block(h, skips.pop() if skips else None, encoder_hidden_states=encoder_hidden_states, temb=temb)
        bf = h.reshape(b * t, h.shape[2], h.shape[3], h.shape[4])
        out = self.conv_out(F.silu(self.norm_out(bf))).reshape(b, t, -1, h.shape[3], h.shape[4])
        if return_dict:
            return {"sample": out, "latent": out}
        return out


@dataclass
class VAEOutput:
    mean: torch.Tensor
    logvar: torch.Tensor
    sample: Optional[torch.Tensor] = None


class VAEBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_channels(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(_group_channels(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class TrainableVAE(nn.Module):
    def __init__(self, in_channels: int = 3, latent_channels: int = 4, base_channels: int = 64, ch_mult: Tuple[int, ...] = (1, 2, 4, 4)):
        super().__init__()
        self.latent_channels = latent_channels
        self.scale_factor = 2 ** len(ch_mult)
        self.encoder = nn.ModuleList()
        ch = base_channels
        self.encoder.append(nn.Conv2d(in_channels, ch, 3, padding=1))
        for mult in ch_mult:
            out_ch = base_channels * mult
            self.encoder.append(VAEBlock(ch, out_ch))
            self.encoder.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))
            ch = out_ch
        self.encoder.append(VAEBlock(ch, ch))
        self.encoder.append(nn.GroupNorm(_group_channels(ch), ch))
        self.mean_conv = nn.Conv2d(ch, latent_channels, 3, padding=1)
        self.logvar_conv = nn.Conv2d(ch, latent_channels, 3, padding=1)
        self.decoder_input = nn.Conv2d(latent_channels, ch, 3, padding=1)
        self.decoder = nn.ModuleList()
        for mult in reversed(ch_mult):
            out_ch = base_channels * mult
            self.decoder.append(VAEBlock(ch, out_ch))
            self.decoder.append(nn.Upsample(scale_factor=2, mode="nearest"))
            self.decoder.append(nn.Conv2d(out_ch, out_ch, 3, padding=1))
            ch = out_ch
        self.decoder.append(VAEBlock(ch, ch))
        self.decoder.append(nn.GroupNorm(_group_channels(ch), ch))
        self.out_conv = nn.Conv2d(ch, in_channels, 3, padding=1)

    def encode(self, x: torch.Tensor):
        for layer in self.encoder:
            x = layer(x)
        x = F.silu(x)
        return self.mean_conv(x), self.logvar_conv(x).clamp(-30.0, 20.0)

    def sample(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.decoder_input(z)
        for layer in self.decoder:
            x = layer(x)
        return self.out_conv(F.silu(x))

    def decode_video(self, z: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = z.shape
        frames = self.decode(z.reshape(b * t, c, h, w))
        return frames.reshape(b, t, frames.shape[1], frames.shape[2], frames.shape[3])

    def forward(self, x: torch.Tensor) -> VAEOutput:
        mean, logvar = self.encode(x)
        sample = self.sample(mean, logvar)
        return VAEOutput(mean=mean, logvar=logvar, sample=sample)
