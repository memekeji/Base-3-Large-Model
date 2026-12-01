import torch, math
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from ..ternary.layers import TernaryConv2d, TernaryLinear, TernaryGroupNorm, TernaryAttention, TernarySiLU


def _group_channels(channels: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class TernaryTimestepEmbedding(nn.Module):
    def __init__(self, dim, frequency_embedding_size=256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.linear_1 = nn.Linear(frequency_embedding_size, dim)
        self.linear_2 = nn.Linear(dim, dim)
        self.act = nn.SiLU()

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        emb = self.timestep_embedding(t, self.frequency_embedding_size).to(self.linear_1.weight.dtype)
        emb = self.act(self.linear_1(emb))
        emb = self.linear_2(emb)
        return emb


class TernarySpatialBlock(nn.Module):
    def __init__(self, channels, num_groups=32, use_attention=True, attention_heads=8, cross_attention_dim=None, temb_dim=None):
        super().__init__()
        self.use_attention = use_attention
        self.use_cross_attention = cross_attention_dim is not None
        self.use_temb = temb_dim is not None
        g = _group_channels(channels)
        self.norm1 = TernaryGroupNorm(g, channels)
        self.conv1 = TernaryConv2d(channels, channels, 3, padding=1)
        self.norm2 = TernaryGroupNorm(g, channels)
        self.conv2 = TernaryConv2d(channels, channels, 3, padding=1)
        self.act = TernarySiLU()
        if self.use_temb:
            self.temb_proj = TernaryLinear(temb_dim, channels * 2)
        if use_attention:
            self.norm_attn = TernaryGroupNorm(g, channels)
            self.attn = TernaryAttention(channels, num_heads=attention_heads)
            self.attn_gate = nn.Parameter(torch.zeros(()))
        if self.use_cross_attention:
            self.norm_cross = TernaryGroupNorm(g, channels)
            self.cross_attn = TernaryAttention(channels, num_heads=attention_heads, context_dim=cross_attention_dim)
            self.cross_attn_gate = nn.Parameter(torch.zeros(()))

    def forward(self, x, encoder_hidden_states=None, temb=None):
        B, T, C, H, W = x.shape
        xf = x.reshape(B * T, C, H, W)
        h = self.act(self.norm1(xf))
        h = self.conv1(h)
        h = self.norm2(h)
        if self.use_temb and temb is not None:
            scale, shift = self.temb_proj(F.silu(temb)).chunk(2, dim=1)
            scale = scale[:, None, :, None, None].expand(B, T, C, 1, 1).reshape(B * T, C, 1, 1)
            shift = shift[:, None, :, None, None].expand(B, T, C, 1, 1).reshape(B * T, C, 1, 1)
            h = h * (1 + scale) + shift
        h = self.act(h)
        h = self.conv2(h)
        r = h + xf

        if self.use_attention:
            rn = self.norm_attn(r)
            N, C2, H2, W2 = rn.shape
            rs = rn.reshape(N, C2, H2 * W2).permute(0, 2, 1)
            ao = self.attn(rs)
            ao = ao.permute(0, 2, 1).reshape(N, C2, H2, W2)
            r = r + torch.tanh(self.attn_gate) * ao

        if self.use_cross_attention and encoder_hidden_states is not None:
            rn = self.norm_cross(r)
            N, C2, H2, W2 = rn.shape
            rs = rn.reshape(N, C2, H2 * W2).permute(0, 2, 1)
            context = encoder_hidden_states[:, None].expand(B, T, -1, -1).reshape(B * T, encoder_hidden_states.shape[1], encoder_hidden_states.shape[2])
            ao = self.cross_attn(rs, context=context)
            ao = ao.permute(0, 2, 1).reshape(N, C2, H2, W2)
            r = r + torch.tanh(self.cross_attn_gate) * ao

        return r.reshape(B, T, C, H, W)


class TernaryTemporalBlock(nn.Module):
    def __init__(self, channels, num_heads=8, num_groups=32):
        super().__init__()
        g = _group_channels(channels)
        self.norm = TernaryGroupNorm(g, channels)
        self.attn = TernaryAttention(channels, num_heads=num_heads)
        self.temporal_gate = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        B, T, C, H, W = x.shape
        nf = x.reshape(B * T, C, H, W)
        nf = self.norm(nf).reshape(B, T, C, H, W).permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)
        ao = self.attn(nf)
        ao = ao.reshape(B, H, W, T, C).permute(0, 3, 4, 1, 2)
        return x + torch.tanh(self.temporal_gate) * ao


class TernaryDownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_spatial_blocks=2, use_attention=True, downsample=True, cross_attention_dim=None, temb_dim=None):
        super().__init__()
        g = _group_channels(out_channels)
        self.spatial = nn.ModuleList([
            TernarySpatialBlock(out_channels, g, use_attention, cross_attention_dim=cross_attention_dim, temb_dim=temb_dim)
            for _ in range(num_spatial_blocks)
        ])
        self.temporal = nn.ModuleList([TernaryTemporalBlock(out_channels, 8, g) for _ in range(num_spatial_blocks)])
        self.ds = TernaryConv2d(out_channels, out_channels, 3, stride=2, padding=1) if downsample else None
        self.proj = TernaryConv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, encoder_hidden_states=None, temb=None):
        B, T, C, H, W = x.shape
        xf = self.proj(x.reshape(B * T, C, H, W))
        _, Co, Hn, Wn = xf.shape
        x = xf.reshape(B, T, Co, Hn, Wn)
        for sp, tmp in zip(self.spatial, self.temporal):
            x = sp(x, encoder_hidden_states=encoder_hidden_states, temb=temb)
            x = tmp(x)
        if self.ds is not None:
            B, T, C, H, W = x.shape
            xd = self.ds(x.reshape(B * T, C, H, W))
            _, Cd, Hd, Wd = xd.shape
            x = xd.reshape(B, T, Cd, Hd, Wd)
        return x


class TernaryUpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels, num_spatial_blocks=2, use_attention=True, upsample=True, cross_attention_dim=None, temb_dim=None):
        super().__init__()
        g = _group_channels(out_channels)
        self.spatial = nn.ModuleList([
            TernarySpatialBlock(out_channels, g, use_attention, cross_attention_dim=cross_attention_dim, temb_dim=temb_dim)
            for _ in range(num_spatial_blocks)
        ])
        self.temporal = nn.ModuleList([TernaryTemporalBlock(out_channels, 8, g) for _ in range(num_spatial_blocks)])
        self.out_channels = out_channels
        self.skip_channels = skip_channels
        self.skip_proj = TernaryConv2d(skip_channels, out_channels, 1) if skip_channels != out_channels else nn.Identity()
        if upsample:
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.up_conv = TernaryConv2d(in_channels, out_channels, 3, padding=1)
        else:
            self.up = None
            self.proj = TernaryConv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, skip=None, encoder_hidden_states=None, temb=None):
        B, T, C, H, W = x.shape
        xf = x.reshape(B * T, C, H, W)
        if self.up is not None:
            xf = self.up_conv(self.up(xf))
        elif hasattr(self, "proj") and not isinstance(self.proj, nn.Identity):
            xf = self.proj(xf)
        _, Co, Hn, Wn = xf.shape
        x = xf.reshape(B, T, Co, Hn, Wn)
        if skip is not None:
            Bs, Ts, Cs, Hs, Ws = skip.shape
            if Cs != self.skip_channels:
                raise ValueError(f"TernaryUpBlock expected skip channels {self.skip_channels}, got {Cs}")
            skip_f = skip.reshape(Bs * Ts, Cs, Hs, Ws)
            if not isinstance(self.skip_proj, nn.Identity):
                skip_f = self.skip_proj(skip_f)
            skip_f = F.interpolate(skip_f, size=(x.shape[3], x.shape[4]), mode="bilinear", align_corners=False)
            x = x + skip_f.reshape(Bs, Ts, self.out_channels, x.shape[3], x.shape[4])
        for sp, tmp in zip(self.spatial, self.temporal):
            x = sp(x, encoder_hidden_states=encoder_hidden_states, temb=temb)
            x = tmp(x)
        return x


class TernaryVideoUNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=4, model_channels=320, num_frames=16, channel_mult=(1, 2, 4, 4), num_res_blocks=2, attention_levels=(1, 2, 3), dropout=0.0, cross_attention_dim=None):
        super().__init__()
        self.model_channels = model_channels
        self.num_frames = num_frames
        self.cross_attention_dim = cross_attention_dim
        self.time_embed = TernaryTimestepEmbedding(model_channels)
        self.conv_in = TernaryConv2d(in_channels, model_channels, 3, padding=1)

        ch = model_channels
        self.down_blocks = nn.ModuleList()
        skip_channels = []
        for level, mult in enumerate(channel_mult):
            skip_channels.append(ch)
            out_ch = model_channels * mult
            use_attn = level in attention_levels
            is_last = level == len(channel_mult) - 1
            cross_dim = cross_attention_dim if use_attn else None
            self.down_blocks.append(TernaryDownBlock(ch, out_ch, num_res_blocks, use_attn, downsample=not is_last, cross_attention_dim=cross_dim, temb_dim=model_channels))
            ch = out_ch

        self.mid_block = TernarySpatialBlock(ch, _group_channels(ch), True, cross_attention_dim=cross_attention_dim, temb_dim=model_channels)
        self.mid_temporal = TernaryTemporalBlock(ch)

        self.up_blocks = nn.ModuleList()
        for level, (mult, skip_ch) in enumerate(zip(reversed(channel_mult), reversed(skip_channels))):
            out_ch = model_channels * mult
            use_attn = (len(channel_mult) - 1 - level) in attention_levels
            is_last = level == len(channel_mult) - 1
            cross_dim = cross_attention_dim if use_attn else None
            self.up_blocks.append(TernaryUpBlock(ch, out_ch, skip_ch, num_res_blocks, use_attn, upsample=not is_last, cross_attention_dim=cross_dim, temb_dim=model_channels))
            ch = out_ch

        g = _group_channels(ch)
        self.norm_out = TernaryGroupNorm(g, ch)
        self.conv_out = TernaryConv2d(ch, out_channels, 3, padding=1)

    def forward(self, x, timesteps, encoder_hidden_states=None, return_dict=True):
        B, T, C, H, W = x.shape if len(x.shape) == 5 else (x.shape[0], self.num_frames, x.shape[1], x.shape[2], x.shape[3])
        if len(x.shape) == 4:
            x = x.unsqueeze(1).expand(-1, T, -1, -1, -1)
        if timesteps.dim() == 0:
            timesteps = timesteps.unsqueeze(0)
        if timesteps.shape[0] == 1 and B > 1:
            timesteps = timesteps.expand(B)
        temb = self.time_embed(timesteps)

        xf = x.reshape(B * T, C, H, W)
        h = self.conv_in(xf)
        _, Ch, Hh, Wh = h.shape
        h = h.reshape(B, T, Ch, Hh, Wh)

        skips = []
        for block in self.down_blocks:
            skips.append(h)
            h = block(h, encoder_hidden_states=encoder_hidden_states, temb=temb)

        h = self.mid_block(h, encoder_hidden_states=encoder_hidden_states, temb=temb)
        h = self.mid_temporal(h)

        for block in self.up_blocks:
            s = skips.pop() if skips else None
            h = block(h, s, encoder_hidden_states=encoder_hidden_states, temb=temb)

        B, T, Ch, Hh, Wh = h.shape
        hf = h.reshape(B * T, Ch, Hh, Wh)
        hf = self.conv_out(F.silu(self.norm_out(hf)))
        hf = hf.reshape(B, T, -1, Hh, Wh)

        if not return_dict:
            return hf
        return {"sample": hf, "latent": hf}
