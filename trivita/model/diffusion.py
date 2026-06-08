"""
三进制视频扩散管线
整合 VAE + UNet + Scheduler 完成端到端视频生成。
这是视频生成大模型的核心推理管线。

12GB 显存优化:
    - 潜在空间分辨率 40x64 → 原始 320x512
    - 三进制权重: ~2GB (vs float32 ~8GB)
    - VAE 逐帧处理
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Tuple, Dict, Union
from dataclasses import dataclass
from tqdm import tqdm

from .vae import TernaryVAE
from .unet import TernaryVideoUNet
from .scheduler import DDIMScheduler


@dataclass
class VideoGenerationOutput:
    frames: torch.Tensor
    latents: Optional[torch.Tensor] = None
    nsfw_content_detected: bool = False


class TernaryVideoDiffusion(nn.Module):
    """
    三进制视频扩散大模型 (Video Foundation Model)
    端到端视频生成: 文本/条件 → 潜在空间去噪 → 视频解码
    """

    def __init__(
        self,
        vae: Optional[TernaryVAE] = None,
        unet: Optional[TernaryVideoUNet] = None,
        scheduler: Optional[DDIMScheduler] = None,
        latent_channels: int = 4,
        num_frames: int = 16,
        cross_attention_dim: Optional[int] = None,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.num_frames = num_frames
        self.cross_attention_dim = cross_attention_dim

        self.vae = vae or TernaryVAE(
            in_channels=3, latent_channels=latent_channels, base_channels=64,
        )
        self.unet = unet or TernaryVideoUNet(
            in_channels=latent_channels, out_channels=latent_channels,
            model_channels=320, num_frames=num_frames, cross_attention_dim=cross_attention_dim,
        )
        self.scheduler = scheduler or DDIMScheduler(
            num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
            prediction_type="epsilon",
        )
        self.vae_scale_factor = 8
        self.vae_scaling_factor = 0.18215

    @property
    def device(self) -> torch.device:
        return next(self.unet.parameters()).device

    def _get_latent_shape(self, bs: int, nf: int, h: int, w: int) -> Tuple[int, ...]:
        return (bs, nf, self.latent_channels, h // self.vae_scale_factor, w // self.vae_scale_factor)

    def _prepare_latents(self, bs: int, nf: int, h: int, w: int, dtype, generator=None, latents=None) -> torch.Tensor:
        shape = self._get_latent_shape(bs, nf, h, w)
        if latents is None:
            latents = torch.randn(shape, generator=generator, device=self.device, dtype=dtype)
        else:
            latents = latents.to(device=self.device, dtype=dtype)
        return latents

    @staticmethod
    def _rescale_cfg(noise_cfg: torch.Tensor, noise_text: torch.Tensor, guidance_rescale: float) -> torch.Tensor:
        if guidance_rescale <= 0:
            return noise_cfg
        dims = tuple(range(1, noise_cfg.ndim))
        text_std = noise_text.std(dim=dims, keepdim=True)
        cfg_std = noise_cfg.std(dim=dims, keepdim=True).clamp(min=1e-6)
        rescaled = noise_cfg * (text_std / cfg_std)
        return guidance_rescale * rescaled + (1 - guidance_rescale) * noise_cfg

    @torch.no_grad()
    def generate(
        self,
        prompt_embeds: torch.Tensor,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        height: int = 320, width: int = 512, num_frames: int = 16,
        num_inference_steps: int = 25, guidance_scale: float = 7.5,
        guidance_rescale: float = 0.7, dynamic_threshold_percentile: float = 0.0,
        generator: Optional[torch.Generator] = None,
        latents: Optional[torch.Tensor] = None,
        eta: float = 0.0, progress_bar: bool = True,
    ) -> VideoGenerationOutput:
        height = (height // 64) * 64
        width = (width // 64) * 64
        batch_size = prompt_embeds.shape[0]
        if negative_prompt_embeds is None:
            negative_prompt_embeds = torch.zeros_like(prompt_embeds)
        do_cfg = guidance_scale > 1.0

        self.scheduler.set_timesteps(num_inference_steps)
        timesteps = self.scheduler.timesteps.to(self.device)

        latents = self._prepare_latents(
            batch_size, num_frames, height, width,
            prompt_embeds.dtype, generator, latents,
        )

        extra_step_kwargs = {}
        pbar = tqdm(timesteps, desc="Generating video") if progress_bar else timesteps

        for i, t in enumerate(pbar):
            latent_model_input = torch.cat([latents] * 2, dim=0) if do_cfg else latents
            t_batch = t.expand(latent_model_input.shape[0])
            context = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0) if do_cfg else prompt_embeds

            noise_pred = self.unet(
                latent_model_input, t_batch, encoder_hidden_states=context,
                return_dict=True,
            )["sample"]

            if do_cfg:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                noise_pred = self._rescale_cfg(noise_pred, noise_pred_text, guidance_rescale)

            scheduler_output = self.scheduler.step(
                noise_pred, t.item(), latents, eta=eta,
                dynamic_threshold_percentile=dynamic_threshold_percentile,
                **extra_step_kwargs,
            )
            latents = scheduler_output.prev_sample

        video_frames = self.vae.decode_video(latents / self.vae_scaling_factor)
        video_frames = (video_frames / 2 + 0.5).clamp(0, 1)

        return VideoGenerationOutput(frames=video_frames, latents=latents)

    @torch.no_grad()
    def generate_image_to_video(
        self, image: torch.Tensor, prompt_embeds: torch.Tensor,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        num_frames: int = 16, num_inference_steps: int = 25,
        guidance_scale: float = 7.5, motion_bucket_id: int = 127,
        fps_id: int = 6, generator: Optional[torch.Generator] = None,
        progress_bar: bool = True,
    ) -> VideoGenerationOutput:
        B, C, H, W = image.shape
        height = (H // 64) * 64
        width = (W // 64) * 64
        if H != height or W != width:
            image = F.interpolate(image, size=(height, width), mode="bilinear")

        mean, logvar = self.vae.encode(image)
        image_latent = self.vae.sample(mean, logvar)
        image_latent = image_latent.unsqueeze(1).expand(-1, num_frames, -1, -1, -1)

        motion_scale = motion_bucket_id / 127.0
        noise = torch.randn(image_latent.shape, generator=generator, device=self.device)
        latents = image_latent + noise * (1.0 - motion_scale * 0.3)

        return self.generate(
            prompt_embeds=prompt_embeds, negative_prompt_embeds=negative_prompt_embeds,
            height=height, width=width, num_frames=num_frames,
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            generator=generator, latents=latents, progress_bar=progress_bar,
        )

    @torch.no_grad()
    def generate_long_video(
        self, prompt_embeds: torch.Tensor, total_frames: int = 64,
        height: int = 320, width: int = 512, num_inference_steps: int = 25,
        guidance_scale: float = 7.5, overlap_frames: int = 4,
        generator: Optional[torch.Generator] = None, progress_bar: bool = True,
    ) -> VideoGenerationOutput:
        all_frames = []
        chunk_size = self.num_frames
        n_chunks = (total_frames - overlap_frames) // (chunk_size - overlap_frames) + 1

        prev_latents = None
        for chunk_idx in tqdm(range(n_chunks), desc="Long video chunks", disable=not progress_bar):
            chunk_frames = min(chunk_size, total_frames - chunk_idx * (chunk_size - overlap_frames))

            seg_generator = None
            if generator is not None:
                seg_generator = torch.Generator(device=generator.device)
                seg_generator.manual_seed(generator.seed() + chunk_idx)

            seg_latents = None
            if prev_latents is not None and chunk_idx > 0:
                seg_latents = torch.randn(
                    (1, chunk_frames, self.latent_channels,
                     height // self.vae_scale_factor, width // self.vae_scale_factor),
                    generator=seg_generator, device=self.device,
                )
                seg_latents[:, :overlap_frames] = prev_latents[:, -overlap_frames:]

            output = self.generate(
                prompt_embeds=prompt_embeds, height=height, width=width,
                num_frames=chunk_frames, num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale, generator=seg_generator,
                latents=seg_latents, progress_bar=False,
            )
            frames = output.frames
            prev_latents = output.latents

            if chunk_idx == 0:
                all_frames.append(frames)
            else:
                blend_start = overlap_frames // 2
                prev_item = all_frames[-1]
                overlap_end = min(overlap_frames, prev_item.shape[1])
                blend_region = overlap_end - blend_start
                for t in range(blend_region):
                    alpha = t / max(blend_region - 1, 1)
                    pi = prev_item.shape[1] - blend_region + t
                    ni = t + blend_start
                    if pi < prev_item.shape[1] and ni < frames.shape[1]:
                        prev_item[:, pi] = (1 - alpha) * prev_item[:, pi] + alpha * frames[:, ni]
                new_start = overlap_frames
                if new_start < frames.shape[1]:
                    all_frames.append(frames[:, new_start:])

        video = torch.cat(all_frames, dim=1)
        return VideoGenerationOutput(frames=video[:, :total_frames])

    def to(self, device: torch.device):
        self.vae = self.vae.to(device)
        self.unet = self.unet.to(device)
        return self

    def half(self):
        self.vae = self.vae.half()
        self.unet = self.unet.half()
        return self

    def float(self):
        self.vae = self.vae.float()
        self.unet = self.unet.float()
        return self
