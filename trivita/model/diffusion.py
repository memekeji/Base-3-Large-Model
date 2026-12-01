"""Latent video diffusion with ternary inference weights."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from dataclasses import dataclass
from tqdm import tqdm

from .vae import TernaryVAE
from .unet import TernaryVideoUNet
from .scheduler import DDIMScheduler


@dataclass
class VideoGenerationOutput:
    frames: torch.Tensor
    latents: Optional[torch.Tensor] = None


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
        self.vae_scale_factor = self.vae.scale_factor
        self.vae_scaling_factor = 0.18215

    @property
    def device(self) -> torch.device:
        return next(self.unet.parameters()).device

    def _padded_size(self, height, width):
        if min(height, width) < 1:
            raise ValueError("Video dimensions must be positive")
        stride = self.vae_scale_factor * 2 ** (len(self.unet.down_blocks) - 1)
        return tuple((size + stride - 1) // stride * stride for size in (height, width))

    def _get_latent_shape(self, bs: int, nf: int, h: int, w: int) -> Tuple[int, ...]:
        return (bs, nf, self.latent_channels, h // self.vae_scale_factor, w // self.vae_scale_factor)

    def _prepare_latents(self, bs: int, nf: int, h: int, w: int, dtype, generator=None, latents=None) -> torch.Tensor:
        shape = self._get_latent_shape(bs, nf, h, w)
        if latents is None:
            latents = torch.randn(shape, generator=generator, device=self.device, dtype=dtype)
        else:
            if latents.shape != shape:
                raise ValueError(f"Expected latents of shape {shape}, got {tuple(latents.shape)}")
            latents = latents.to(device=self.device, dtype=dtype)
        return latents

    @staticmethod
    def _rescale_cfg(noise_cfg: torch.Tensor, noise_text: torch.Tensor, guidance_rescale: float) -> torch.Tensor:
        if guidance_rescale <= 0:
            return noise_cfg
        dims = tuple(range(1, noise_cfg.ndim))
        text_std = noise_text.float().std(dim=dims, correction=0, keepdim=True)
        cfg_std = noise_cfg.float().std(dim=dims, correction=0, keepdim=True).clamp(min=1e-6)
        rescaled = noise_cfg * (text_std / cfg_std)
        return guidance_rescale * rescaled + (1 - guidance_rescale) * noise_cfg

    @torch.inference_mode()
    def generate_latents(
        self,
        prompt_embeds: torch.Tensor,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        height: int = 320, width: int = 512, num_frames: int = 16,
        num_inference_steps: int = 25, guidance_scale: float = 7.5,
        guidance_rescale: float = 0.7, dynamic_threshold_percentile: float = 0.0,
        generator: Optional[torch.Generator] = None,
        latents: Optional[torch.Tensor] = None,
        eta: float = 0.0, progress_bar: bool = True,
        start_step: int = 0,
        window_frames: Optional[int] = None, overlap_frames: Optional[int] = None,
    ) -> torch.Tensor:
        padded_h, padded_w = self._padded_size(height, width)
        if num_frames < 1 or not 0 <= start_step < num_inference_steps:
            raise ValueError("Invalid frame count or diffusion start step")
        window = self.num_frames if window_frames is None else window_frames
        overlap = window // 4 if overlap_frames is None else overlap_frames
        if window < 1 or not 0 <= overlap < window:
            raise ValueError("Require window_frames >= 1 and 0 <= overlap_frames < window_frames")
        batch_size = prompt_embeds.shape[0]
        dtype = next(self.unet.parameters()).dtype
        prompt_embeds = prompt_embeds.to(device=self.device, dtype=dtype)
        do_cfg = guidance_scale > 1.0
        if do_cfg:
            negative_prompt_embeds = (torch.zeros_like(prompt_embeds) if negative_prompt_embeds is None
                                      else negative_prompt_embeds.to(prompt_embeds))

        self.scheduler.set_timesteps(num_inference_steps)
        timesteps = self.scheduler.timesteps[start_step:]

        latents = self._prepare_latents(
            batch_size, num_frames, padded_h, padded_w,
            torch.float32, generator, latents,
        )
        windows = []
        if num_frames > window:
            weight_sum = latents.new_zeros(num_frames)
            for start in range(0, num_frames - overlap, window - overlap):
                stop = min(start + window, num_frames)
                span = slice(start, stop)
                positions = torch.arange(1, stop - start + 1, device=self.device)
                weights = torch.minimum(positions, positions.flip(0)).clamp_max(overlap + 1)
                weight_sum[span] += weights
                windows.append((span, weights.view(1, -1, 1, 1, 1)))

        steps = zip(timesteps.tolist(), timesteps.to(self.device))
        if progress_bar:
            steps = tqdm(steps, total=len(timesteps), desc="Generating video")

        for step, t in steps:
            t_batch = t.expand(batch_size)

            def predict(context):
                if not windows:
                    return self.unet(latents.to(dtype), t_batch, context, return_dict=False)
                # ponytail: context is window-local; global story consistency needs a trained long-context model.
                prediction = torch.zeros_like(latents)
                for span, weights in windows:
                    local = self.unet(latents[:, span].to(dtype), t_batch, context, return_dict=False)
                    prediction[:, span].addcmul_(local, weights)
                return prediction.div_(weight_sum.view(1, -1, 1, 1, 1))

            noise_pred = predict(prompt_embeds)

            if do_cfg:
                # ponytail: sequential CFG bounds activation memory; batch the two passes when throughput matters.
                uncond = predict(negative_prompt_embeds).float()
                cond = noise_pred.float()
                noise_pred = self._rescale_cfg(uncond + guidance_scale * (cond - uncond), cond, guidance_rescale)

            scheduler_output = self.scheduler.step(
                noise_pred, step, latents, eta=eta, generator=generator,
                dynamic_threshold_percentile=dynamic_threshold_percentile,
            )
            latents = scheduler_output.prev_sample

        return latents

    @torch.inference_mode()
    def decode_frames(self, latents, height, width):
        vae_dtype = next(self.vae.parameters()).dtype
        for latent in latents.unbind(1):
            frame = self.vae.decode((latent / self.vae_scaling_factor).to(vae_dtype))
            frame = frame[..., :height, :width].to(device="cpu", dtype=torch.float32)
            if not torch.isfinite(frame).all():
                raise RuntimeError("VAE returned a non-finite frame")
            yield frame.mul_(0.5).add_(0.5).clamp_(0, 1)

    @torch.inference_mode()
    def generate(self, prompt_embeds, negative_prompt_embeds=None, height=320, width=512, *args, **kwargs):
        latents = self.generate_latents(prompt_embeds, negative_prompt_embeds, height, width, *args, **kwargs)
        frames = torch.empty(latents.shape[0], latents.shape[1], 3, height, width, device="cpu")
        for index, frame in enumerate(self.decode_frames(latents, height, width)):
            frames[:, index].copy_(frame)
        return VideoGenerationOutput(frames=frames, latents=latents)

    @torch.inference_mode()
    def generate_image_to_video(
        self, image: torch.Tensor, prompt_embeds: torch.Tensor,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        num_frames: int = 16, num_inference_steps: int = 25,
        guidance_scale: float = 7.5, motion_bucket_id: int = 127,
        generator: Optional[torch.Generator] = None,
        progress_bar: bool = True,
    ) -> VideoGenerationOutput:
        height, width = image.shape[-2:]
        padded_h, padded_w = self._padded_size(height, width)
        image = image.to(device=self.device, dtype=next(self.vae.parameters()).dtype)
        image = F.pad(image, (0, padded_w - width, 0, padded_h - height), mode="replicate")
        mean, _ = self.vae.encode(image)
        image_latent = mean.float().unsqueeze(1).expand(-1, num_frames, -1, -1, -1) * self.vae_scaling_factor
        self.scheduler.set_timesteps(num_inference_steps)
        strength = min(255, max(1, motion_bucket_id)) / 255
        start_step = num_inference_steps - max(1, round(num_inference_steps * strength))
        t = self.scheduler.timesteps[start_step]
        alpha = self.scheduler.alphas_cumprod[t].to(self.device)
        noise = torch.randn(image_latent.shape, generator=generator, device=self.device)
        latents = alpha.sqrt() * image_latent + (1 - alpha).sqrt() * noise

        return self.generate(
            prompt_embeds=prompt_embeds, negative_prompt_embeds=negative_prompt_embeds,
            height=height, width=width, num_frames=num_frames,
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            generator=generator, latents=latents, progress_bar=progress_bar, start_step=start_step,
        )
