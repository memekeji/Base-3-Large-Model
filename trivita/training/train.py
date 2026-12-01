import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrize import register_parametrization
from torch.utils.data import DataLoader

from .dataset import VideoFolderDataset
from .text_encoder import TextEncoderWithTokenizer
from .trainable_model import TrainableUNet, TrainableVAE
from ..model.scheduler import make_betas
from ..ternary.tensor import ternary_values


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="自研视频扩散训练")
    p.add_argument("--data-root", type=str, default="data/videos_train")
    p.add_argument("--output-dir", type=str, default="checkpoints_train")
    p.add_argument("--stage", choices=("joint", "vae", "diffusion"), default="joint")
    p.add_argument("--vae-checkpoint", help="VAE weights for a new frozen-VAE diffusion run")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--resume", type=str, default="")
    source.add_argument("--init-from", type=str, default="", help="Load model weights only, with a fresh optimizer")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--image-height", type=int, help="Training height; defaults to --image-size")
    p.add_argument("--image-width", type=int, help="Training width; defaults to --image-size")
    p.add_argument("--clip-fps", type=float, help="Sample a local clip at this rate from CFR sources")
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--max-videos", type=int, default=None)
    p.add_argument("--require-license", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--allowed-licenses", type=str, default="cc0,cc-by,cc-by-sa,public-domain,custom-commercial")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--latent-channels", type=int, default=4)
    p.add_argument("--vae-base-channels", type=int, default=64)
    p.add_argument("--model-channels", type=int, default=320)
    p.add_argument("--channel-mult", type=str, default="1,2,4,4")
    p.add_argument("--num-res-blocks", type=int, default=2)
    p.add_argument("--attention-levels", type=str, default="1,2,3")
    p.add_argument("--text-dim", type=int, default=320)
    p.add_argument("--text-layers", type=int, default=4)
    p.add_argument("--text-heads", type=int, default=8)
    p.add_argument("--max-text-length", type=int, default=77)
    p.add_argument("--num-train-timesteps", type=int, default=1000)
    p.add_argument("--prediction-type", choices=["epsilon", "v_prediction"], default="v_prediction")
    p.add_argument("--min-snr-gamma", type=float, default=5.0)
    p.add_argument("--latent-scaling-factor", type=float, default=0.18215)
    p.add_argument("--noise-offset", type=float, default=0.05)
    p.add_argument("--input-perturbation", type=float, default=0.0)
    p.add_argument("--cfg-dropout", type=float, default=0.1)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--ternary-qat", action="store_true", help="Fake-quantize exported Conv2d/Linear weights during training")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--kl-weight", type=float, default=1e-6)
    p.add_argument("--recon-weight", type=float, default=0.1)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def add_noise(latents: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor, alphas_cumprod: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a = alphas_cumprod[timesteps].view(-1, 1, 1, 1, 1)
    sqrt_a = a.sqrt()
    sqrt_one_minus = (1 - a).sqrt()
    return sqrt_a * latents + sqrt_one_minus * noise, sqrt_a, sqrt_one_minus


def min_snr_weights(timesteps: torch.Tensor, alphas_cumprod: torch.Tensor, gamma: float, prediction_type: str) -> torch.Tensor:
    alpha = alphas_cumprod[timesteps]
    snr = alpha / (1 - alpha).clamp(min=1e-8)
    capped = torch.minimum(snr, torch.full_like(snr, gamma))
    if prediction_type == "v_prediction":
        return capped / (snr + 1).clamp(min=1e-8)
    return capped / snr.clamp(min=1e-8)


class TernaryWeight(nn.Module):
    def forward(self, weight):
        values, scale = ternary_values(weight.detach())
        return values * scale + (weight - weight.detach())


def enable_ternary_qat(model):
    for name, layer in list(model.named_modules()):
        if isinstance(layer, (nn.Conv2d, nn.Linear)) and not name.startswith("time_embed."):
            register_parametrization(layer, "weight", TernaryWeight(), unsafe=True)


def training_state(model):
    return {key.replace("parametrizations.weight.original", "weight"): tensor for key, tensor in model.state_dict().items()}


def update_ema(ema_state: Dict[str, torch.Tensor], model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for name, value in training_state(model).items():
            if not torch.is_floating_point(value):
                ema_state[name] = value.detach().clone()
            elif name in ema_state:
                ema_state[name].mul_(decay).add_(value.detach(), alpha=1 - decay)
            else:
                ema_state[name] = value.detach().clone()


def save_checkpoint(path: Path, vae, unet, text_encoder, optimizer, args, step: int, best_loss: float, ema_unet=None) -> None:
    payload = {
        "vae": training_state(vae),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
        "step": step,
        "best_loss": best_loss,
    }
    if unet is not None:
        payload.update(unet=training_state(unet), text_encoder=text_encoder.state_dict())
    if ema_unet is not None:
        payload["ema_unet"] = ema_unet
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    with open(path.with_suffix(".args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)


def load_checkpoint(path: str, vae, unet, text_encoder, optimizer=None, args=None) -> Tuple[int, float, Dict[str, torch.Tensor]]:
    if not path:
        return 0, math.inf, {}
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if optimizer is not None:
        saved = ckpt.get("args", {})
        expected = {"stage": "joint", "ternary_qat": False, "latent_scaling_factor": 0.18215}
        for key, default in expected.items():
            if saved.get(key, default) != getattr(args, key):
                raise ValueError(f"--resume must preserve {key}; use --init-from for a new run")
    vae.load_state_dict(ckpt["vae"])
    if unet is not None:
        unet.load_state_dict(ckpt["unet"])
        text_encoder.load_state_dict(ckpt["text_encoder"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    device = next(vae.parameters()).device
    return int(ckpt.get("step", 0)), float(ckpt.get("best_loss", math.inf)), {
        key: tensor.to(device) for key, tensor in ckpt.get("ema_unet", {}).items()
    }


def collate(batch):
    return {"video": torch.stack([x["video"] for x in batch]), "text": [x["text"] for x in batch]}


def parse_int_tuple(value: str) -> Tuple[int, ...]:
    if not value.strip():
        return tuple()
    return tuple(int(x.strip()) for x in value.split(",") if x.strip())


def parse_str_set(value: str) -> Tuple[str, ...]:
    if not value.strip():
        return tuple()
    return tuple(x.strip().lower() for x in value.split(",") if x.strip())


def main() -> None:
    args = build_argparser().parse_args()
    vae_only = args.stage == "vae"
    frozen_vae = args.stage == "diffusion"
    if args.vae_checkpoint and (not frozen_vae or args.resume or args.init_from):
        raise SystemExit("--vae-checkpoint is for a new diffusion stage without --resume or --init-from")
    if frozen_vae and not (args.vae_checkpoint or args.resume or args.init_from):
        raise SystemExit("Diffusion stage needs --vae-checkpoint, --init-from, or --resume")
    if not math.isfinite(args.latent_scaling_factor) or args.latent_scaling_factor <= 0:
        raise SystemExit("--latent-scaling-factor must be positive and finite")
    channel_mult = parse_int_tuple(args.channel_mult)
    height = args.image_size if args.image_height is None else args.image_height
    width = args.image_size if args.image_width is None else args.image_width
    if not channel_mult or min(height, width) < 16:
        raise SystemExit("Training dimensions must be at least 16 and channel_mult must not be empty")
    stride = 16 if vae_only else 16 * 2 ** (len(channel_mult) - 1)
    pad_h, pad_w = -height % stride, -width % stride
    if min(args.num_frames, args.grad_accum_steps, args.epochs, args.batch_size, args.num_train_timesteps) < 1:
        raise SystemExit("Frame count, accumulation, epochs, batch size, and timesteps must be positive")
    out_dir = Path(args.output_dir)
    if (out_dir / "last.pt").exists() and not args.resume:
        raise SystemExit("Output already contains a training run. Choose a new --output-dir or use --resume.")
    attention_levels = parse_int_tuple(args.attention_levels)
    allowed_licenses = parse_str_set(args.allowed_licenses)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dataset = VideoFolderDataset(
        args.data_root,
        height,
        args.num_frames,
        args.max_videos,
        require_license=args.require_license,
        allowed_licenses=allowed_licenses,
        image_width=width if args.image_width is not None or args.image_height is not None else None,
        clip_fps=args.clip_fps,
        require_caption=frozen_vae,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate, drop_last=False)
    if len(loader) == 0:
        raise RuntimeError("训练数据为空，无法开始训练。")

    vae = TrainableVAE(latent_channels=args.latent_channels, base_channels=args.vae_base_channels).to(device)
    unet = text_encoder = None
    if not vae_only:
        unet = TrainableUNet(in_channels=args.latent_channels, out_channels=args.latent_channels,
                             model_channels=args.model_channels, num_frames=args.num_frames, channel_mult=channel_mult,
                             num_res_blocks=args.num_res_blocks, attention_levels=attention_levels,
                             cross_attention_dim=args.text_dim).to(device)
        text_encoder = TextEncoderWithTokenizer(max_length=args.max_text_length, dim=args.text_dim,
                                                num_layers=args.text_layers, num_heads=args.text_heads).to(device)
    params = [] if frozen_vae else list(vae.parameters())
    if unet is not None:
        params += list(unet.parameters()) + list(text_encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    step, best_loss, ema_unet = load_checkpoint(args.resume, vae, unet, text_encoder, optimizer, args)
    if args.init_from:
        load_checkpoint(args.init_from, vae, unet, text_encoder)
    if args.vae_checkpoint:
        checkpoint = torch.load(args.vae_checkpoint, map_location="cpu", weights_only=True)
        if bool(checkpoint.get("args", {}).get("ternary_qat", False)) != args.ternary_qat:
            raise ValueError("Match --ternary-qat to the VAE checkpoint so its latent space stays fixed")
        vae.load_state_dict(checkpoint["vae"])
        del checkpoint
    if args.ternary_qat:
        if unet is not None:
            enable_ternary_qat(unet)
        enable_ternary_qat(vae)
    if frozen_vae:
        vae.requires_grad_(False).eval()
    if args.no_ema:
        ema_unet.clear()

    betas = make_betas(args.num_train_timesteps, device)
    alphas_cumprod = torch.cumprod(1 - betas, dim=0)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(loader):
            video = batch["video"].to(device)
            b, t, c, h, w = video.shape
            with torch.amp.autocast("cuda", enabled=use_amp):
                flat = video.reshape(b * t, c, h, w)
                padded = F.pad(flat, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else flat
                with torch.set_grad_enabled(not frozen_vae):
                    mean, logvar = vae.encode(padded)
                    mean, logvar = mean.float(), logvar.float()
                    z = vae.sample(mean, logvar)
                    loss = 0.
                    if not frozen_vae:
                        recon = vae.decode(z)
                        recon_loss = F.l1_loss(recon[..., :h, :w], flat)
                        kl_loss = torch.mean(-0.5 * (1 + logvar - mean.square() - logvar.exp()))
                        loss = (1. if vae_only else args.recon_weight) * recon_loss + args.kl_weight * kl_loss
                if not vae_only:
                    latents = z.reshape(b, t, args.latent_channels, z.shape[-2], z.shape[-1]) * args.latent_scaling_factor
                    noise = torch.randn_like(latents)
                    if args.noise_offset > 0:
                        noise = noise + args.noise_offset * torch.randn(b, 1, args.latent_channels, 1, 1, device=device, dtype=latents.dtype)
                    train_noise = noise + args.input_perturbation * torch.randn_like(noise) if args.input_perturbation > 0 else noise
                    timesteps = torch.randint(0, args.num_train_timesteps, (b,), device=device)
                    noisy_latents, sqrt_a, sqrt_one_minus = add_noise(latents, train_noise, timesteps, alphas_cumprod)
                    texts = ["" if drop else text for text, drop in zip(batch["text"], (torch.rand(b) < args.cfg_dropout).tolist())]
                    context = text_encoder.encode(texts, device)
                    pred = unet(noisy_latents, timesteps, context, return_dict=False)
                    target = sqrt_a * noise - sqrt_one_minus * latents if args.prediction_type == "v_prediction" else noise
                    mse = F.mse_loss(pred, target, reduction="none").flatten(1).mean(dim=1)
                    weights = min_snr_weights(timesteps, alphas_cumprod, args.min_snr_gamma, args.prediction_type)
                    loss = loss + (mse * weights).mean()
                window = min(args.grad_accum_steps, len(loader) - batch_index // args.grad_accum_steps * args.grad_accum_steps)
                scaled_loss = loss / window
            scaler.scale(scaled_loss).backward()
            should_step = (batch_index + 1) % args.grad_accum_steps == 0 or (batch_index + 1) == len(loader)
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() < previous_scale:
                    continue
                step += 1
                if not args.no_ema and unet is not None:
                    update_ema(ema_unet, unet, args.ema_decay)
                loss_val = float(loss.detach().cpu())
                if loss_val < best_loss:
                    best_loss = loss_val
                    save_checkpoint(out_dir / "best.pt", vae, unet, text_encoder, optimizer, args, step, best_loss, None if args.no_ema else ema_unet)
                if args.save_every > 0 and step % args.save_every == 0:
                    save_checkpoint(out_dir / f"checkpoint_{step}.pt", vae, unet, text_encoder, optimizer, args, step, best_loss, None if args.no_ema else ema_unet)
                print(f"轮次 {epoch + 1}/{args.epochs} 步数 {step} 损失 {loss_val:.6f} 最优 {best_loss:.6f}")
    save_checkpoint(out_dir / "last.pt", vae, unet, text_encoder, optimizer, args, step, best_loss, None if args.no_ema else ema_unet)
    print(f"训练完成，检查点已保存到 {out_dir}")


if __name__ == "__main__":
    main()
