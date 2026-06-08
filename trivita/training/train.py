import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch.nn.parameter import UninitializedParameter
from torch.utils.data import DataLoader

from .dataset import VideoFolderDataset
from .text_encoder import TextEncoderWithTokenizer
from .trainable_model import TrainableUNet, TrainableVAE


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="自研视频扩散训练")
    p.add_argument("--data-root", type=str, default="data/videos_train")
    p.add_argument("--output-dir", type=str, default="checkpoints_train")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--image-size", type=int, default=256)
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
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--kl-weight", type=float, default=1e-6)
    p.add_argument("--recon-weight", type=float, default=0.1)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def make_betas(n: int, device: torch.device) -> torch.Tensor:
    return torch.linspace(0.00085, 0.012, n, device=device)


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


def update_ema(ema_state: Dict[str, torch.Tensor], model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for name, value in model.state_dict().items():
            if isinstance(value, UninitializedParameter):
                continue
            if not torch.is_floating_point(value):
                ema_state[name] = value.detach().clone()
            elif name in ema_state:
                ema_state[name].mul_(decay).add_(value.detach(), alpha=1 - decay)
            else:
                ema_state[name] = value.detach().clone()


def initialized_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if not isinstance(v, UninitializedParameter)
    }


def save_checkpoint(path: Path, vae, unet, text_encoder, optimizer, args, step: int, best_loss: float, ema_unet=None) -> None:
    payload = {
        "vae": initialized_state_dict(vae),
        "unet": initialized_state_dict(unet),
        "text_encoder": initialized_state_dict(text_encoder),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
        "step": step,
        "best_loss": best_loss,
    }
    if ema_unet is not None:
        payload["ema_unet"] = ema_unet
    torch.save(payload, path)
    torch.save(initialized_state_dict(text_encoder), path.with_name("text_encoder.pt"))
    with open(path.with_suffix(".args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)


def load_checkpoint(path: str, vae, unet, text_encoder, optimizer=None) -> Tuple[int, float, Dict[str, torch.Tensor]]:
    if not path:
        return 0, math.inf, {}
    ckpt = torch.load(path, map_location="cpu")
    vae.load_state_dict(ckpt.get("vae", {}), strict=False)
    unet.load_state_dict(ckpt.get("unet", {}), strict=False)
    text_encoder.load_state_dict(ckpt.get("text_encoder", {}), strict=False)
    if optimizer is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except ValueError:
            print("优化器状态与当前模型不兼容，已跳过加载。")
    return int(ckpt.get("step", 0)), float(ckpt.get("best_loss", math.inf)), ckpt.get("ema_unet", {})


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
    channel_mult = parse_int_tuple(args.channel_mult)
    attention_levels = parse_int_tuple(args.attention_levels)
    allowed_licenses = parse_str_set(args.allowed_licenses)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dataset = VideoFolderDataset(
        args.data_root,
        args.image_size,
        args.num_frames,
        args.max_videos,
        require_license=args.require_license,
        allowed_licenses=allowed_licenses,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate, drop_last=False)
    if len(loader) == 0:
        raise RuntimeError("训练数据为空，无法开始训练。")

    vae = TrainableVAE(latent_channels=args.latent_channels, base_channels=args.vae_base_channels).to(device)
    unet = TrainableUNet(
        in_channels=args.latent_channels,
        out_channels=args.latent_channels,
        model_channels=args.model_channels,
        num_frames=args.num_frames,
        channel_mult=channel_mult,
        num_res_blocks=args.num_res_blocks,
        attention_levels=attention_levels,
        cross_attention_dim=args.text_dim,
    ).to(device)
    text_encoder = TextEncoderWithTokenizer(max_length=args.max_text_length, dim=args.text_dim, num_layers=args.text_layers, num_heads=args.text_heads).to(device)
    params = list(vae.parameters()) + list(unet.parameters()) + list(text_encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    step, best_loss, ema_unet = load_checkpoint(args.resume, vae, unet, text_encoder, optimizer)
    if not ema_unet and not args.no_ema:
        ema_unet = {
            k: v.detach().clone()
            for k, v in unet.state_dict().items()
            if not isinstance(v, UninitializedParameter)
        }

    betas = make_betas(args.num_train_timesteps, device)
    alphas_cumprod = torch.cumprod(1 - betas, dim=0)
    out_dir = Path(args.output_dir)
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
                mean, logvar = vae.encode(flat)
                z = vae.sample(mean, logvar)
                recon = vae.decode(z)
                recon_loss = F.l1_loss(recon, flat)
                kl_loss = torch.mean(-0.5 * (1 + logvar - mean.pow(2) - logvar.exp()))
                latents = z.reshape(b, t, args.latent_channels, z.shape[-2], z.shape[-1]) * args.latent_scaling_factor
                noise = torch.randn_like(latents)
                if args.noise_offset > 0:
                    noise = noise + args.noise_offset * torch.randn(b, 1, args.latent_channels, 1, 1, device=device, dtype=latents.dtype)
                train_noise = noise
                if args.input_perturbation > 0:
                    train_noise = noise + args.input_perturbation * torch.randn_like(noise)
                timesteps = torch.randint(0, args.num_train_timesteps, (b,), device=device)
                noisy_latents, sqrt_a, sqrt_one_minus = add_noise(latents, train_noise, timesteps, alphas_cumprod)
                texts = ["" if torch.rand((), device=device).item() < args.cfg_dropout else x for x in batch["text"]]
                context = text_encoder.encode(texts, device)
                pred = unet(noisy_latents, timesteps, encoder_hidden_states=context, return_dict=True)["sample"]
                target = sqrt_a * noise - sqrt_one_minus * latents if args.prediction_type == "v_prediction" else noise
                per_sample_loss = F.mse_loss(pred, target, reduction="none").flatten(1).mean(dim=1)
                snr_weights = min_snr_weights(timesteps, alphas_cumprod, args.min_snr_gamma, args.prediction_type)
                diffusion_loss = (per_sample_loss * snr_weights).mean()
                loss = diffusion_loss + args.recon_weight * recon_loss + args.kl_weight * kl_loss
                scaled_loss = loss / max(1, args.grad_accum_steps)
            scaler.scale(scaled_loss).backward()
            should_step = (batch_index + 1) % max(1, args.grad_accum_steps) == 0 or (batch_index + 1) == len(loader)
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if not args.no_ema:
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
