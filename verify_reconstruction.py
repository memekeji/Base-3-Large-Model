import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from trivita.model.vae import TernaryVAE
from trivita.training.dataset import VideoFolderDataset
from trivita.training.train import enable_ternary_qat
from trivita.training.trainable_model import TrainableVAE


@torch.inference_mode()
def measure_reconstruction(vae, dataset):
    device = next(vae.parameters()).device
    stride = vae.scale_factor
    frames = latents = 0
    psnr = first = second = 0.0
    for index in range(len(dataset)):
        for video in dataset[index]["video"].split(4):
            video = video.to(device)
            height, width = video.shape[-2:]
            padded = F.pad(video, (0, -width % stride, 0, -height % stride), mode="replicate")
            mean, logvar = vae.encode(padded)
            output = vae.decode(mean)[..., :height, :width]
            mse = (output.clamp(-1, 1) - video).square().flatten(1).mean(1) / 4
            psnr += (-10 * mse.clamp_min(1e-12).log10()).sum().item()
            frames += len(video)
            first += mean.sum(dtype=torch.float64).item()
            second += (mean.square() + logvar.clamp(-30, 20).exp()).sum(dtype=torch.float64).item()
            latents += mean.numel()
    variance = second / latents - (first / latents) ** 2
    if not math.isfinite(psnr) or not math.isfinite(variance) or variance <= 0:
        raise RuntimeError("Non-finite reconstruction or invalid latent variance")
    return psnr / frames, frames, 1 / math.sqrt(variance)


def main():
    parser = argparse.ArgumentParser(description="Measure deterministic VAE reconstruction on held-out video frames")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", nargs="+", type=Path, required=True)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--height", type=int, default=112)
    parser.add_argument("--frames", type=int, default=8, help="Uniformly distributed frames per video")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--estimate-scale", action="store_true", help="Report a scale estimate; use training data only")
    args = parser.parse_args()
    if min(args.width, args.height, args.frames) < 1:
        parser.error("Width, height and frames must be positive")
    dataset = VideoFolderDataset(args.data_root, args.height, args.frames, image_width=args.width)
    for path in args.checkpoint:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        settings = checkpoint["args"]
        ternary = checkpoint.get("format") == "ternary_int8_scale"
        vae_type = TernaryVAE if ternary else TrainableVAE
        vae = vae_type(base_channels=int(settings.get("vae_base_channels", 64)),
                       latent_channels=int(settings.get("latent_channels", 4)))
        state = ({key.removeprefix("vae."): value for key, value in checkpoint["model"].items()
                  if key.startswith("vae.")} if ternary else checkpoint["vae"])
        vae.load_state_dict(state)
        if not ternary and settings.get("ternary_qat"):
            enable_ternary_qat(vae)
        psnr, count, scale = measure_reconstruction(vae.to(args.device).eval(), dataset)
        print(f"{path}: {psnr:.2f} dB on {count} frames from {len(dataset)} videos")
        if args.estimate_scale:
            print(f"Estimated latent scaling factor: {scale:.6f}")


if __name__ == "__main__":
    main()
