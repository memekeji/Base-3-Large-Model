from pathlib import Path

import torch

from .diffusion import TernaryVideoDiffusion
from .scheduler import DDIMScheduler
from .unet import TernaryVideoUNet
from .vae import TernaryVAE
from ..training.text_encoder import TextEncoderWithTokenizer
from ..training.trainable_model import TrainableUNet, TrainableVAE


def int_tuple(value):
    return tuple(int(x) for x in (value if isinstance(value, (list, tuple)) else value.split(",")) if str(x).strip())


def build_model(args, *, float_weights=False):
    channels = int(args.get("latent_channels", 4))
    frames = int(args.get("num_frames", 16))
    text_dim = int(args.get("text_dim", args.get("cross_attention_dim", 320)))
    vae_type, unet_type = (TrainableVAE, TrainableUNet) if float_weights else (TernaryVAE, TernaryVideoUNet)
    vae = vae_type(latent_channels=channels, base_channels=int(args.get("vae_base_channels", 64)))
    unet = unet_type(
        in_channels=channels, out_channels=channels, num_frames=frames,
        model_channels=int(args.get("model_channels", 320)),
        channel_mult=int_tuple(args.get("channel_mult", "1,2,4,4")),
        num_res_blocks=int(args.get("num_res_blocks", 2)),
        attention_levels=int_tuple(args.get("attention_levels", "1,2,3")),
        cross_attention_dim=text_dim,
    )
    scheduler = DDIMScheduler(num_train_timesteps=int(args.get("num_train_timesteps", 1000)),
                              prediction_type=args.get("prediction_type", "v_prediction"))
    model = TernaryVideoDiffusion(vae, unet, scheduler, channels, frames, text_dim)
    model.vae_scaling_factor = float(args.get("latent_scaling_factor", 0.18215))
    return model


def load_model(path, device="auto", fp16=True, *, float_weights=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    args = checkpoint["args"]
    if float_weights:
        if args.get("ternary_qat") or not {"vae", "unet", "text_encoder"} <= checkpoint.keys():
            raise ValueError("Expected a full non-QAT training checkpoint for float inference")
        model = build_model(args, float_weights=True)
        model.vae.load_state_dict(checkpoint["vae"])
        model.unet.load_state_dict(checkpoint.get("ema_unet") or checkpoint["unet"])
    else:
        if checkpoint.get("format") != "ternary_int8_scale":
            raise ValueError("Expected a ternary_int8_scale checkpoint; export the training weights first")
        model = build_model(args)
        for key, tensor in checkpoint["model"].items():
            if key.endswith(".weight_data") and (tensor.dtype != torch.int8 or tensor.min() < -1 or tensor.max() > 1):
                raise ValueError(f"Invalid ternary weights: {key}")
        model.load_state_dict(checkpoint["model"], strict=True)

    encoder_state = checkpoint.get("text_encoder")
    if encoder_state is None:
        sidecar = torch.load(path.with_name("text_encoder.pt"), map_location="cpu", weights_only=True)
        encoder_state = sidecar.get("model", sidecar)
    encoder = TextEncoderWithTokenizer(max_length=int(args.get("max_text_length", 77)),
                                       dim=model.cross_attention_dim,
                                       num_layers=int(args.get("text_layers", 4)),
                                       num_heads=int(args.get("text_heads", 8)))
    encoder.load_state_dict(encoder_state, strict=True)
    if fp16 and device.type == "cuda":
        model.half()
    return model.to(device).eval(), encoder.to(device).eval()
