import argparse
import shutil
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.nn.parameter import UninitializedParameter

from trivita.model.diffusion import TernaryVideoDiffusion
from trivita.model.unet import TernaryVideoUNet
from trivita.model.vae import TernaryVAE
from trivita.ternary.tensor import _float_to_ternary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="导出三进制推理权重")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output", type=str, default="checkpoints/video_model_ternary.pt")
    return p


def _convert_tensor(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    data, scale = _float_to_ternary(weight.detach().float().cpu())
    return data, torch.tensor(scale, dtype=torch.float32)


def _candidate_names(name: str):
    yield name
    if name.endswith(".weight"):
        base = name[: -len(".weight")]
        yield base + ".weight_data"
        yield base + ".weight_scale_val"


def _validate_skip_proj_state(source: Dict[str, torch.Tensor], target: Dict[str, torch.Tensor]) -> None:
    missing = []
    for key in target:
        if ".skip_proj." not in key:
            continue
        if key in source:
            continue
        if key.endswith(".weight_data"):
            weight_key = key[: -len(".weight_data")] + ".weight"
            if weight_key in source:
                continue
        if key.endswith(".weight_scale_val"):
            weight_key = key[: -len(".weight_scale_val")] + ".weight"
            if weight_key in source:
                continue
        missing.append(key)
    if missing:
        raise KeyError("检查点缺少跳连对齐权重，无法导出: " + ", ".join(missing))


def _copy_float_to_ternary(float_state: Dict[str, torch.Tensor], ternary_model: nn.Module) -> Dict[str, torch.Tensor]:
    target = ternary_model.state_dict()
    _validate_skip_proj_state(float_state, target)
    result = {k: v.detach().clone() for k, v in target.items()}
    for name, value in float_state.items():
        if not torch.is_tensor(value) or isinstance(value, UninitializedParameter):
            continue
        if name.endswith(".weight"):
            base = name[: -len(".weight")]
            data_key = base + ".weight_data"
            scale_key = base + ".weight_scale_val"
            if data_key in result and scale_key in result and result[data_key].shape == value.shape:
                data, scale = _convert_tensor(value)
                result[data_key] = data.to(dtype=result[data_key].dtype)
                result[scale_key] = scale.to(dtype=result[scale_key].dtype)
                continue
        if name in result and result[name].shape == value.shape:
            result[name] = value.detach().cpu().to(dtype=result[name].dtype)
    return result


def parse_int_tuple(value, default):
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return tuple(int(x) for x in value)
    if not str(value).strip():
        return tuple()
    return tuple(int(x.strip()) for x in str(value).split(",") if x.strip())


def main() -> None:
    args = build_argparser().parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = ckpt.get("args", {})
    latent_channels = int(ckpt_args.get("latent_channels", 4))
    num_frames = int(ckpt_args.get("num_frames", 16))
    model_channels = int(ckpt_args.get("model_channels", 320))
    text_dim = int(ckpt_args.get("text_dim", ckpt_args.get("cross_attention_dim", 320)))
    vae_base = int(ckpt_args.get("vae_base_channels", 64))
    channel_mult = parse_int_tuple(ckpt_args.get("channel_mult"), (1, 2, 4, 4))
    num_res_blocks = int(ckpt_args.get("num_res_blocks", 2))
    attention_levels = parse_int_tuple(ckpt_args.get("attention_levels"), (1, 2, 3))
    unet = TernaryVideoUNet(
        in_channels=latent_channels,
        out_channels=latent_channels,
        model_channels=model_channels,
        num_frames=num_frames,
        channel_mult=channel_mult,
        num_res_blocks=num_res_blocks,
        attention_levels=attention_levels,
        cross_attention_dim=text_dim,
    )
    vae = TernaryVAE(in_channels=3, latent_channels=latent_channels, base_channels=vae_base)
    model = TernaryVideoDiffusion(vae=vae, unet=unet, latent_channels=latent_channels, num_frames=num_frames, cross_attention_dim=text_dim)
    unet_float = ckpt.get("ema_unet")
    if unet_float is None:
        unet_float = ckpt.get("unet")
    if unet_float is None:
        raise KeyError("检查点缺少 unet 或 ema_unet 权重，无法导出。")
    model.unet.load_state_dict(_copy_float_to_ternary(unet_float, model.unet), strict=False)
    if "vae" in ckpt:
        model.vae.load_state_dict(_copy_float_to_ternary(ckpt["vae"], model.vae), strict=False)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "unet": model.unet.state_dict(),
            "vae": model.vae.state_dict(),
            "args": ckpt_args,
            "best_loss": ckpt.get("best_loss"),
            "prediction_type": ckpt_args.get("prediction_type", "v_prediction"),
            "format": "ternary_int8_scale",
        },
        output,
    )
    legacy_output = output.parent / "legacy_ternary.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "unet": model.unet.state_dict(),
            "vae": model.vae.state_dict(),
            "args": ckpt_args,
            "best_loss": ckpt.get("best_loss"),
            "prediction_type": ckpt_args.get("prediction_type", "v_prediction"),
            "format": "ternary_int8_scale",
        },
        legacy_output,
    )
    text_out = output.with_name("text_encoder.pt")
    if "text_encoder" in ckpt:
        torch.save(ckpt["text_encoder"], text_out)
    else:
        src = Path(args.checkpoint).with_name("text_encoder.pt")
        if src.exists():
            shutil.copyfile(src, text_out)
    print(f"导出完成：{output}")


if __name__ == "__main__":
    main()
