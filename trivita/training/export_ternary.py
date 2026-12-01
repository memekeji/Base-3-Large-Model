import argparse
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.nn.parameter import UninitializedParameter

from trivita.model.checkpoint import build_model
from trivita.ternary.tensor import _float_to_ternary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="导出三进制推理权重")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output", type=str, default="checkpoints/video_model_ternary.pt")
    p.add_argument("--calibrate-ternary", action="store_true", help="Fit per-layer thresholds and scales for a non-QAT checkpoint")
    return p


def _convert_tensor(weight: torch.Tensor, calibrate: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    weight = weight.detach().float().cpu()
    data, original_scale = _float_to_ternary(weight)
    scale = weight.new_tensor(original_scale)
    if calibrate:
        magnitude = weight.abs()
        mean = magnitude.mean()
        signs = weight.sign().to(torch.int8)
        best_error = (weight - data * scale).square().sum().item()
        # ponytail: small fixed threshold grid for PTQ, not an activation-aware calibration search.
        for ratio in (0.3, 0.5, 0.65, 0.8, 1.0, 1.25):
            active = magnitude > mean * ratio
            candidate_scale = (magnitude * active).sum() / active.sum().clamp_min(1)
            candidate = signs * active
            error = (weight - candidate * candidate_scale).square().sum().item()
            if error < best_error:
                data, scale, best_error = candidate, candidate_scale, error
    return data, scale


def _copy_float_to_ternary(float_state: Dict[str, torch.Tensor], ternary_model: nn.Module,
                          *, calibrate: bool = False) -> Dict[str, torch.Tensor]:
    target = ternary_model.state_dict()
    result = {}
    for name, value in float_state.items():
        if not torch.is_tensor(value) or isinstance(value, UninitializedParameter):
            continue
        if name.endswith(".weight"):
            base = name[: -len(".weight")]
            data_key = base + ".weight_data"
            scale_key = base + ".weight_scale_val"
            if data_key in target and scale_key in target and target[data_key].shape == value.shape:
                data, scale = _convert_tensor(value, calibrate)
                result[data_key] = data
                result[scale_key] = scale
                continue
        if name in target and target[name].shape == value.shape:
            result[name] = value.detach().cpu().to(dtype=target[name].dtype)
    missing = target.keys() - result.keys()
    if missing:
        raise ValueError("检查点权重缺失或形状不匹配: " + ", ".join(sorted(missing)))
    return result


def main() -> None:
    args = build_argparser().parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    ckpt_args = ckpt.get("args", {})
    if ckpt_args.get("stage") == "vae":
        raise ValueError("This checkpoint contains only VAE weights; train the diffusion stage before export")
    if args.calibrate_ternary and ckpt_args.get("ternary_qat"):
        raise ValueError("QAT export must use the quantization rule used during training")
    model = build_model(ckpt_args)
    unet_float = ckpt.get("ema_unet")
    if unet_float is None:
        unet_float = ckpt.get("unet")
    if unet_float is None:
        raise KeyError("检查点缺少 unet 或 ema_unet 权重，无法导出。")
    model.unet.load_state_dict(_copy_float_to_ternary(unet_float, model.unet, calibrate=args.calibrate_ternary))
    model.vae.load_state_dict(_copy_float_to_ternary(ckpt["vae"], model.vae, calibrate=args.calibrate_ternary))
    output = Path(args.output)
    if output.resolve() == Path(args.checkpoint).resolve():
        raise ValueError("Use a distinct output path for the exported weights")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "text_encoder": ckpt["text_encoder"],
            "args": ckpt_args,
            "best_loss": ckpt.get("best_loss"),
            "format": "ternary_int8_scale",
            "calibrated": args.calibrate_ternary,
        },
        temporary,
    )
    temporary.replace(output)
    print(f"导出完成：{output}")


if __name__ == "__main__":
    main()
