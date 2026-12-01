from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from trivita.api.video import encode_mp4
from trivita.model.checkpoint import load_model


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "checkpoints_production" / "video_model_ternary.pt"


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="验证三值视频模型的加载、生成、显存和 MP4 输出链路")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--float-checkpoint", action="store_true", help="Evaluate a non-QAT training checkpoint before export")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--prompt", type=str, default="a cinematic shot of a person walking")
    p.add_argument("--frames", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--fps", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--hd10", action="store_true", help="Use 1280x720, 240 frames, 24 FPS")
    p.add_argument("--window-frames", type=int)
    p.add_argument("--overlap-frames", type=int)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--guidance-rescale", type=float, default=0.0)
    p.add_argument("--keep-output", action="store_true")
    return p


def inspect_mp4(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"MP4 文件不存在：{path}")
    if path.stat().st_size <= 0:
        raise RuntimeError(f"MP4 文件为空：{path}")

    cap = cv2.VideoCapture(os.fsdecode(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV 无法打开 MP4：{path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    count = pixels = 0
    total = squares = difference = 0.0
    previous = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            count += 1
            pixels += frame.size
            total += frame.sum(dtype=np.float64)
            flat = frame.astype(np.float32)
            squares += np.square(flat).sum(dtype=np.float64)
            if previous is not None:
                difference += np.abs(flat - previous).sum(dtype=np.float64)
            previous = flat
    finally:
        cap.release()

    if not count:
        raise RuntimeError("MP4 无可读取帧")
    if not math.isfinite(fps) or fps <= 0:
        raise RuntimeError("MP4 无有效帧率")
    brightness = total / pixels
    pixel_std = math.sqrt(max(0.0, squares / pixels - brightness**2))
    temporal_diff = difference / (previous.size * (count - 1)) if count > 1 else 0.0
    if pixel_std < 0.5:
        raise RuntimeError(f"画面几乎无变化，疑似全黑/全白输出，std={pixel_std:.4f}")

    return {
        "path": str(path),
        "size": path.stat().st_size,
        "frames": count,
        "width": width,
        "height": height,
        "fps": fps,
        "duration": count / fps,
        "pixel_std": round(pixel_std, 4),
        "brightness": round(brightness, 4),
        "temporal_diff": round(temporal_diff, 4),
    }


def run_generation(args: argparse.Namespace) -> dict[str, Any]:
    model, encoder = load_model(args.checkpoint, args.device, fp16=not args.fp32, float_weights=args.float_checkpoint)
    device = model.device
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.inference_mode():
        prompt_embeds = encoder.encode([args.prompt])
    latents = model.generate_latents(
        prompt_embeds, height=args.height, width=args.width, num_frames=args.frames,
        num_inference_steps=args.steps, guidance_scale=args.guidance, guidance_rescale=args.guidance_rescale,
        generator=torch.Generator(device=device).manual_seed(args.seed),
        window_frames=args.window_frames, overlap_frames=args.overlap_frames,
    )
    mp4_path = encode_mp4(model.decode_frames(latents, args.height, args.width), args.fps)
    elapsed = time.perf_counter() - start
    try:
        metrics = inspect_mp4(mp4_path)
        if (metrics["frames"], metrics["width"], metrics["height"]) != (args.frames, args.width, args.height):
            raise RuntimeError("Encoded video does not match the requested frame count and dimensions")
        if not math.isclose(metrics["fps"], args.fps, abs_tol=0.01):
            raise RuntimeError("Encoded video does not match the requested frame rate")
        if device.type == "cuda":
            metrics["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
            metrics["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
    finally:
        if not args.keep_output:
            mp4_path.unlink(missing_ok=True)
    return {"elapsed": elapsed, "metrics": metrics}


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()
    for key, standard, hd10 in zip(("width", "height", "frames", "fps"), (64, 64, 4, 8), (1280, 720, 240, 24)):
        value = getattr(args, key)
        if args.hd10 and value not in (None, hd10):
            parser.error(f"--hd10 requires --{key} {hd10}")
        setattr(args, key, (hd10 if args.hd10 else standard) if value is None else value)
    args.steps = (25 if args.hd10 else 2) if args.steps is None else args.steps
    if min(args.width, args.height, args.frames, args.fps, args.steps) <= 0 or args.width % 2 or args.height % 2:
        parser.error("Dimensions must be positive and even; frames, FPS, and steps must be positive")
    report = run_generation(args)
    metrics = report["metrics"]
    print("生成与 MP4 冒烟测试通过（不代表画质验收）")
    print(f"MP4: {metrics['path']}")
    print(f"大小: {metrics['size']} bytes")
    print(f"帧数: {metrics['frames']}")
    print(f"分辨率: {metrics['width']}x{metrics['height']}")
    print(f"帧率 / 时长: {metrics['fps']:g} FPS / {metrics['duration']:.3f} s")
    print(f"像素标准差: {metrics['pixel_std']}")
    print(f"平均亮度: {metrics['brightness']}")
    print(f"时间变化: {metrics['temporal_diff']}")

    if "peak_allocated_mib" in metrics:
        print(f"CUDA peak allocated / reserved: {metrics['peak_allocated_mib']:.2f} / {metrics['peak_reserved_mib']:.2f} MiB")
    print(f"生成与编码耗时: {report['elapsed']:.1f} s")


if __name__ == "__main__":
    main()
