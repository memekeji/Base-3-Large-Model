from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import serve_video


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="验证生产三值视频模型的加载、生成和 MP4 输出链路")
    p.add_argument("--prompt", type=str, default="a cinematic shot of a person walking")
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--steps", type=int, default=2)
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

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError("MP4 无可读取帧")

    arr = np.stack(frames).astype(np.float32)
    pixel_std = float(arr.std())
    brightness = float(arr.mean())
    temporal_diff = 0.0
    if len(frames) > 1:
        temporal_diff = float(np.abs(np.diff(arr, axis=0)).mean())

    if not np.isfinite(arr).all():
        raise RuntimeError("MP4 帧存在非有限数值")
    if pixel_std < 0.5:
        raise RuntimeError(f"画面几乎无变化，疑似全黑/全白输出，std={pixel_std:.4f}")

    return {
        "path": str(path),
        "size": path.stat().st_size,
        "frames": len(frames),
        "width": int(arr.shape[2]),
        "height": int(arr.shape[1]),
        "pixel_std": round(pixel_std, 4),
        "brightness": round(brightness, 4),
        "temporal_diff": round(temporal_diff, 4),
    }


async def run_generation(args: argparse.Namespace) -> dict[str, Any]:
    serve_video.load_model()
    result = await serve_video.generate(
        frames=args.frames,
        w=args.width,
        h=args.height,
        steps=args.steps,
        seed=args.seed,
        prompt=args.prompt,
        guidance=args.guidance,
        guidance_rescale=args.guidance_rescale,
        dynamic_threshold=0.0,
    )
    if "error" in result:
        raise RuntimeError(str(result["error"]))
    filename = result.get("filename")
    if not filename:
        raise RuntimeError("生成接口没有返回 filename")
    mp4_path = OUTPUT_DIR / os.path.basename(str(filename))
    metrics = inspect_mp4(mp4_path)
    return {"generation": result, "metrics": metrics}


def main() -> None:
    args = build_argparser().parse_args()
    report = asyncio.run(run_generation(args))
    metrics = report["metrics"]
    print("生产模型自动验收通过")
    print(f"MP4: {metrics['path']}")
    print(f"大小: {metrics['size']} bytes")
    print(f"帧数: {metrics['frames']}")
    print(f"分辨率: {metrics['width']}x{metrics['height']}")
    print(f"像素标准差: {metrics['pixel_std']}")
    print(f"平均亮度: {metrics['brightness']}")
    print(f"时间变化: {metrics['temporal_diff']}")

    if not args.keep_output:
        Path(metrics["path"]).unlink(missing_ok=True)
        print("测试 MP4 已清理")


if __name__ == "__main__":
    main()
