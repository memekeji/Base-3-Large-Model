from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_ALLOWED_LICENSES = {"cc0", "cc-by", "cc-by-sa", "public-domain", "custom-commercial"}
_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".ogv"}


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="审计开放许可视频训练数据集")
    p.add_argument("--root", type=str, default="data/open_pretrain")
    p.add_argument("--min-readable-frames", type=int, default=2)
    p.add_argument("--min-bytes", type=int, default=1024)
    p.add_argument("--sample-frames", type=int, default=4)
    p.add_argument("--max-errors", type=int, default=50)
    return p


def load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"许可证清单不存在：{path}")
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            text = line.strip()
            if not text:
                continue
            try:
                item = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"许可证清单第 {line_no} 行不是合法 JSON") from exc
            item["_line"] = line_no
            rows.append(item)
    if not rows:
        raise RuntimeError("许可证清单为空，不能训练")
    return rows


def inspect_video(path: Path, sample_frames: int) -> dict[str, Any]:
    cap = cv2.VideoCapture(os.fsdecode(path))
    if not cap.isOpened():
        raise RuntimeError("OpenCV 无法打开视频")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    frames = []
    if total > 0:
        indices = np.linspace(0, max(total - 1, 0), sample_frames).round().astype(int).tolist()
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
    else:
        while len(frames) < sample_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError("视频没有可读取帧")

    arr = np.stack(frames).astype(np.float32)
    return {
        "frames_reported": total,
        "frames_read": len(frames),
        "width": width or int(arr.shape[2]),
        "height": height or int(arr.shape[1]),
        "fps": round(fps, 3),
        "pixel_std": round(float(arr.std()), 4),
        "brightness": round(float(arr.mean()), 4),
    }


def main() -> None:
    args = build_argparser().parse_args()
    root = Path(args.root)
    manifest_path = root / "licenses.jsonl"
    rows = load_manifest(manifest_path)

    errors: list[str] = []
    seen_paths: set[str] = set()
    labels: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    source_names: Counter[str] = Counter()
    ext_counts: Counter[str] = Counter()
    source_urls: defaultdict[str, int] = defaultdict(int)
    readable = 0
    total_bytes = 0
    widths: list[int] = []
    heights: list[int] = []
    frame_reads: list[int] = []

    for item in rows:
        line_no = int(item.get("_line", 0))
        rel = str(item.get("path", "")).replace("\\", "/").strip()
        license_name = str(item.get("license", "")).strip().lower()
        label = str(item.get("label", "")).strip() or "unlabeled"
        source_name = str(item.get("source_name", "")).strip() or "unknown"
        source_url = str(item.get("source_url", "")).strip()

        def add_error(msg: str) -> None:
            if len(errors) < args.max_errors:
                errors.append(f"第 {line_no} 行：{msg}")

        if not rel:
            add_error("缺少 path")
            continue
        rel_key = rel.lower()
        if rel_key in seen_paths:
            add_error(f"重复 path：{rel}")
            continue
        seen_paths.add(rel_key)

        if license_name not in _ALLOWED_LICENSES:
            add_error(f"许可证不在允许列表：{license_name}")
        if not bool(item.get("commercial_use", False)):
            add_error("commercial_use 不是 true")
        if not bool(item.get("training_allowed", False)):
            add_error("training_allowed 不是 true")
        if not source_url:
            add_error("缺少 source_url")

        path = root / rel
        if not path.exists():
            add_error(f"文件不存在：{rel}")
            continue
        if path.suffix.lower() not in _VIDEO_EXTS:
            add_error(f"不支持的视频扩展名：{path.suffix}")
            continue
        size = path.stat().st_size
        if size < args.min_bytes:
            add_error(f"文件过小：{size} bytes")
            continue

        try:
            info = inspect_video(path, args.sample_frames)
        except Exception as exc:
            add_error(f"视频不可读：{exc}")
            continue

        if int(info["frames_read"]) < args.min_readable_frames:
            add_error(f"可读取帧不足：{info['frames_read']}")
            continue
        if float(info["pixel_std"]) < 0.5:
            add_error(f"画面变化过低，疑似坏视频：std={info['pixel_std']}")
            continue

        readable += 1
        total_bytes += size
        labels[label] += 1
        licenses[license_name] += 1
        source_names[source_name] += 1
        source_urls[source_url] += 1
        ext_counts[path.suffix.lower()] += 1
        widths.append(int(info["width"]))
        heights.append(int(info["height"]))
        frame_reads.append(int(info["frames_read"]))

    print("开放许可视频数据集审计结果")
    print(f"根目录: {root}")
    print(f"清单条目: {len(rows)}")
    print(f"可训练视频: {readable}")
    print(f"总大小: {round(total_bytes / (1024 * 1024), 2)} MB")
    print(f"许可证分布: {dict(licenses)}")
    print(f"标签分布: {dict(labels)}")
    print(f"来源分布: {dict(source_names)}")
    print(f"格式分布: {dict(ext_counts)}")
    if widths and heights:
        print(f"分辨率范围: {min(widths)}x{min(heights)} 到 {max(widths)}x{max(heights)}")
    if frame_reads:
        print(f"抽样可读帧范围: {min(frame_reads)} 到 {max(frame_reads)}")

    duplicate_urls = {url: count for url, count in source_urls.items() if count > 1}
    if duplicate_urls:
        print(f"重复 source_url 数量: {len(duplicate_urls)}")

    if errors:
        print("审计失败，问题如下：")
        for err in errors:
            print(f"- {err}")
        raise SystemExit(1)

    print("审计通过：所有清单视频均满足当前训练准入要求")


if __name__ == "__main__":
    main()
