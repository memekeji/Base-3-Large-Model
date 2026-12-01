from pathlib import Path
from typing import Dict, List, Optional, Sequence
import json
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".ogv"}


class VideoFolderDataset(Dataset):
    def __init__(
        self,
        root: str = "data/videos_train",
        image_size: int = 256,
        num_frames: int = 16,
        max_videos: Optional[int] = None,
        require_license: bool = True,
        allowed_licenses: Optional[Sequence[str]] = None,
        image_width: Optional[int] = None,
        clip_fps: Optional[float] = None,
        require_caption: bool = False,
    ):
        if clip_fps is not None and (not math.isfinite(clip_fps) or clip_fps <= 0):
            raise ValueError("clip_fps must be positive and finite")
        self.root = Path(root)
        self.image_size = image_size
        self.image_width = image_width
        self.clip_fps = clip_fps
        self.require_caption = require_caption
        self.num_frames = num_frames
        self.require_license = require_license
        self.allowed_licenses = {x.lower() for x in (allowed_licenses or [])}
        self.license_index = self._load_license_index()
        self.samples = self._scan(max_videos)
        if not self.samples:
            raise FileNotFoundError(
                f"未在 {self.root} 找到可训练视频。请放置 class/video.mp4 或普通 mp4 文件，并确保许可证清单允许用于训练。"
            )

    def _load_license_index(self) -> Dict[str, Dict[str, str]]:
        manifest = self.root / "licenses.jsonl"
        if not manifest.exists():
            return {}
        index: Dict[str, Dict[str, str]] = {}
        with open(manifest, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"许可证清单第 {line_no} 行不是合法 JSON。") from exc
                rel_path = str(item.get("path", "")).replace("\\", "/")
                license_name = str(item.get("license", "")).strip()
                if not rel_path or not license_name:
                    raise ValueError(f"许可证清单第 {line_no} 行缺少 path 或 license。")
                index[rel_path.lower()] = item
        return index

    def _license_allowed(self, path: Path) -> bool:
        if not self.require_license:
            return True
        rel = path.relative_to(self.root).as_posix().lower()
        item = self.license_index.get(rel)
        if item is None:
            return False
        license_name = str(item.get("license", "")).strip().lower()
        commercial = item.get("commercial_use") is True
        train_allowed = item.get("training_allowed") is True
        if self.allowed_licenses and license_name not in self.allowed_licenses:
            return False
        return commercial and train_allowed

    def _scan(self, max_videos: Optional[int]) -> List[Dict[str, Path | str]]:
        if not self.root.exists():
            return []
        files = sorted(p for p in self.root.rglob("*") if p.is_file() and p.suffix.lower() in _VIDEO_EXTS)
        samples = []
        for path in files:
            if not self._license_allowed(path):
                continue
            rel = path.relative_to(self.root)
            label = rel.parts[0] if len(rel.parts) > 1 else path.stem
            caption = self.license_index.get(rel.as_posix().lower(), {}).get("caption")
            caption = caption.strip() if isinstance(caption, str) else ""
            if self.require_caption and not caption:
                raise ValueError(f"Missing caption: {rel.as_posix()}")
            samples.append({"path": path, "label": caption or label})
            if max_videos is not None and len(samples) >= max_videos:
                break
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        item = self.samples[index]
        video = self._read_video(item["path"])
        if self.clip_fps is None:
            video = self._sample_frames(video)
        video = self._resize(video)
        video = video.float().div(127.5).sub(1.0).clamp(-1.0, 1.0)
        return {"video": video, "text": item["label"]}

    def _read_video(self, path: Path) -> torch.Tensor:
        video_path = os.fsdecode(path)
        try:
            import cv2

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError("OpenCV 无法打开视频")
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                indices = torch.linspace(0, total - 1, self.num_frames).round().long().tolist() if total > 0 else None
                if self.clip_fps is not None:
                    # ponytail: nominal FPS assumes CFR input; normalize VFR sources before training.
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if not math.isfinite(fps) or fps <= 0 or fps + 0.05 < self.clip_fps:
                        raise RuntimeError(f"source FPS {fps:g} is below the requested {self.clip_fps:g}")
                    offsets = torch.arange(self.num_frames, dtype=torch.float64).mul_(fps / self.clip_fps).round().long()
                    starts = total - offsets[-1].item()
                    if starts <= 0:
                        raise RuntimeError("clip too short for the requested frame count and FPS")
                    indices = (offsets + torch.randint(starts, ()).item()).tolist()
                frames = []
                for index in range(self.num_frames):
                    if indices is not None:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, indices[index])
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(torch.from_numpy(frame).permute(2, 0, 1).contiguous())
            finally:
                cap.release()
            if self.clip_fps is not None and len(frames) != self.num_frames:
                raise RuntimeError("could not decode every requested clip frame")
            if frames:
                return torch.stack(frames)
        except Exception as exc:
            if self.clip_fps is not None:
                raise RuntimeError(f"Cannot load fixed-rate clip {path}: {exc}") from exc
        try:
            import imageio.v3 as iio

            frames = []
            for frame in iio.imiter(video_path):
                if frame.ndim != 3:
                    continue
                if frame.shape[-1] > 3:
                    frame = frame[..., :3]
                frames.append(torch.from_numpy(frame).permute(2, 0, 1).contiguous())
                if len(frames) >= self.num_frames:
                    break
            if frames:
                return torch.stack(frames)
        except Exception as exc:
            raise RuntimeError(f"读取视频失败：{path}，原因：{exc}") from exc
        raise RuntimeError(f"读取视频失败：{path}")

    def _sample_frames(self, video: torch.Tensor) -> torch.Tensor:
        if video.dim() != 4 or video.shape[0] == 0:
            raise RuntimeError("视频帧为空或形状非法")
        total = video.shape[0]
        if total >= self.num_frames:
            idx = torch.linspace(0, total - 1, self.num_frames).round().long()
        else:
            idx = torch.arange(self.num_frames).clamp(max=total - 1)
        return video[idx]

    def _resize(self, video: torch.Tensor) -> torch.Tensor:
        height = self.image_size
        width = height if self.image_width is None else self.image_width
        if self.image_width is not None:
            source_h, source_w = video.shape[-2:]
            crop_h = min(source_h, max(1, source_w * height // width))
            crop_w = min(source_w, max(1, source_h * width // height))
            top, left = (source_h - crop_h) // 2, (source_w - crop_w) // 2
            video = video[..., top:top + crop_h, left:left + crop_w]
        return F.interpolate(video.float(), size=(height, width), mode="bilinear", align_corners=False, antialias=True)
