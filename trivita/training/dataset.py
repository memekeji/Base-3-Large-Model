from pathlib import Path
from typing import Dict, List, Optional, Sequence
import json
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
    ):
        self.root = Path(root)
        self.image_size = image_size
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
        commercial = bool(item.get("commercial_use", False))
        train_allowed = bool(item.get("training_allowed", False))
        if self.allowed_licenses and license_name not in self.allowed_licenses:
            return False
        return commercial and train_allowed

    def _scan(self, max_videos: Optional[int]) -> List[Dict[str, Path]]:
        if not self.root.exists():
            return []
        files = sorted(p for p in self.root.rglob("*") if p.is_file() and p.suffix.lower() in _VIDEO_EXTS)
        samples = []
        for path in files:
            if not self._license_allowed(path):
                continue
            rel = path.relative_to(self.root)
            label = rel.parts[0] if len(rel.parts) > 1 else path.stem
            samples.append({"path": path, "label": label})
            if max_videos is not None and len(samples) >= max_videos:
                break
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        item = self.samples[index]
        video = self._read_video(item["path"])
        video = self._sample_frames(video)
        video = self._resize(video)
        video = video.float().div(127.5).sub(1.0).clamp(-1.0, 1.0)
        return {"video": video, "text": item["label"]}

    def _read_video(self, path: Path) -> torch.Tensor:
        video_path = os.fsdecode(path)
        try:
            from torchvision.io import read_video

            frames, _, _ = read_video(video_path, pts_unit="sec", output_format="TCHW")
            if frames.numel() > 0:
                return frames
        except Exception:
            pass
        try:
            import cv2

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError("OpenCV 无法打开视频")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 0:
                indices = torch.linspace(0, max(total - 1, 0), self.num_frames).round().long().tolist()
                frames = []
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(torch.from_numpy(frame).permute(2, 0, 1).contiguous())
            else:
                frames = []
                while len(frames) < self.num_frames and cap.isOpened():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(torch.from_numpy(frame).permute(2, 0, 1).contiguous())
            cap.release()
            if frames:
                return torch.stack(frames)
        except Exception:
            pass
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
        video = video.float()
        return F.interpolate(video, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
