from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".ogv"}
_ALLOWED_LICENSES = {"cc0", "cc-by", "cc-by-sa", "public-domain", "custom-commercial"}


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="导入开放许可视频数据并生成训练许可证清单")
    p.add_argument("--source", type=str, required=True)
    p.add_argument("--output", type=str, default="data/open_pretrain")
    p.add_argument("--label", type=str, default="open-license-video")
    p.add_argument("--license", type=str, required=True, choices=sorted(_ALLOWED_LICENSES))
    p.add_argument("--source-name", type=str, default="")
    p.add_argument("--source-url", type=str, default="")
    p.add_argument("--copy", action="store_true")
    p.add_argument("--max-videos", type=int, default=None)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    source = Path(args.source)
    output = Path(args.output)
    label = args.label.strip() or "open-license-video"
    if not source.exists():
        raise FileNotFoundError(f"源目录不存在：{source}")
    files = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in _VIDEO_EXTS)
    if args.max_videos is not None:
        files = files[: args.max_videos]
    if not files:
        raise FileNotFoundError(f"源目录没有可导入视频：{source}")

    target_dir = output / label
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "licenses.jsonl"
    imported = 0
    with open(manifest_path, "a", encoding="utf-8") as manifest:
        for src in files:
            dst = target_dir / src.name
            if args.copy:
                shutil.copy2(src, dst)
            else:
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                try:
                    dst.symlink_to(src.resolve())
                except OSError:
                    shutil.copy2(src, dst)
            item = {
                "path": dst.relative_to(output).as_posix(),
                "label": label,
                "license": args.license,
                "commercial_use": True,
                "training_allowed": True,
                "source_name": args.source_name,
                "source_url": args.source_url,
            }
            manifest.write(json.dumps(item, ensure_ascii=False) + "\n")
            imported += 1
    print(f"已导入 {imported} 个开放许可视频到 {output}")
    print(f"许可证清单：{manifest_path}")


if __name__ == "__main__":
    main()
