"""Validate licensed video-caption records and make source-isolated Wan metadata."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath


VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".ogv", ".webm"}


def _read_records(manifest, media_root):
    records = []
    seen = set()
    seen_content = set()
    root = media_root.resolve()
    with manifest.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on manifest line {line_number}") from exc
            relative = str(item.get("path", "")).replace("\\", "/").strip()
            path = PurePosixPath(relative)
            if (not relative or path.is_absolute() or PureWindowsPath(relative).is_absolute()
                    or ".." in path.parts or Path(relative).suffix.lower() not in VIDEO_EXTENSIONS):
                raise ValueError(f"Invalid relative video path on manifest line {line_number}")
            video = (root / Path(*path.parts)).resolve()
            if not video.is_relative_to(root) or not video.is_file():
                raise ValueError(f"Video is missing or outside the media root: {relative}")
            if relative.casefold() in seen:
                raise ValueError(f"Duplicate video path: {relative}")
            digest = hashlib.sha256()
            with video.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 << 20), b""):
                    digest.update(chunk)
            if digest.digest() in seen_content:
                raise ValueError(f"Duplicate video content: {relative}")
            if item.get("commercial_use") is not True or item.get("training_allowed") is not True:
                raise ValueError(f"Manifest does not permit commercial training: {relative}")
            if not str(item.get("license", "")).strip():
                raise ValueError(f"Missing license identifier: {relative}")
            caption = item.get("caption")
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f"Missing caption: {relative}")
            source_id = str(item.get("source_id") or item.get("source_url") or "").strip()
            if not source_id:
                raise ValueError(f"Missing source_id or source_url: {relative}")
            seen.add(relative.casefold())
            seen_content.add(digest.digest())
            records.append({"video": relative, "prompt": caption.strip(), "source_id": source_id})
    if len(records) < 2 or len({row["source_id"] for row in records}) < 2:
        raise ValueError("At least two licensed, captioned source groups are required for a held-out split")
    return records


def _write_metadata(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=("video", "prompt"), lineterminator="\n")
        writer.writeheader()
        writer.writerows({"video": row["video"], "prompt": row["prompt"]} for row in rows)
    return temporary


def prepare_dataset(manifest, media_root, output_dir, *, validation_fraction=0.1, seed=42, overwrite=False):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    manifest, media_root, output_dir = Path(manifest), Path(media_root), Path(output_dir)
    if not manifest.is_file() or not media_root.is_dir():
        raise FileNotFoundError("Manifest and media root must exist")
    records = _read_records(manifest, media_root)
    sources = sorted({row["source_id"] for row in records},
                     key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).digest())
    validation_count = min(len(sources) - 1, max(1, round(len(sources) * validation_fraction)))
    validation_sources = set(sources[:validation_count])
    splits = {
        "train": [row for row in records if row["source_id"] not in validation_sources],
        "validation": [row for row in records if row["source_id"] in validation_sources],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: output_dir / f"{name}.csv" for name in splits}
    if not overwrite and any(path.exists() for path in paths.values()):
        raise FileExistsError("Prepared metadata already exists; choose a new output directory or pass --overwrite")
    staged = {name: _write_metadata(output_dir / f"{name}.csv", rows) for name, rows in splits.items()}
    try:
        for name, path in paths.items():
            staged[name].replace(path)
    except BaseException:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)
        raise
    return paths | {"train_count": len(splits["train"]), "validation_count": len(splits["validation"]),
                    "source_groups": len(sources), "validation_groups": validation_count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        result = prepare_dataset(args.manifest, args.media_root, args.output_dir,
                                 validation_fraction=args.validation_fraction, seed=args.seed,
                                 overwrite=args.overwrite)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in result.items()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
