from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

_ALLOWED_LICENSES = {"CC BY 4.0": "cc-by"}
_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".ogv"}


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="从 Mendeley Data 下载开放许可视频数据并导入训练集")
    p.add_argument("--dataset-id", type=str, default="mp5zn2r6rd")
    p.add_argument("--file-name", type=str, default="Animal Final.zip")
    p.add_argument("--output", type=str, default="data/open_pretrain")
    p.add_argument("--work-dir", type=str, default="data/_downloads")
    p.add_argument("--label", type=str, default="mendeley-animal-action")
    p.add_argument("--max-videos", type=int, default=None)
    p.add_argument("--keep-archive", action="store_true")
    return p


def fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "open-license-video-dataset-builder/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download(url: str, path: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "open-license-video-dataset-builder/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(path, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)


def safe_name(value: str) -> str:
    return "".join("_" if c in '\\/:*?\"<>|' else c for c in value).strip()[:160]


def main() -> None:
    args = build_argparser().parse_args()
    meta_url = f"https://data.mendeley.com/public-api/datasets/{args.dataset_id}"
    meta = fetch_json(meta_url)

    licence = ((meta.get("data_licence") or {}).get("short_name") or "").strip()
    normalized_license = _ALLOWED_LICENSES.get(licence)
    if not normalized_license:
        raise RuntimeError(f"数据集许可证不在允许列表：{licence}")

    source_url = str((meta.get("links") or {}).get("view") or f"https://data.mendeley.com/datasets/{args.dataset_id}")
    doi = str(((meta.get("doi") or {}).get("id")) or "")
    dataset_name = str(meta.get("name") or args.dataset_id)

    selected = None
    for item in meta.get("files", []):
        if str(item.get("filename", "")).lower() == args.file_name.lower():
            selected = item
            break
    if selected is None:
        available = ", ".join(str(x.get("filename", "")) for x in meta.get("files", []))
        raise FileNotFoundError(f"未找到文件 {args.file_name}，可用文件：{available}")

    download_url = str(((selected.get("content_details") or {}).get("download_url")) or "")
    if not download_url:
        raise RuntimeError("文件缺少 download_url")

    work_dir = Path(args.work_dir)
    extract_dir = work_dir / safe_name(Path(args.file_name).stem)
    work_dir.mkdir(parents=True, exist_ok=True)
    archive_path = work_dir / safe_name(args.file_name)

    if not archive_path.exists() or archive_path.stat().st_size != int(selected.get("size", 0) or 0):
        print(f"下载：{args.file_name}")
        download(download_url, archive_path)
    else:
        print(f"已存在归档：{archive_path}")

    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as zf:
        zf.extractall(extract_dir)

    videos = sorted(p for p in extract_dir.rglob("*") if p.is_file() and p.suffix.lower() in _VIDEO_EXTS)
    if args.max_videos is not None:
        videos = videos[: args.max_videos]
    if not videos:
        raise RuntimeError("归档中没有找到可训练视频")

    output = Path(args.output)
    target_dir = output / args.label
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "licenses.jsonl"
    existing = set()
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    existing.add(str(json.loads(line).get("path", "")).replace("\\", "/").lower())

    imported = 0
    with open(manifest_path, "a", encoding="utf-8") as manifest:
        for src in videos:
            rel_from_extract = src.relative_to(extract_dir)
            dst_name = safe_name("__".join(rel_from_extract.parts))
            dst = target_dir / dst_name
            rel_path = dst.relative_to(output).as_posix()
            if rel_path.lower() in existing:
                continue
            shutil.copy2(src, dst)
            record = {
                "path": rel_path,
                "label": args.label,
                "license": normalized_license,
                "commercial_use": True,
                "training_allowed": True,
                "source_name": "Mendeley Data",
                "source_url": source_url,
                "dataset_name": dataset_name,
                "doi": doi,
                "license_raw": licence,
                "source_file": args.file_name,
            }
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
            existing.add(rel_path.lower())
            imported += 1

    shutil.rmtree(extract_dir, ignore_errors=True)
    if not args.keep_archive:
        archive_path.unlink(missing_ok=True)
    print(f"已导入 {imported} 个开放许可视频到 {target_dir}")
    print(f"许可证清单：{manifest_path}")


if __name__ == "__main__":
    main()
