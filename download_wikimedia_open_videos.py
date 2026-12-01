from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html import unescape
from pathlib import Path
from typing import Dict, Iterable, List

_VIDEO_EXTS = {".mp4", ".webm", ".ogv", ".mov"}


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="从 Wikimedia Commons 下载开放许可视频用于预训练")
    p.add_argument("--query", type=str, default="human walking video")
    p.add_argument("--output", type=str, default="data/open_pretrain")
    p.add_argument("--label", type=str, default="wikimedia-video")
    p.add_argument("--max-videos", type=int, default=8)
    p.add_argument("--min-bytes", type=int, default=100_000)
    p.add_argument("--max-bytes", type=int, default=50_000_000)
    p.add_argument("--delay", type=float, default=1.5)
    return p


def api_get(params: Dict[str, str]) -> Dict:
    base = "https://commons.wikimedia.org/w/api.php"
    params = {**params, "format": "json", "formatversion": "2"}
    url = base + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "self-developed-video-model-dataset-builder/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def normalize_license(value: str) -> str:
    text = re.sub(r"[\s_–—-]+", "-", value.strip().lower()).removeprefix("creative-commons-")
    if re.fullmatch(r"(?:cc0|cc-zero)(?:-1\.0)?", text):
        return "cc0"
    if text in {"public-domain", "pd", "pdm"}:
        return "public-domain"
    license_id = re.fullmatch(r"(?:cc-)?(by(?:-sa)?)(?:-\d+\.\d+)?", text)
    return f"cc-{license_id[1]}" if license_id else ""


def safe_name(title: str, fallback: str) -> str:
    name = title.replace("File:", "").strip() or fallback
    name = re.sub(r"[\\/:*?\"<>|]+", "_", name)
    return name[:140]


def iter_candidates(query: str, limit: int) -> Iterable[Dict]:
    data = api_get({
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": "6",
        "gsrlimit": str(min(50, max(limit * 4, 20))),
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
    })
    pages: List[Dict] = data.get("query", {}).get("pages", [])
    for page in pages:
        info_list = page.get("imageinfo") or []
        if not info_list:
            continue
        info = info_list[0]
        mime = str(info.get("mime", ""))
        url = str(info.get("url", ""))
        ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
        if not mime.startswith("video/") and ext not in _VIDEO_EXTS:
            continue
        meta = info.get("extmetadata") or {}
        short_name = str((meta.get("LicenseShortName") or {}).get("value", ""))
        license_id = str((meta.get("License") or {}).get("value", ""))
        license_name = normalize_license(short_name or license_id)
        if license_id and normalize_license(license_id) != license_name:
            continue
        if not license_name:
            continue
        yield {
            "title": page.get("title", ""),
            "url": url,
            "size": int(info.get("size", 0) or 0),
            "license": license_name,
            "source_url": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(str(page.get("title", "")).replace(" ", "_")),
            "artist": str((meta.get("Artist") or {}).get("value", "")),
            "license_raw": short_name or license_id,
            "license_url": str((meta.get("LicenseUrl") or {}).get("value", "")),
            "source_description": " ".join(unescape(re.sub(r"<[^>]*>", " ", str(
                (meta.get("ImageDescription") or {}).get("value", "")
            ))).split()),
        }


def download(url: str, path: Path, expected_size: int) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "self-developed-video-model-dataset-builder/1.0"})
    partial = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp, partial.open("xb") as output:
            remaining = expected_size
            while chunk := resp.read(min(remaining + 1, 1024 * 1024)):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError("Download exceeds the declared size")
                output.write(chunk)
            if remaining:
                raise ValueError("Incomplete download")
        partial.replace(path)
    except FileExistsError:
        raise
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def load_manifest_paths(manifest: Path) -> set[str]:
    if not manifest.exists():
        return set()
    paths = set()
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rel = str(item.get("path", "")).replace("\\", "/").lower()
            if rel:
                paths.add(rel)
    return paths


def main() -> None:
    args = build_argparser().parse_args()
    if not 0 < args.min_bytes <= args.max_bytes or args.max_videos <= 0:
        raise SystemExit("Require 0 < --min-bytes <= --max-bytes and positive --max-videos")
    root = Path(args.output)
    target_dir = root / args.label
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest = root / "licenses.jsonl"
    manifest_paths = load_manifest_paths(manifest)
    count = 0
    seen = set()
    with open(manifest, "a", encoding="utf-8") as mf:
        for item in iter_candidates(args.query, args.max_videos):
            if count >= args.max_videos:
                break
            if not args.min_bytes <= item["size"] <= args.max_bytes:
                continue
            if item["url"] in seen:
                continue
            seen.add(item["url"])
            ext = Path(urllib.parse.urlparse(item["url"]).path).suffix.lower() or ".mp4"
            dst = target_dir / safe_name(item["title"], f"video_{count}{ext}")
            if dst.suffix.lower() not in _VIDEO_EXTS:
                dst = dst.with_suffix(ext if ext in _VIDEO_EXTS else ".mp4")
            rel_path = dst.relative_to(root).as_posix()
            rel_key = rel_path.lower()
            if dst.exists() and rel_key in manifest_paths:
                count += 1
                print(f"已存在 {count}/{args.max_videos}: {dst.name}")
                continue
            if dst.exists():
                print(f"跳过未记录的同名文件：{dst.name}")
                continue
            try:
                download(item["url"], dst, item["size"])
            except Exception as exc:
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                    raise SystemExit("Wikimedia 限流：当前批次已停止，已下载的素材已保留。") from exc
                print(f"跳过下载失败：{item['title']}，原因：{exc}")
                time.sleep(args.delay)
                continue
            record = {
                "path": rel_path,
                "label": args.label,
                "license": item["license"],
                "commercial_use": True,
                "training_allowed": True,
                "source_name": "Wikimedia Commons",
                "source_url": item["source_url"],
                "author": item["artist"],
                "license_raw": item["license_raw"],
                "license_url": item["license_url"],
                "source_description": item["source_description"],
            }
            mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            mf.flush()
            manifest_paths.add(rel_key)
            count += 1
            print(f"已下载 {count}/{args.max_videos}: {dst.name}")
            time.sleep(args.delay)
    if count == 0:
        raise RuntimeError("没有下载到满足开放许可和视频格式要求的数据。请更换 query。")
    print(f"完成，数据目录：{root}，许可证清单：{manifest}")


if __name__ == "__main__":
    main()
