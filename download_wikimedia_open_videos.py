from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List

_ALLOWED_LICENSES = {
    "cc0": "cc0",
    "public domain": "public-domain",
    "public-domain": "public-domain",
    "pd": "public-domain",
    "cc by": "cc-by",
    "cc-by": "cc-by",
    "cc by-sa": "cc-by-sa",
    "cc-by-sa": "cc-by-sa",
}
_VIDEO_EXTS = {".mp4", ".webm", ".ogv", ".mov"}


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="从 Wikimedia Commons 下载开放许可视频用于预训练")
    p.add_argument("--query", type=str, default="human walking video")
    p.add_argument("--output", type=str, default="data/open_pretrain")
    p.add_argument("--label", type=str, default="wikimedia-video")
    p.add_argument("--max-videos", type=int, default=8)
    p.add_argument("--min-bytes", type=int, default=100_000)
    p.add_argument("--delay", type=float, default=1.5)
    p.add_argument("--retry-delay", type=float, default=15.0)
    return p


def api_get(params: Dict[str, str]) -> Dict:
    base = "https://commons.wikimedia.org/w/api.php"
    params = {**params, "format": "json", "formatversion": "2"}
    url = base + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "self-developed-video-model-dataset-builder/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def normalize_license(value: str) -> str:
    text = re.sub(r"\s+", " ", value.strip().lower())
    text = text.replace("creative commons ", "cc ")
    text = re.sub(r"\s*[-–—]\s*", "-", text)
    for key, normalized in _ALLOWED_LICENSES.items():
        if key in text:
            return normalized
    return ""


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
        "gsrlimit": str(max(limit * 4, 20)),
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
        license_raw = " ".join(
            str((meta.get(k) or {}).get("value", ""))
            for k in ("LicenseShortName", "UsageTerms", "License")
        )
        license_name = normalize_license(license_raw)
        if not license_name:
            continue
        yield {
            "title": page.get("title", ""),
            "url": url,
            "size": int(info.get("size", 0) or 0),
            "license": license_name,
            "source_url": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(str(page.get("title", "")).replace(" ", "_")),
            "artist": str((meta.get("Artist") or {}).get("value", "")),
            "license_raw": license_raw,
        }


def download(url: str, path: Path, retry_delay: float) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "self-developed-video-model-dataset-builder/1.0"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, open(path, "wb") as f:
                total = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    total += len(chunk)
                return total
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt == 0:
                time.sleep(retry_delay)
                continue
            raise
    return 0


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
            try:
                size = download(item["url"], dst, args.retry_delay)
            except Exception as exc:
                dst.unlink(missing_ok=True)
                print(f"跳过下载失败：{item['title']}，原因：{exc}")
                time.sleep(args.delay)
                continue
            if size < args.min_bytes:
                dst.unlink(missing_ok=True)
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
