"""Download a small, individually licensed sound library and verify each source."""

import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import unquote

from download_wikimedia_open_videos import download
from trivita.api.audio import AMBIENCE
from trivita.api.video import ffmpeg_executable


# Source file titles, original sizes and SHA-1 from Wikimedia Commons imageinfo.
SOURCES = (
    ('ambience/water.ogg', '2/26/Flowing-water-100019.ogg', 346900, '9257b9c6596ac22e2ad792191b57fc6e629c9455', 'public-domain', 'Flowing water'),
    ('ambience/forest.ogg', '0/0e/Gentle_breeze_and_birds_singing.ogg', 422735, '8a88bdb353adb8361e04e65f4db5fec671352ccf', 'public-domain', 'Birdsong and gentle breeze'),
    ('ambience/traffic.ogg', '5/5d/Sunday_in_the_city_street_noise1.ogg', 3419087, '01c8dca37e8e7aa6be9fc37851951c54cdec3553', 'public-domain', 'City street ambience'),
    ('candidates/swale.ogg', '8/84/Swale.ogg', 1092440, '4f97748c715d90fda6357073f14a12e68f294d73', 'cc0', 'Small swale trickling into a stream'),
    ('candidates/stream.wav', '5/54/433589_jackthemurray_stream-river-water-up-close.wav', 19841038, '27245d1abe3a5303e862bb9a489e2ba17dd452bf', 'cc0', 'Soft stream from close by'),
    ('candidates/forest.ogg', '0/0a/20090610_0_ambience.ogg', 3467115, '981f161f9e1a5749bf5da8e37c7f37b892afe7cc', 'public-domain', 'Forest ambience'),
)


def main():
    root = AMBIENCE.parent
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    with TemporaryDirectory(dir=root) as folder:
        temporary = Path(folder)
        for relative, source, size, digest, license_id, label in SOURCES:
            path = root / relative
            staged = path if path.exists() else temporary / Path(relative).name
            url = 'https://upload.wikimedia.org/wikipedia/commons/' + source
            if staged != path:
                download(url, staged, size)
            if staged.stat().st_size != size or hashlib.sha1(staged.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Checksum or size mismatch: {staged}')
            subprocess.run([ffmpeg_executable(), '-nostdin', '-v', 'error', '-xerror', '-i', str(staged),
                            '-map', '0:a:0', '-f', 'null', '-'], check=True, timeout=60)
            if staged != path:
                path.parent.mkdir(parents=True, exist_ok=True)
                staged.replace(path)
            entries.append(dict(path=relative, source_url=url,
                                source_page='https://commons.wikimedia.org/wiki/File:' + source.split('/')[-1],
                                license=license_id, sha1=digest, source_description=label))
            print(f'Verified {relative} ({license_id})', flush=True)
        manifest = temporary / 'licenses.jsonl'
        manifest.write_text(''.join(json.dumps(entry) + '\n' for entry in entries), encoding='utf-8')
        manifest.replace(root / 'licenses.jsonl')


if __name__ == '__main__':
    main()
