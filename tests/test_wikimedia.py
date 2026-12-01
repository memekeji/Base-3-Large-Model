import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from download_wikimedia_open_videos import download, iter_candidates, normalize_license


class WikimediaTests(unittest.TestCase):
    def test_accepts_attribution_and_rejects_restricted_variants(self):
        for text, expected in (("CC BY 4.0", "cc-by"), ("CC-BY-SA-4.0", "cc-by-sa"), ("CC0 1.0", "cc0"),
                               ("Public domain", "public-domain"), ("CC BY-NC 4.0", ""),
                               ("Creative Commons Attribution-NoDerivatives 4.0", ""), ("CC BY-SA 4.0 / CC BY-ND 4.0", "")):
            with self.subTest(text=text):
                self.assertEqual(normalize_license(text), expected)

    def test_retains_source_description_without_promoting_it_to_caption(self):
        def page(title, short_name, license_id):
            return {"title": title, "imageinfo": [{"url": f"https://upload.wikimedia.org/{title}.webm", "size": 900000,
                    "mime": "video/webm", "extmetadata": {key: {"value": value} for key, value in {
                    "LicenseShortName": short_name, "License": license_id, "ImageDescription": "A <b>boat</b> &amp; its wake.",
                    "LicenseUrl": "https://creativecommons.org/licenses/by/4.0/"}.items()}}]}

        pages = [page("File:Boat", "CC BY 4.0", "cc-by-4.0"), page("File:Restricted", "CC BY 4.0", "cc-by-nc-4.0")]
        with patch("download_wikimedia_open_videos.api_get", return_value={"query": {"pages": pages}}):
            result = list(iter_candidates("boat", 8))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source_description"], "A boat & its wake.")
        self.assertNotIn("caption", result[0])

    def test_incomplete_download_is_not_published(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "source.webm"
            for payload in (b"a", b"abc"):
                with patch("urllib.request.urlopen", return_value=io.BytesIO(payload)):
                    with self.assertRaises(ValueError):
                        download("https://example.org/test.webm", path, expected_size=2)
                self.assertEqual(list(Path(folder).iterdir()), [])
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"ab")):
                download("https://example.org/test.webm", path, expected_size=2)
            self.assertEqual(path.read_bytes(), b"ab")
