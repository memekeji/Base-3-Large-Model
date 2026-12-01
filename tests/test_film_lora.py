import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_film_lora import prepare_dataset
from train_film_lora import build_training_command


class FilmLoraTests(unittest.TestCase):
    def write_manifest(self, root, records):
        path = root / "manifest.jsonl"
        path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
        return path

    def record(self, video, source):
        return {
            "path": video,
            "caption": f"Cinematic shot {video}",
            "source_url": f"https://example.test/{source}",
            "license": "cc-by",
            "commercial_use": True,
            "training_allowed": True,
        }

    def test_prepares_caption_csv_and_keeps_sources_out_of_both_splits(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            media = root / "media"
            media.mkdir()
            records = [self.record(f"clip-{index}.mp4", f"source-{index // 2}") for index in range(8)]
            for index, record in enumerate(records):
                (media / record["path"]).write_bytes(f"video-{index}".encode())

            result = prepare_dataset(self.write_manifest(root, records), media, root / "prepared", seed=7)
            with result["train"].open(encoding="utf-8", newline="") as source:
                train = list(csv.DictReader(source))
            with result["validation"].open(encoding="utf-8", newline="") as source:
                validation = list(csv.DictReader(source))

            self.assertEqual(set(train[0]), {"video", "prompt"})
            self.assertEqual(len(train) + len(validation), len(records))
            self.assertTrue(all(row["prompt"].startswith("Cinematic shot ") for row in train + validation))
            train_sources = {records[int(row["video"].split("-")[1].split(".")[0])]["source_url"] for row in train}
            validation_sources = {records[int(row["video"].split("-")[1].split(".")[0])]["source_url"] for row in validation}
            self.assertFalse(train_sources & validation_sources)

    def test_rejects_unlicensed_and_path_escaping_media(self):
        for mutate in (
            lambda row: row.update(training_allowed=False),
            lambda row: row.update(path="../outside.mp4"),
        ):
            with self.subTest(mutate=mutate), TemporaryDirectory() as temporary:
                root = Path(temporary)
                media = root / "media"
                media.mkdir()
                (media / "clip.mp4").write_bytes(b"video")
                rows = [self.record("clip.mp4", "one"), self.record("clip.mp4", "two")]
                mutate(rows[0])
                with self.assertRaises(ValueError):
                    prepare_dataset(self.write_manifest(root, rows), media, root / "prepared")

    def test_rejects_duplicate_video_content_before_splitting(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            media = root / "media"
            media.mkdir()
            (media / "one.mp4").write_bytes(b"same content")
            (media / "two.mp4").write_bytes(b"same content")
            records = [self.record("one.mp4", "one"), self.record("two.mp4", "two")]
            with self.assertRaisesRegex(ValueError, "Duplicate video content"):
                prepare_dataset(self.write_manifest(root, records), media, root / "prepared")

    def test_diff_synth_command_uses_wan_lora_and_offload_without_overwriting(self):
        command = build_training_command(
            accelerate="accelerate",
            trainer=Path("DiffSynth-Studio/examples/wanvideo/model_training/train.py"),
            dataset_root=Path("data/film_lora/media"),
            metadata=Path("outputs/film_lora/run/train.csv"),
            output=Path("checkpoints_film_lora/run"),
        )
        self.assertIn("--lora_base_model", command)
        self.assertIn("dit", command)
        self.assertIn("--use_gradient_checkpointing_offload", command)
        self.assertIn("--enable_model_cpu_offload", command)
        self.assertEqual(command[command.index("--data_file_keys") + 1], "video")
        self.assertEqual(command[command.index("--num_frames") + 1], "17")
        self.assertIn("Wan-AI/Wan2.1-T2V-1.3B", command[command.index("--model_id_with_origin_paths") + 1])


if __name__ == "__main__":
    unittest.main()
