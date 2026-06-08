from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "open_pretrain"
OUT_DIR = ROOT / "checkpoints_production"

DATA_QUERIES = [
    ("human walking video", "human-action", 12),
    ("people talking video", "dialogue-scene", 8),
    ("person sitting indoor video", "indoor-person", 8),
]


def run(args: list[str]) -> None:
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> None:
    for query, label, count in DATA_QUERIES:
        run([
            "download_wikimedia_open_videos.py",
            "--query", query,
            "--output", str(DATA_ROOT),
            "--label", label,
            "--max-videos", str(count),
            "--min-bytes", "100000",
            "--delay", "2.0",
            "--retry-delay", "20.0",
        ])
    run([
        "run_train.py",
        "--data-root", str(DATA_ROOT),
        "--output-dir", str(OUT_DIR),
        "--image-size", "128",
        "--num-frames", "8",
        "--batch-size", "1",
        "--grad-accum-steps", "4",
        "--epochs", "20",
        "--vae-base-channels", "32",
        "--model-channels", "128",
        "--channel-mult", "1,2,2",
        "--num-res-blocks", "2",
        "--attention-levels", "1,2",
        "--text-dim", "128",
        "--text-layers", "2",
        "--text-heads", "4",
        "--max-text-length", "64",
        "--num-train-timesteps", "1000",
        "--prediction-type", "v_prediction",
        "--save-every", "100",
        "--device", "cuda",
    ])
    run([
        "-m", "trivita.training.export_ternary",
        "--checkpoint", str(OUT_DIR / "best.pt"),
        "--output", str(OUT_DIR / "video_model_ternary.pt"),
    ])


if __name__ == "__main__":
    main()
