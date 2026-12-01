"""Prepare data and optionally launch the official DiffSynth Wan2.1 LoRA trainer."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess

from prepare_film_lora import prepare_dataset


MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"


def build_training_command(accelerate, trainer, dataset_root, metadata, output, *,
                           epochs=5, learning_rate="1e-4", rank=32, dataset_repeat=1):
    weights = ",".join((
        f"{MODEL_ID}:diffusion_pytorch_model*.safetensors",
        f"{MODEL_ID}:models_t5_umt5-xxl-enc-bf16.pth",
        f"{MODEL_ID}:Wan2.1_VAE.pth",
    ))
    return [str(accelerate), "launch", str(trainer), "--dataset_base_path", str(dataset_root),
            "--dataset_metadata_path", str(metadata), "--data_file_keys", "video",
            "--height", "480", "--width", "832", "--num_frames", "17",
            "--dataset_repeat", str(dataset_repeat), "--model_id_with_origin_paths", weights,
            "--learning_rate", learning_rate, "--num_epochs", str(epochs),
            "--remove_prefix_in_ckpt", "pipe.dit.", "--output_path", str(output),
            "--lora_base_model", "dit", "--lora_target_modules", "q,k,v,o,ffn.0,ffn.2",
            "--lora_rank", str(rank), "--use_gradient_checkpointing_offload", "--enable_model_cpu_offload"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--diffsynth-root", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", default="1e-4")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--dataset-repeat", type=int, default=1)
    parser.add_argument("--overwrite-metadata", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Run training and allow the trainer to download missing base weights")
    args = parser.parse_args()
    trainer = args.diffsynth_root / "examples" / "wanvideo" / "model_training" / "train.py"
    if not trainer.is_file():
        parser.error(f"DiffSynth training script not found: {trainer}")
    accelerate = shutil.which("accelerate")
    if args.execute and not accelerate:
        parser.error("accelerate is unavailable in this Python environment; install DiffSynth-Studio in the training environment")
    accelerate = accelerate or "accelerate"
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if min(args.epochs, args.rank, args.dataset_repeat) <= 0:
        parser.error("epochs, rank and dataset-repeat must be positive")
    try:
        metadata = prepare_dataset(args.manifest, args.media_root, args.metadata_dir,
                                  validation_fraction=args.validation_fraction, seed=args.seed,
                                  overwrite=args.overwrite_metadata)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    command = build_training_command(accelerate, trainer, args.media_root.resolve(), metadata["train"].resolve(),
                                     args.output.resolve(), epochs=args.epochs,
                                     learning_rate=args.learning_rate, rank=args.rank,
                                     dataset_repeat=args.dataset_repeat)
    print("Training sources:", metadata["source_groups"] - metadata["validation_groups"], flush=True)
    print("Training videos:", metadata["train_count"], flush=True)
    print("Held-out sources:", metadata["validation_groups"], flush=True)
    print("Held-out videos:", metadata["validation_count"], flush=True)
    print("Command:", subprocess.list2cmdline(command), flush=True)
    if not args.execute:
        print("Dry run only. Add --execute after reviewing the data split and model license.", flush=True)
        return
    env = os.environ | {"PYTHONPATH": str(args.diffsynth_root) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    subprocess.run(command, cwd=args.diffsynth_root, env=env, check=True)


if __name__ == "__main__":
    main()
