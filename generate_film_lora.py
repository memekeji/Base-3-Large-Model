"""Generate a video using the trained Wan2.1 cinematic LoRA adapter."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora", type=Path, help="Omit for the untouched Wan2.1 base-model comparison")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--offload-device", choices=("cpu", "disk"), default="cpu")
    args = parser.parse_args()
    if args.lora is not None and not args.lora.is_file():
        parser.error(f"LoRA checkpoint not found: {args.lora}")
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing output: {args.output}")
    if (not args.prompt.strip() or min(args.height, args.width, args.frames, args.steps) <= 0
            or args.height % 16 or args.width % 16 or (args.frames - 1) % 4):
        parser.error("Prompt must be nonblank; dimensions must be multiples of 16 and frames must equal 4n+1")

    try:
        import torch
        from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
        from diffsynth.utils.data import save_video
    except ImportError as exc:
        parser.error(f"Install DiffSynth-Studio in this Python environment before generation: {exc}")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for Wan2.1 video generation")

    vram = dict(offload_dtype=torch.bfloat16, offload_device=args.offload_device,
                onload_dtype=torch.bfloat16, onload_device="cpu",
                preparing_dtype=torch.bfloat16, preparing_device="cuda",
                computation_dtype=torch.bfloat16, computation_device="cuda")
    model = "Wan-AI/Wan2.1-T2V-1.3B"
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(model_id=model, origin_file_pattern="diffusion_pytorch_model*.safetensors", **vram),
            ModelConfig(model_id=model, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", **vram),
            ModelConfig(model_id=model, origin_file_pattern="Wan2.1_VAE.pth", **vram),
        ],
        tokenizer_config=ModelConfig(model_id=model, origin_file_pattern="google/umt5-xxl/"),
        vram_limit=max(1.0, torch.cuda.mem_get_info("cuda")[1] / 2**30 - 2),
    )
    if args.lora is not None:
        pipe.load_lora(pipe.dit, str(args.lora), alpha=1)
    video = pipe(prompt=args.prompt.strip(), seed=args.seed, height=args.height, width=args.width,
                 num_frames=args.frames, num_inference_steps=args.steps, tiled=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_video(video, str(args.output), fps=16, quality=5)
    print(f"Saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
