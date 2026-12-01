import argparse
import gc
import hashlib
import json
from math import isclose
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent / "checkpoints_reference_ltx"
BASE_WEIGHTS = ROOT / "weights" / "ltxv-2b-0.9.8-distilled.safetensors"
STUDENT_FORMAT = "ltx-0.9.8-ternary-projections-v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def padded_shape(width, height, frames):
    return (width + 63) // 64 * 64, (height + 63) // 64 * 64, (frames + 6) // 8 * 8 + 1


def feed_forward_chunk(width, height, frames, limit):
    if not limit:
        return None
    coarse = (width // 64) * (height // 64) * ((frames - 1) // 8 + 1)
    # The second pass has four times as many tokens as the first pass.
    return next(size for size in range(min(coarse, limit), 0, -1) if coarse % size == 0)


def latent_cache_key(prompt, shape, seed, ternary_blocks, text_cpu, chunk, source):
    params = ("ltx-trimmed-text-v2", prompt, shape, seed, ternary_blocks, text_cpu, chunk, source)
    return hashlib.sha256(repr(params).encode()).hexdigest()[:20]


def require_video_spec(metrics, width, height, frames):
    actual = metrics["width"], metrics["height"], metrics["frames"]
    if actual != (width, height, frames) or not isclose(metrics["fps"], 24, abs_tol=0.001):
        raise RuntimeError(f"Expected {width}x{height}, {frames} frames at 24 FPS; got {actual} at {metrics['fps']} FPS")


def upsample_once(compute, upsampler, latents):
    try:
        upsampler.to(latents.device)
        return compute(upsampler, latents)
    finally:
        upsampler.cpu()


class TernaryProjection(torch.nn.Module):
    def __init__(self, layer, state=None):
        super().__init__()
        weight = layer.weight.detach()
        if state is None:
            data, scale = ternary_projection_state(weight.float())
        else:
            data, scale = state["weight_data"], state["scale"]
            if (data.shape != weight.shape or data.dtype != torch.int8 or data.min() < -1 or data.max() > 1
                    or scale.shape != (weight.shape[0], 1) or not scale.is_floating_point()
                    or not torch.isfinite(scale).all() or (scale < 0).any()):
                raise ValueError("Invalid ternary projection state")
        self.register_buffer("weight_data", data.to(weight.device))
        self.register_buffer("scale", scale.to(weight))
        self.bias = layer.bias

    def forward(self, x):
        return F.linear(x, self.weight_data.to(x.dtype).mul_(self.scale), self.bias)


def ternary_projection_state(weight):
    magnitude = weight.abs()
    active = magnitude > magnitude.mean(1, keepdim=True) * 0.75
    scale = (magnitude * active).sum(1, keepdim=True) / active.sum(1, keepdim=True).clamp_min(1)
    return (weight.sign() * active).to(torch.int8), scale


def projection_indices(block_count, count):
    start = (block_count - count) // 2
    return tuple(range(start, start + count))


def load_student(path, checkpoint):
    student = torch.load(path, map_location="cpu", weights_only=True)
    if student.get("format") != STUDENT_FORMAT or student.get("base_sha256") != sha256_file(checkpoint):
        raise ValueError("Student does not match the local LTX base weights")
    projections = student["projections"]
    if not projections or len(projections) > 28:
        raise ValueError("Invalid student projection count")
    return projections


def main(argv=None, *, collect_teacher=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text-cpu", action=argparse.BooleanOptionalAction, default=True, help="Run the text encoder on CPU")
    parser.add_argument("--ternary-blocks", type=int, default=12, choices=range(29), metavar="0..28",
                        help="Number of feed-forward output projections to ternarize; 0 is the floating-point baseline")
    parser.add_argument("--student", type=Path, help="Load trained ternary projections, overriding --ternary-blocks")
    parser.add_argument("--result-json", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--ff-chunk", type=int, default=4096, help="Maximum feed-forward tokens per chunk; 0 disables chunking")
    parser.add_argument("--fresh", action="store_true", help="Recompute latents even if this configuration is cached")
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.frames) < 1 or args.width % 2 or args.height % 2 or args.ff_chunk < 0:
        parser.error("dimensions must be positive and even, frames positive, and --ff-chunk nonnegative")
    if not args.prompt.strip():
        parser.error("prompt must not be blank")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for LTX video generation")
    width, height, frames = padded_shape(args.width, args.height, args.frames)
    chunk = feed_forward_chunk(width, height, frames, args.ff_chunk)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    weights = ROOT / "weights"
    checkpoint = BASE_WEIGHTS
    upstream = ROOT / "upstream"
    config = upstream / "configs" / "ltxv-2b-0.9.8-distilled.yaml"
    upscaler = weights / "ltxv-spatial-upscaler-0.9.8.safetensors"
    missing = [p for p in (config, checkpoint, upscaler) if not p.is_file()]
    if missing:
        parser.error("missing local LTX files: " + ", ".join(map(str, missing)))
    sys.path.insert(0, str(upstream))
    import yaml
    from ltx_video.models.autoencoders.causal_video_autoencoder import CausalVideoAutoencoder

    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    start = time.perf_counter()
    sources = (config.read_bytes(), *((str(p.relative_to(ROOT)), p.stat().st_size, p.stat().st_mtime_ns)
                for p in (checkpoint, upscaler, *sorted((weights / "text_encoder").glob("*.safetensors")),
                          *sorted((weights / "tokenizer").glob("*")))))
    student = None
    if args.student is not None:
        student = load_student(args.student, checkpoint)
        args.ternary_blocks = len(student)
        sources += (sha256_file(args.student),)
        print(f"LTX-derived trained student: {args.student.name}", flush=True)
    key = latent_cache_key(args.prompt, (width, height, frames), args.seed, args.ternary_blocks, args.text_cpu, chunk, sources)
    cache = ROOT / f"latent_{key}.pt"

    vae = CausalVideoAutoencoder.from_pretrained(checkpoint).to(dtype=dtype).eval()
    if args.fresh or collect_teacher is not None or not cache.exists():
        # Only these two VAE buffers are used during latent-only denoising.
        vae.mean_of_means = vae.mean_of_means.to(device)
        vae.std_of_means = vae.std_of_means.to(device)
        generate_latents(args, device, dtype, weights, checkpoint, settings, width, height, frames, chunk,
                         cache if collect_teacher is None else None, vae, student, collect_teacher)
        torch.cuda.empty_cache()
        if collect_teacher is not None:
            return
    else:
        print(f"Using cached latents: {cache.name}", flush=True)
    latents = torch.load(cache, weights_only=True).to(device)
    vae.to(device)
    vae.set_tiling_params(sample_size=384)
    vae.tile_latent_min_size = 384 // 32
    vae.enable_hw_tiling()
    torch.manual_seed(args.seed)
    with torch.inference_mode():
        path = decode_video(args, device, settings, width, height, vae, latents)
    elapsed = time.perf_counter() - start
    from verify_generation import inspect_mp4

    try:
        metrics = inspect_mp4(path)
        require_video_spec(metrics, args.width, args.height, args.frames)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    print(f"{path}\nVerified: {args.width}x{args.height}, {args.frames} frames, 24 FPS, {args.frames / 24:.3f} s\n"
          f"Generation and encoding: {elapsed:.1f} s; VRAM peak allocated/reserved: "
          f"{torch.cuda.max_memory_allocated()/2**20:.0f}/{torch.cuda.max_memory_reserved()/2**20:.0f} MiB", flush=True)
    if args.result_json is not None:
        args.result_json.write_text(json.dumps(dict(filename=path.name, width=metrics["width"], height=metrics["height"],
                                                   count=metrics["frames"], fps=metrics["fps"], time=round(elapsed, 1))),
                                    encoding="utf-8")


def generate_latents(args, device, dtype, weights, checkpoint, settings, width, height, frames, chunk, cache, vae,
                     student, collect_teacher):
    from safetensors import safe_open
    from transformers import T5EncoderModel, T5Tokenizer
    from ltx_video.inference import create_latent_upsampler, create_transformer
    from ltx_video.models.transformers.symmetric_patchifier import SymmetricPatchifier
    from ltx_video.pipelines.pipeline_ltx_video import LTXMultiScalePipeline, LTXVideoPipeline
    from ltx_video.schedulers.rf import RectifiedFlowScheduler
    from ltx_video.utils.skip_layer_strategy import SkipLayerStrategy

    text_device = torch.device("cpu") if args.text_cpu else device
    encoder = T5EncoderModel.from_pretrained(weights / "text_encoder", torch_dtype=dtype,
                                              local_files_only=True, low_cpu_mem_usage=True).to(text_device).eval()
    with TemporaryDirectory() as temporary:
        directory = Path(temporary) / "tokenizer"
        shutil.copytree(weights / "tokenizer", directory)
        tokenizer = T5Tokenizer.from_pretrained(directory, local_files_only=True, legacy=True)
        tokens = tokenizer([args.prompt], max_length=256, truncation=True, return_tensors="pt").to(text_device)
    with torch.inference_mode():
        embeds = encoder(**tokens).last_hidden_state.to(device)
    mask = tokens.attention_mask.to(device)
    del encoder, tokenizer, tokens
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Text embedding ready ({embeds.shape[1]} tokens)", flush=True)

    transformer = create_transformer(checkpoint, "bfloat16").to(device).eval()
    if collect_teacher is not None:
        collect_teacher(transformer)
    if chunk is not None:
        for block in transformer.transformer_blocks:
            block.set_chunk_feed_forward(chunk_size=chunk, dim=1)
        print(f"Feed-forward chunk: {chunk} tokens", flush=True)
    if args.ternary_blocks:
        with torch.no_grad():
            total = sum(p.numel() for p in transformer.parameters())
            selected = 0
            indices = projection_indices(len(transformer.transformer_blocks), args.ternary_blocks)
            if student is not None and set(student) != set(indices):
                raise ValueError("Student projection indices do not match this LTX architecture")
            for index in indices:
                block = transformer.transformer_blocks[index]
                layer = block.ff.net[2]
                selected += layer.weight.numel()
                block.ff.net[2] = TernaryProjection(layer, student[index] if student is not None else None)
        print(f"Ternary denoiser weights: {selected}/{total} ({100*selected/total:.2f}%)", flush=True)
    with safe_open(checkpoint, framework="pt") as file:
        steps = json.loads(file.metadata()["config"]).get("allowed_inference_steps")
    pipeline = LTXVideoPipeline(transformer=transformer, patchifier=SymmetricPatchifier(patch_size=1),
                                text_encoder=None, tokenizer=None, scheduler=RectifiedFlowScheduler.from_pretrained(checkpoint),
                                vae=vae, allowed_inference_steps=steps,
                                prompt_enhancer_image_caption_model=None, prompt_enhancer_image_caption_processor=None,
                                prompt_enhancer_llm_model=None, prompt_enhancer_llm_tokenizer=None)
    class StagedUpscale(LTXMultiScalePipeline):
        def _upsample_latents(self, upsampler, latents):
            return upsample_once(super()._upsample_latents, upsampler, latents)

    upsampler = create_latent_upsampler(weights / "ltxv-spatial-upscaler-0.9.8.safetensors", "cpu")
    pipeline = StagedUpscale(pipeline, latent_upsampler=upsampler)
    torch.cuda.empty_cache()
    print("Video weights ready", flush=True)

    with torch.inference_mode():
        latents = pipeline(
            prompt=None, prompt_embeds=embeds, prompt_attention_mask=mask,
            negative_prompt=None, negative_prompt_embeds=torch.zeros_like(embeds),
            negative_prompt_attention_mask=torch.zeros_like(mask),
            downscale_factor=0.5, first_pass=settings["first_pass"], second_pass=settings["second_pass"],
            output_type="latent", width=width, height=height, num_frames=frames, frame_rate=24,
            generator=torch.Generator(device=device).manual_seed(args.seed),
            skip_layer_strategy=SkipLayerStrategy.AttentionValues, is_video=True, vae_per_channel_normalize=True,
            offload_to_cpu=False, enhance_prompt=False, device=device,
        ).images
        if cache is not None:
            torch.save(latents.cpu(), cache.with_suffix(".tmp"))
            cache.with_suffix(".tmp").replace(cache)


def decode_video(args, device, settings, width, height, vae, latents):
    from ltx_video.models.autoencoders.vae_encode import vae_decode
    from trivita.api.video import encode_mp4

    t = torch.tensor([settings["decode_timestep"]], device=device)
    noise = settings["decode_noise_scale"]
    latents = latents * (1 - noise) + torch.randn_like(latents) * noise

    def pass_timestep(_, inputs, options):
        return inputs, dict(options, timestep=t)

    hook = vae.decoder.register_forward_pre_hook(pass_timestep, with_kwargs=True)
    top, left = (height - args.height) // 2, (width - args.width) // 2

    def decoded_frames():
        # ponytail: causal decode windows share one latent step; a stateful decoder is needed to eliminate all boundary artifacts.
        stride, chunk, overlap = 8, 4, 1
        position = 0
        tail = None
        for offset in range(0, latents.shape[2], chunk):
            start = max(0, offset - overlap)
            stop = min(offset + chunk + overlap, latents.shape[2])
            video = vae_decode(latents[:, :, start:stop], vae, vae_per_channel_normalize=True, timestep=t)
            video = video[:, :, :, top:top + args.height, left:left + args.width].cpu().float()
            expected = (stop - start - 1) * stride + 1
            if video.shape[2:] != (expected, args.height, args.width):
                raise RuntimeError(f"Unexpected decoded shape {tuple(video.shape)}")
            start_frame = start * stride
            if tail is not None:
                common = tail.shape[2]
                begin = position - start_frame
                alpha = torch.arange(1, common + 1).view(1, 1, -1, 1, 1) / (common + 1)
                video[:, :, begin:begin + common] = torch.lerp(tail, video[:, :, begin:begin + common], alpha)
            end = min(args.frames, (offset + chunk - 1) * stride + 1)
            if stop == latents.shape[2]:
                end = args.frames
            for frame in video[:, :, position - start_frame:end - start_frame].unbind(2):
                yield frame.div(2).add_(0.5)
                position += 1
            if position == args.frames:
                return
            tail = video[:, :, position - start_frame:]
        raise RuntimeError(f"Expected {args.frames} frames, decoded {position}")

    try:
        return encode_mp4(decoded_frames(), 24)
    finally:
        hook.remove()


if __name__ == "__main__":
    main()
