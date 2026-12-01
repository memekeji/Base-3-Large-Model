import base64
import binascii
import io
import time

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from .schemas import VideoGenerationRequest
from .video import OUTPUT_DIR, encode_mp4


def create_app(model, encoder):
    app = FastAPI(title="Trivita Video Generation API")

    @app.get("/v1/health")
    async def health():
        return {"status": "ok", "model_loaded": True, "device": str(model.device)}

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": [{"id": "video-generation-v1", "object": "model"}]}

    @app.get("/outputs/{filename}")
    async def output(filename: str):
        path = OUTPUT_DIR / filename
        if path.name != filename or path.suffix != ".mp4" or not path.is_file():
            raise HTTPException(404, "Video not found")
        return FileResponse(path, media_type="video/mp4")

    @app.post("/v1/video/generations")
    async def generate(options: VideoGenerationRequest, request: Request):
        width, height = map(int, options.size.value.split("x"))
        image = None
        if options.image is not None:
            try:
                with Image.open(io.BytesIO(base64.b64decode(options.image, validate=True))) as source:
                    if source.width * source.height > 16_000_000:
                        raise ValueError("Image exceeds pixel limit")
                    rgb = source.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                    image = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).unsqueeze(0).float().div_(127.5).sub_(1)
            except (binascii.Error, ValueError, UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
                raise HTTPException(422, "Invalid base64 image") from exc
        if options.num_inference_steps > model.scheduler.num_train_timesteps:
            raise HTTPException(422, "Too many denoising steps for this checkpoint")
        generator = torch.Generator(device=model.device).manual_seed(options.seed) if options.seed is not None else None
        try:
            with torch.inference_mode():
                prompt = encoder.encode([options.prompt])
                negative = encoder.encode([options.negative_prompt]) if options.negative_prompt and options.guidance_scale > 1 else None
                kwargs = dict(prompt_embeds=prompt, negative_prompt_embeds=negative, num_frames=options.num_frames,
                              num_inference_steps=options.num_inference_steps, guidance_scale=options.guidance_scale,
                              generator=generator, progress_bar=False)
                if image is None:
                    result = model.generate(height=height, width=width, **kwargs)
                else:
                    result = model.generate_image_to_video(image, motion_bucket_id=options.motion_bucket_id, **kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            raise HTTPException(503, "Not enough GPU memory; reduce size or frame count") from exc
        path = encode_mp4(result.frames, options.fps)
        if options.response_format == "b64_json":
            data = {"b64_json": base64.b64encode(path.read_bytes()).decode("ascii")}
        else:
            data = {"url": str(request.url_for("output", filename=path.name))}
        return {"created": int(time.time()), "data": [data]}

    return app
