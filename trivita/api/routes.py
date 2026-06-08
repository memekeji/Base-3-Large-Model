"""
OpenAI-compatible video generation API routes
POST /v1/video/generations
POST /v1/video/drama
GET  /v1/models
"""
import torch
import logging, time, base64, io, threading, os
from fastapi import APIRouter, HTTPException
from .schemas import (
    VideoGenerationRequest, VideoGenerationResponse, VideoData,
    DramaGenerationRequest, DramaGenerationResponse,
    ModelInfo, ModelListResponse, HealthResponse,
    VideoResponseFormat,
)

logger = logging.getLogger("video_model")
router = APIRouter(prefix="/v1")

_model = None
_model_lock = threading.Lock()
_device = "cpu"

def _get_device():
    global _device
    if torch.cuda.is_available():
        _device = "cuda"
    return torch.device(_device)

def _load_model():
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        from trivita.model.diffusion import TernaryVideoDiffusion
        dev = _get_device()
        _model = TernaryVideoDiffusion().to(dev).eval()
        logger.info(f"Model loaded on {dev}")
        return _model

def _frames_to_b64(frames: torch.Tensor) -> str:
    import cv2
    import numpy as np
    frames_np = (frames[0].cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)
    _, buf = cv2.imencode(".mp4", cv2.VideoWriter_fourcc(*"avc1"), 24, (frames_np.shape[2], frames_np.shape[1]))
    return base64.b64encode(buf.tobytes()).decode("utf-8")

def _save_mp4(frames: torch.Tensor, output_dir: str = "outputs") -> str:
    import cv2, numpy as np
    os.makedirs(output_dir, exist_ok=True)
    fname = os.path.join(output_dir, f"video_{int(time.time())}.mp4")
    frames_np = (frames[0].cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)
    h, w = frames_np.shape[1], frames_np.shape[2]
    writer = cv2.VideoWriter(fname, cv2.VideoWriter_fourcc(*"avc1"), 24, (w, h))
    for f in frames_np:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    return fname

def _get_size_tuple(size_enum):
    size_map = {
        "512x288": (288, 512),
        "480x360": (360, 480),
        "384x384": (384, 384),
        "360x480": (480, 360),
        "288x512": (512, 288),
    }
    return size_map.get(size_enum.value if hasattr(size_enum, "value") else size_enum, (320, 512))

def _format_response(frames: torch.Tensor, resp_format) -> list:
    results = []
    if resp_format == VideoResponseFormat.mp4 or resp_format is None or (
        hasattr(resp_format, "value") and resp_format.value == "mp4"
    ):
        path = _save_mp4(frames)
        results.append(VideoData(url=f"file://{os.path.abspath(path)}"))
    elif resp_format == VideoResponseFormat.b64_json or (
        hasattr(resp_format, "value") and resp_format.value == "b64_json"
    ):
        results.append(VideoData(b64_json=_frames_to_b64(frames)))
    else:
        path = _save_mp4(frames)
        results.append(VideoData(url=f"file://{os.path.abspath(path)}"))
    return results


@router.post("/video/generations", response_model=VideoGenerationResponse)
async def create_video_generation(request: VideoGenerationRequest):
    try:
        model = _load_model()
        dev = _get_device()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        generator = None
        if request.seed is not None:
            generator = torch.Generator(device=dev).manual_seed(request.seed)

        prompt_embeds = torch.randn(1, 77, 768, device=dev)

        neg_embeds = None
        if request.negative_prompt:
            neg_embeds = torch.randn(1, 77, 768, device=dev)
        elif request.guidance_scale > 1.0:
            neg_embeds = torch.zeros(1, 77, 768, device=dev)

        h, w = _get_size_tuple(request.size)

        if request.image:
            import cv2, numpy as np
            img_bytes = base64.b64decode(request.image)
            img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
            img_tensor = img_tensor.to(dev) * 2 - 1

            output = model.generate_image_to_video(
                image=img_tensor,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=neg_embeds,
                num_frames=request.num_frames,
                num_inference_steps=request.num_inference_steps,
                guidance_scale=request.guidance_scale,
                motion_bucket_id=request.motion_bucket_id,
                generator=generator,
            )
        else:
            output = model.generate(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=neg_embeds,
                height=h, width=w,
                num_frames=request.num_frames,
                num_inference_steps=request.num_inference_steps,
                guidance_scale=request.guidance_scale,
                generator=generator,
            )

        data = _format_response(output.frames, request.response_format)
        return VideoGenerationResponse(data=data)

    except Exception as e:
        logger.error(f"Video generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/video/drama", response_model=DramaGenerationResponse)
async def create_drama_generation(request: DramaGenerationRequest):
    try:
        model = _load_model()
        dev = _get_device()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        generator = None
        if request.seed is not None:
            generator = torch.Generator(device=dev).manual_seed(request.seed)

        from trivita.drama.pipeline import DramaPipeline
        drama = DramaPipeline(model)

        h, w = _get_size_tuple(request.size)

        drama_result = drama.generate(
            script_text=request.script.script_text,
            height=h, width=w,
            num_inference_steps=request.num_inference_steps,
            guidance_scale=request.guidance_scale,
            generator=generator,
        )

        data = _format_response(drama_result, request.response_format)
        return DramaGenerationResponse(
            data=data,
            metadata={
                "title": request.script.title,
                "genre": request.script.genre,
                "num_shots": drama_result.get("num_shots", 0) if isinstance(drama_result, dict) else 0,
            }
        )

    except Exception as e:
        logger.error(f"Drama generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models", response_model=ModelListResponse)
async def list_models():
    models_data = [
        ModelInfo(id="video-generation-v1", created=1700000000, owned_by="self-developed"),
        ModelInfo(id="video-generation-v1-fast", created=1700000000, owned_by="self-developed"),
        ModelInfo(id="video-drama-v1", created=1700000000, owned_by="self-developed"),
    ]
    return ModelListResponse(data=models_data)


@router.get("/health", response_model=HealthResponse)
async def health():
    vram = 0.0
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    loaded = _model is not None
    return HealthResponse(
        model_loaded=loaded,
        device=_device,
        vram_available_gb=vram,
    )
