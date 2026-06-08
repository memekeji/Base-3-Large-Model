from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum
import time

class VideoQuality(str, Enum):
    standard = "standard"
    hd = "hd"

class VideoStyle(str, Enum):
    vivid = "vivid"
    natural = "natural"
    cinematic = "cinematic"
    anime = "anime"
    realistic = "realistic"

class VideoSize(str, Enum):
    landscape_16_9 = "512x288"
    landscape_4_3 = "480x360"
    square = "384x384"
    portrait_3_4 = "360x480"
    portrait_9_16 = "288x512"

class VideoResponseFormat(str, Enum):
    url = "url"
    b64_json = "b64_json"
    mp4 = "mp4"

class VideoModel(str, Enum):
    video_v1 = "video-generation-v1"
    video_v1_fast = "video-generation-v1-fast"
    video_drama = "video-drama-v1"

class VideoGenerationRequest(BaseModel):
    model: VideoModel = Field(default=VideoModel.video_v1, description="model ID")
    prompt: str = Field(..., description="video generation text description", max_length=4000)
    negative_prompt: Optional[str] = Field(default=None, max_length=1000)
    num_frames: Optional[int] = Field(default=16, ge=8, le=120)
    size: Optional[VideoSize] = Field(default=VideoSize.landscape_16_9)
    fps: Optional[int] = Field(default=24, ge=8, le=60)
    quality: Optional[VideoQuality] = Field(default=VideoQuality.standard)
    style: Optional[VideoStyle] = Field(default=VideoStyle.natural)
    response_format: Optional[VideoResponseFormat] = Field(default=VideoResponseFormat.mp4)
    seed: Optional[int] = Field(default=None)
    guidance_scale: Optional[float] = Field(default=7.5, ge=1.0, le=20.0)
    num_inference_steps: Optional[int] = Field(default=25, ge=10, le=100)
    motion_bucket_id: Optional[int] = Field(default=127, ge=1, le=255)
    image: Optional[str] = Field(default=None, description="Base64 image (image-to-video)")
    user: Optional[str] = Field(default=None)

class VideoData(BaseModel):
    url: Optional[str] = None
    b64_json: Optional[str] = None

class VideoGenerationResponse(BaseModel):
    created: int = Field(default_factory=lambda: int(time.time()))
    data: List[VideoData] = Field(default_factory=list)

class DramaScriptInput(BaseModel):
    title: str = Field(...)
    genre: str = Field(default="drama")
    description: str = Field(default="")
    script_text: str = Field(...)

class DramaGenerationRequest(BaseModel):
    model: VideoModel = Field(default=VideoModel.video_drama)
    script: DramaScriptInput = Field(...)
    size: Optional[VideoSize] = Field(default=VideoSize.landscape_16_9)
    fps: Optional[int] = Field(default=24, ge=8, le=60)
    quality: Optional[VideoQuality] = Field(default=VideoQuality.standard)
    style: Optional[VideoStyle] = Field(default=VideoStyle.cinematic)
    response_format: Optional[VideoResponseFormat] = Field(default=VideoResponseFormat.mp4)
    seed: Optional[int] = Field(default=None)
    guidance_scale: Optional[float] = Field(default=7.5, ge=1.0, le=20.0)
    num_inference_steps: Optional[int] = Field(default=25, ge=10, le=100)
    user: Optional[str] = Field(default=None)

class DramaGenerationResponse(BaseModel):
    created: int = Field(default_factory=lambda: int(time.time()))
    data: List[VideoData] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "self-developed"

class ModelListResponse(BaseModel):
    object: str = "list"
    data: List[ModelInfo]

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    model_loaded: bool = False
    device: str = "cpu"
    vram_available_gb: float = 0.0
