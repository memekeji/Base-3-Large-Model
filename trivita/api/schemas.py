from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class VideoSize(str, Enum):
    landscape_16_9 = "512x288"
    landscape_4_3 = "480x360"
    square = "384x384"
    portrait_3_4 = "360x480"
    portrait_9_16 = "288x512"


class VideoGenerationRequest(BaseModel):
    model: Literal["video-generation-v1"] = "video-generation-v1"
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: str = Field(default="", max_length=1000)
    num_frames: int = Field(default=8, ge=1, le=48)
    size: VideoSize = VideoSize.landscape_16_9
    fps: int = Field(default=8, ge=1, le=60)
    response_format: Literal["url", "mp4", "b64_json"] = "mp4"
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    guidance_scale: float = Field(default=7.5, ge=1, le=20)
    num_inference_steps: int = Field(default=25, ge=1, le=100)
    motion_bucket_id: int = Field(default=127, ge=1, le=255)
    image: str | None = Field(default=None, max_length=12_000_000)
